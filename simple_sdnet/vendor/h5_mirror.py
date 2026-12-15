"""Per-B-scan chunked HDF5 mirror of `*.nii.gz` volumes, for fast random slice reads.

Why: a `.nii.gz` is one gzip stream, so extracting B-scan z makes ITK decompress the
file from the start up to z. For an OCTA500 6mm volume (400x640x400 uint8, 72 MB) a
random B-scan costs ~145 ms, the last one ~270 ms, while the slice itself is 0.25 MB.
The mirror stores the same voxels in HDF5 with one gzip chunk per B-scan: same size on
disk (~1.03x), ~1 ms per slice including the file open.

The `.nii.gz` files stay the source of truth. The mirror is a derived cache that lives
in a separate directory tree, built by `python -m src.utils.convert_nii_to_h5`.

Switch it on with an environment variable (so every reader, DataLoader worker and
helper script picks it up without plumbing a config key through each pipeline):

    export SDNET_H5_MIRROR="/workspace/tmp=/workspace/tmp/h5_mirror"

i.e. `;`-separated `SRC_PREFIX=MIRROR_PREFIX` pairs. A volume at
`SRC_PREFIX/<rel>.nii.gz` is looked up at `MIRROR_PREFIX/<rel>.h5`.

Safety rules (any failure falls back to SimpleITK, which is the old behaviour):
  * mirror file missing                       -> SimpleITK (warned, rate-limited)
  * source size/mtime differ from the mirror  -> SimpleITK (stale mirror, warned)
  * requested slice axis != the chunk axis    -> SimpleITK (no speed-up possible)
  * out-of-bounds requests raise, like SimpleITK does (h5py would silently clip).

File layout (one HDF5 file per `.nii.gz`):
  dataset `data`: `sitk.GetArrayFromImage(img)`, i.e. numpy order (z, y, x), original
                  dtype, chunked with extent 1 along the B-scan axis, gzip.
  attrs: format_version, sitk_size, spacing, origin, direction, pixel_id,
         chunk_axis (sitk order), source_path, source_size, source_mtime_ns.
"""
import os
import warnings
from collections import OrderedDict
from functools import lru_cache

import numpy as np

ENV_VAR = 'SDNET_H5_MIRROR'
DATASET = 'data'
FORMAT_VERSION = 1

_MAX_MISS_WARNINGS = 3
_miss_count = 0


# --------------------------------------------------------------------------- paths
def parse_mapping(spec):
    """`'A=B;C=D'` -> ((abs A, abs B), (abs C, abs D)), longest source prefix first."""
    pairs = []
    for item in spec.split(';'):
        item = item.strip()
        if not item:
            continue
        if '=' not in item:
            raise ValueError(f"{ENV_VAR}: expected SRC=DST pairs separated by ';', got {item!r}")
        src, dst = item.split('=', 1)
        pairs.append((os.path.abspath(src), os.path.abspath(dst)))
    return tuple(sorted(pairs, key=lambda p: len(p[0]), reverse=True))


def h5_name(rel_path):
    """`a/b/data.nii.gz` -> `a/b/data.h5` (also accepts plain `.nii`)."""
    for ext in ('.nii.gz', '.nii'):
        if rel_path.endswith(ext):
            return rel_path[:-len(ext)] + '.h5'
    raise ValueError(f"not a NIfTI path: {rel_path}")


def mirror_path(nii_path, mapping):
    """Mirror location of `nii_path` under `mapping`, or None if no prefix matches."""
    p = os.path.abspath(str(nii_path))
    if not (p.endswith('.nii.gz') or p.endswith('.nii')):
        return None
    for src, dst in mapping:
        if p.startswith(src + os.sep):
            return os.path.join(dst, h5_name(os.path.relpath(p, src)))
    return None


# --------------------------------------------------------------------------- reading
def _open(path):
    import h5py  # imported lazily: nothing needs h5py while the mirror is switched off
    try:
        # Read-only access on NFS/SMB: HDF5's file locks are useless there and can fail.
        return h5py.File(path, 'r', locking=False)
    except TypeError:  # h5py < 3.5 has no `locking` argument
        os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
        return h5py.File(path, 'r')


# Open read-only handles, reused across reads: on NFS an HDF5 open costs ~12 ms, as much
# as the slice read itself. Keyed by pid: handles opened before a fork (e.g. in the main
# process before DataLoader workers start) are never used in the child. They are parked
# in `_inherited` instead of being closed, so HDF5 is not asked to touch them post-fork.
_MAX_OPEN = 128
_handles = OrderedDict()
_handles_pid = None
_inherited = []


def _dataset(path):
    global _handles, _handles_pid
    if _handles_pid != os.getpid():
        if _handles:
            _inherited.append(_handles)
        _handles, _handles_pid = OrderedDict(), os.getpid()
    f = _handles.get(path)
    if f is None:
        f = _handles[path] = _open(path)
        if len(_handles) > _MAX_OPEN:
            _handles.popitem(last=False)[1].close()
    else:
        _handles.move_to_end(path)
    return f[DATASET]


def close_all():
    """Close this process's cached handles (e.g. before rewriting mirror files)."""
    global _handles
    if _handles_pid == os.getpid():
        for f in _handles.values():
            f.close()
    _handles = OrderedDict()


def _warn_miss(msg):
    global _miss_count
    _miss_count += 1
    if _miss_count <= _MAX_MISS_WARNINGS:
        suffix = ' (further misses in this process are not reported)' \
            if _miss_count == _MAX_MISS_WARNINGS else ''
        warnings.warn(f"{ENV_VAR}: {msg}; falling back to SimpleITK{suffix}")


@lru_cache(maxsize=65536)
def _lookup(nii_path, spec):
    # Only plain Python values are cached (no open HDF5 handles), so the cache is safe
    # to inherit into forked DataLoader workers.
    h5 = mirror_path(nii_path, parse_mapping(spec))
    if h5 is None:
        return None
    if not os.path.exists(h5):
        _warn_miss(f"no mirror for {nii_path} (expected {h5})")
        return None
    attrs = _dataset(h5).attrs
    meta = dict(
        path=h5,
        sitk_size=tuple(int(s) for s in attrs['sitk_size']),
        chunk_axis=int(attrs['chunk_axis']),
        source_size=int(attrs['source_size']),
        source_mtime_ns=int(attrs['source_mtime_ns']),
    )
    try:
        st = os.stat(nii_path)
    except FileNotFoundError:
        return meta  # source not reachable from here: nothing to compare against
    if st.st_size != meta['source_size'] or st.st_mtime_ns != meta['source_mtime_ns']:
        _warn_miss(f"stale mirror {h5}: {nii_path} changed after conversion "
                   f"(rebuild with src.utils.convert_nii_to_h5)")
        return None
    return meta


def lookup(nii_path):
    """Mirror metadata for `nii_path`, or None when the mirror is off/missing/stale."""
    spec = os.environ.get(ENV_VAR)
    if not spec:
        return None
    return _lookup(os.path.abspath(str(nii_path)), spec)


def usable_for(meta, slice_axis):
    """True if a slab along `slice_axis` (sitk order) can be read chunk-wise."""
    return meta is not None and (len(meta['sitk_size']) < 3 or slice_axis == meta['chunk_axis'])


def read_extract(meta, index, size):
    """Equivalent of `sitk.GetArrayFromImage(reader.Execute())` after
    `reader.SetExtractIndex(index); reader.SetExtractSize(size)` (sitk axis order)."""
    full = meta['sitk_size']
    if len(index) != len(full) or len(size) != len(full):
        raise ValueError(f"index {index}/size {size} do not match image dimension {full}")
    for i, s, n in zip(index, size, full):
        i, s = int(i), int(s)
        if s < 1:
            raise ValueError(f"extract size {size}: collapsing dimensions (size 0) is not supported")
        if i < 0 or i + s > n:
            raise RuntimeError(f"Requested region index={list(index)} size={list(size)} is "
                               f"(at least partially) outside the image of size {list(full)} "
                               f"({meta['path']})")
    sel = tuple(slice(int(i), int(i) + int(s)) for i, s in zip(reversed(index), reversed(size)))
    return _dataset(meta['path'])[sel]


def read_full(meta):
    """Equivalent of `sitk.GetArrayFromImage(sitk.ReadImage(path))`."""
    return _dataset(meta['path'])[()]


# --------------------------------------------------------------------------- writing
def is_up_to_date(nii_path, h5_path):
    """True if `h5_path` is a complete mirror of the current `nii_path`."""
    if not os.path.exists(h5_path):
        return False
    try:
        st = os.stat(nii_path)
        with _open(h5_path) as f:
            a = f[DATASET].attrs
            return (int(a['format_version']) == FORMAT_VERSION
                    and int(a['source_size']) == st.st_size
                    and int(a['source_mtime_ns']) == st.st_mtime_ns)
    except Exception:
        return False


def write_mirror(nii_path, h5_path, chunk_axis=2, compression_level=4, verify=True):
    """Convert one NIfTI file. Writes atomically (tmp file + rename) and, with `verify`,
    re-reads the HDF5 file and checks it voxel-for-voxel against the source.

    `chunk_axis` is the B-scan axis in sitk order (2 = numpy axis 0 for OCT `*_sitk`).
    Returns (source bytes, mirror bytes).
    """
    import h5py
    import SimpleITK as sitk

    st_before = os.stat(nii_path)
    img = sitk.ReadImage(str(nii_path))
    if img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"{nii_path}: vector images are not supported")
    arr = sitk.GetArrayFromImage(img)
    st = os.stat(nii_path)
    if (st.st_size, st.st_mtime_ns) != (st_before.st_size, st_before.st_mtime_ns):
        raise RuntimeError(f"{nii_path} changed while it was being converted")

    sitk_size = tuple(int(s) for s in img.GetSize())
    if arr.ndim == 3:
        chunks = list(arr.shape)
        chunks[arr.ndim - 1 - chunk_axis] = 1
        chunks = tuple(chunks)
    else:  # 2D images (e.g. GOALS annotations): a single chunk
        chunks = arr.shape

    os.makedirs(os.path.dirname(h5_path), exist_ok=True)
    tmp = f"{h5_path}.tmp{os.getpid()}"
    try:
        with h5py.File(tmp, 'w') as f:
            ds = f.create_dataset(DATASET, data=arr, chunks=chunks,
                                  compression='gzip', compression_opts=compression_level)
            ds.attrs['format_version'] = FORMAT_VERSION
            ds.attrs['sitk_size'] = np.asarray(sitk_size, dtype=np.int64)
            ds.attrs['spacing'] = np.asarray(img.GetSpacing(), dtype=np.float64)
            ds.attrs['origin'] = np.asarray(img.GetOrigin(), dtype=np.float64)
            ds.attrs['direction'] = np.asarray(img.GetDirection(), dtype=np.float64)
            ds.attrs['pixel_id'] = img.GetPixelIDTypeAsString()
            ds.attrs['chunk_axis'] = int(chunk_axis) if arr.ndim == 3 else -1
            ds.attrs['source_path'] = os.path.abspath(str(nii_path))
            ds.attrs['source_size'] = int(st.st_size)
            ds.attrs['source_mtime_ns'] = int(st.st_mtime_ns)
        if verify:
            with _open(tmp) as f:
                back = f[DATASET][()]
            if back.dtype != arr.dtype or back.shape != arr.shape or not np.array_equal(back, arr):
                raise RuntimeError(f"verification failed for {nii_path}")
        os.replace(tmp, h5_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return st.st_size, os.path.getsize(h5_path)
