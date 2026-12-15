from monai.data import ImageReader
# limitations under the License.

import glob
import json
import os
import warnings
from functools import lru_cache
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from monai.config import KeysCollection, PathLike
from monai.utils import MetaKeys, SpaceKeys, TraceKeys, ensure_tuple, optional_import, require_pkg
from monai.data.utils import (
    affine_to_spacing,
    correct_nifti_header_if_necessary,
    is_no_channel,
    is_supported_format,
    orientation_ras_lps,
)
import numpy as np
from torch.utils.data._utils.collate import np_str_obj_array_pattern
from tifffile import tifffile


def _is_missing(value):
    """True if a results entry carries no file path (None / NaN / 'None' / 'nan').

    Used so readers can emit placeholders for datasets that lack a given annotation
    (e.g. RETOUCH has fluid labels but no layer segmentation or surfaces).
    """
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in ('none', 'nan', ''):
        return True
    return False


class TiffReader(ImageReader):
    """
    Load tiff format data.

    Args:
        npz_keys: if loading npz file, only load the specified keys, if None, load all the items.
            stack the loaded items together to construct a new first dimension.
        channel_dim: if not None, explicitly specify the channel dim, otherwise, treat the array as no channel.
        kwargs: additional args for `numpy.load` API except `allow_pickle`. more details about available args:
            https://numpy.org/doc/stable/reference/generated/numpy.load.html

    """

    def __init__(self, npz_keys: KeysCollection = None, channel_dim:  int  = None, **kwargs):
        super().__init__()
        if npz_keys is not None:
            npz_keys = ensure_tuple(npz_keys)
        self.npz_keys = npz_keys
        self.channel_dim = float("nan") if channel_dim == "no_channel" else channel_dim
        self.kwargs = kwargs

    def verify_suffix(self, filename) -> bool:
        """
        Verify whether the specified file or files format is supported by Numpy reader.

        Args:
            filename: file name or a list of file names to read.
                if a list of files, verify all the suffixes.
        """
        suffixes: Sequence[str] = ["tiff"]
        return is_supported_format(filename, suffixes)

    def read(self, data, **kwargs):
        """
        Read image data from specified file or files, it can read a list of data files
        and stack them together as multi-channel data in `get_data()`.
        Note that the returned object is Numpy array or list of Numpy arrays.

        Args:
            data: file name or a list of file names to read.
            kwargs: additional args for `numpy.load` API except `allow_pickle`, will override `self.kwargs` for existing keys.
                More details about available args:
                https://numpy.org/doc/stable/reference/generated/numpy.load.html

        """
        img_ = []

        filenames: Sequence[PathLike] = ensure_tuple(data)
        kwargs_ = self.kwargs.copy()
        kwargs_.update(kwargs)
        for name in filenames:
            img = tifffile.imread(name)
            img_.append(img)

        return img_ if len(img_) > 1 else img_[0]

    def get_data(self, img) -> tuple[np.ndarray, dict]:
        """
        Extract data array and metadata from loaded image and return them.
        This function returns two objects, first is numpy array of image data, second is dict of metadata.
        It constructs `affine`, `original_affine`, and `spatial_shape` and stores them in meta dict.
        When loading a list of files, they are stacked together at a new dimension as the first dimension,
        and the metadata of the first image is used to represent the output metadata.

        Args:
            img: a Numpy array loaded from a file or a list of Numpy arrays.

        """
        img_array: list[np.ndarray] = []
        compatible_meta: dict = {}
        if isinstance(img, np.ndarray):
            img = (img,)

        for i in ensure_tuple(img):
            header: dict[MetaKeys, Any] = {}
            if isinstance(i, np.ndarray):
                # if `channel_dim` is None, can not detect the channel dim, use all the dims as spatial_shape
                spatial_shape = np.asarray(i.shape)
                if isinstance(self.channel_dim, int):
                    spatial_shape = np.delete(spatial_shape, self.channel_dim)
                header[MetaKeys.SPATIAL_SHAPE] = spatial_shape
                header[MetaKeys.SPACE] = SpaceKeys.RAS
            img_array.append(i)
            header[MetaKeys.ORIGINAL_CHANNEL_DIM] = (
                self.channel_dim if isinstance(self.channel_dim, int) else float("nan")
            )
            _copy_compatible_dict(header, compatible_meta)

        return _stack_images(img_array, compatible_meta), compatible_meta


def _copy_compatible_dict(from_dict: dict, to_dict: dict):
    if not isinstance(to_dict, dict):
        raise ValueError(f"to_dict must be a Dict, got {type(to_dict)}.")
    if not to_dict:
        for key in from_dict:
            datum = from_dict[key]
            if isinstance(datum, np.ndarray) and np_str_obj_array_pattern.search(datum.dtype.str) is not None:
                continue
            to_dict[key] = str(TraceKeys.NONE) if datum is None else datum  # NoneType to string for default_collate
    else:
        affine_key, shape_key = MetaKeys.AFFINE, MetaKeys.SPATIAL_SHAPE
        if affine_key in from_dict and not np.allclose(from_dict[affine_key], to_dict[affine_key]):
            raise RuntimeError(
                "affine matrix of all images should be the same for channel-wise concatenation. "
                f"Got {from_dict[affine_key]} and {to_dict[affine_key]}."
            )
        if shape_key in from_dict and not np.allclose(from_dict[shape_key], to_dict[shape_key]):
            raise RuntimeError(
                "spatial_shape of all images should be the same for channel-wise concatenation. "
                f"Got {from_dict[shape_key]} and {to_dict[shape_key]}."
            )


def _stack_images(image_list: list, meta_dict: dict):
    if len(image_list) <= 1:
        return image_list[0]
    if not is_no_channel(meta_dict.get(MetaKeys.ORIGINAL_CHANNEL_DIM, None)):
        channel_dim = int(meta_dict[MetaKeys.ORIGINAL_CHANNEL_DIM])
        return np.concatenate(image_list, axis=channel_dim)
    # stack at a new first dim as the channel dim, if `'original_channel_dim'` is unspecified
    meta_dict[MetaKeys.ORIGINAL_CHANNEL_DIM] = 0
    return np.stack(image_list, axis=0)




import SimpleITK as sitk

from . import h5_mirror  # vendored: was `from src.transforms import h5_mirror`


class SimpleITKMulti2DSliceReader():
    
    def __init__(self, input_key, data_key, dtype):
        self.data_key = data_key
        self.input_key = input_key
        self.dtype = dtype
        
    def extract_metadata(self, results):
        file_path = str(results[self.input_key])
        slice_index = results.get('slice_index', None)
        slice_axis = results.get('slice_axis', None) # 2 works but sometimes creates diffiulties
        adjacent_slices = results.get('adjacent_slices', 0)
        axial_axis = results.get('axial_axis', 1)
        return file_path, slice_index, slice_axis, adjacent_slices, axial_axis
    
    def __call__(self, results):
        file_path, slice_index, slice_axis, adjacent_slices, axial_axis = self.extract_metadata(results)
        # Per-B-scan chunked HDF5 mirror (see h5_mirror.py), if SDNET_H5_MIRROR is set and
        # an up-to-date mirror exists. Same voxels, ~1 ms instead of ~150 ms per slice.
        mirror = h5_mirror.lookup(file_path)
        if not h5_mirror.usable_for(mirror, slice_axis):
            mirror = None
        if mirror is not None:
            extract_size = list(mirror['sitk_size'])
        else:
            file_reader = sitk.ImageFileReader()
            file_reader.SetFileName(file_path)
            file_reader.ReadImageInformation()
            extract_size = list(file_reader.GetSize())
        assert slice_axis != axial_axis, f"slice_axis and axial_axis must be different, got {slice_axis} and {axial_axis}. " \
                                          "Intuitively, this means we do not allow to sample enface scans."
        #print(extract_size)
        current_index = [0, 0, 0]
        if slice_index is None:
            slice_index = np.random.randint(adjacent_slices, extract_size[slice_axis] - adjacent_slices)
            slice_index = slice_index - adjacent_slices
            current_index[slice_axis] = slice_index
            results['slice_index'] = slice_index
        else:
            slice_index = slice_index - adjacent_slices
            current_index[slice_axis] = slice_index
        extract_size[slice_axis] = 1 + 2*adjacent_slices

        if mirror is not None:
            A_img = h5_mirror.read_extract(mirror, current_index, extract_size)
            results['sitk_shape'] = tuple(int(s) for s in extract_size)
        else:
            file_reader.SetExtractIndex(current_index)
            file_reader.SetExtractSize(extract_size)
            try:
                A_img = file_reader.Execute()
            except RuntimeError as e:
                print(f"Error reading file {file_path}: Exception: {e}")
                # wait a bit and try again
                time.sleep(10)
                A_img = file_reader.Execute()
            results['sitk_shape'] = A_img.GetSize()
            A_img = sitk.GetArrayFromImage(A_img)

        if slice_axis == 0:
            A_img = np.transpose(A_img, (2, 1, 0))    
        #A_img = normalize(A_img)*255
        results[self.data_key] = A_img.astype(self.dtype)
        # Optional:
        # Add additional metadata from the reader
        # results['meta']
        return results

import time

class SimpleITKVolumeReader():
    
    def __init__(self, input_key, data_key, dtype):
        self.data_key = data_key
        self.input_key = input_key
        self.dtype = dtype
    
    def extract_metadata(self, results):
        file_path = str(results[self.input_key])
        slice_index = results.get('slice_index', None)
        slice_axis = results.get('slice_axis', 2)
        axial_axis = results.get('axial_axis', 1)
        return file_path, slice_index, slice_axis, axial_axis
    
    def __call__(self, results):
        file_path, slice_index, _, axial_axis = self.extract_metadata(results)
        if 'slice_index' in results:
            del results['slice_index']
        file_reader = sitk.ImageFileReader()
        file_reader.SetFileName(file_path)
        file_reader.ReadImageInformation()
        A_img = file_reader.Execute()
        A_img = sitk.GetArrayFromImage(A_img)
        if axial_axis == 1:
            A_img = np.transpose(A_img, (1, 0, 2))
        results[self.data_key] = A_img.astype(self.dtype)[None]
        return results
    
    
#class SimpleITK2DSliceReader():
#    def __init__(self, input_key, data_key, dtype):
#        self.data_key = data_key
#        self.input_key = input_key
#        self.dtype = dtype
#    
#    def extract_metadata(self, results):
#        file_path = str(results[self.input_key])
#        slice_index = results.get('slice_index', None)
#        slice_axis = results.get('slice_axis', 2)
#        return file_path, slice_index, slice_axis
#    
#    def __call__(self, results):
#        file_path, slice_index, slice_axis = self.extract_metadata(results)    
#        file_reader = sitk.ImageFileReader()
#        file_reader.SetFileName(file_path)
#        file_reader.ReadImageInformation()
#        
#        extract_size = list(file_reader.GetSize())
#        #print(extract_size)
#        
#        current_index = [0, 0, 0]
#        if slice_index is None:
#            slice_index = np.random.randint(0, extract_size[slice_axis])
#            current_index[slice_axis] = slice_index
#            results['slice_index'] = slice_index
#        else:
#            current_index[slice_axis] = slice_index
#        extract_size[slice_axis] = 1
#        
#        file_reader.SetExtractIndex(current_index)
#        file_reader.SetExtractSize(extract_size)
#        A_img = file_reader.Execute()
#        results['sitk_shape'] = A_img.GetSize()
#        A_img = sitk.GetArrayFromImage(A_img)
#        
#        results[self.data_key] = A_img.astype(self.dtype)
#        # Optional:
#        # Add additional metadata from the reader
#        # results['meta']
#        return results
    
class SimpleITKMulti2DSliceImageReader(SimpleITKMulti2DSliceReader):
    """Inherited from SimpleITKReader, read 2D slice image from file."""
    def __init__(self, dtype=np.float32):
        super().__init__(input_key='filename', data_key='img', dtype=dtype)


#class SimpleITK2DSliceImageReader(SimpleITK2DSliceReader):
#    """Inherited from SimpleITKReader, read 2D slice image from file."""
#    def __init__(self, dtype=np.float32):
#        super().__init__(data_key = 'img', input_key = 'filename', dtype = dtype)
#
#        
def annotation_axis_mapping(ann_size, img_size, slice_axis):
    """Map an annotation volume's axis order onto its image volume's.

    Some `*_sitk` conversions wrote the annotation with a different axis order than the
    image it belongs to, which stayed invisible for as long as nothing loaded both:

      * HEG   data (610, 496, 10)  vs annotation (610, 10, 496)   -> axes 1,2 swapped
      * OCT5k data (512, 496, 24)  vs annotation (512, 24, 496)   -> axes 1,2 swapped
      * GOALS data (1100, 800, 1)  vs annotation (1100, 800)      -> 2D, no B-scan axis

    Slicing such a volume along the image's `slice_axis` reads the wrong plane (HEG/OCT5k)
    or raises IndexError (GOALS), so the axis has to be translated BEFORE extraction.

    Args:
        ann_size: annotation ``GetSize()`` (sitk order, 2 or 3 entries).
        img_size: image ``GetSize()`` (sitk order, 3 entries).
        slice_axis: B-scan axis in the IMAGE's sitk order.

    Returns:
        ``(ann_slice_axis, transpose)``. ``ann_slice_axis`` is None when the annotation is
        2D (read it whole and add the singleton axis); ``transpose`` is the numpy axis
        permutation to apply after ``GetArrayFromImage`` so the result matches what the
        image reader produces, or None when nothing is needed.

    Raises:
        ValueError if the two geometries are not a permutation of each other, which means
        the annotation does not belong to this image at all.
    """
    ann_size, img_size = tuple(ann_size), tuple(img_size)
    if ann_size == img_size:
        return slice_axis, None                      # the common case: pure no-op
    if len(ann_size) == 2:
        # 2D annotation of a single-B-scan volume (GOALS).
        expected = tuple(s for i, s in enumerate(img_size) if i != slice_axis)
        if img_size[slice_axis] != 1 or ann_size != expected:
            raise ValueError(f"2D annotation {ann_size} does not match image {img_size} "
                             f"with slice_axis={slice_axis}")
        return None, None
    # perm[i] = annotation axis holding image axis i. Greedy, preferring the identity so
    # repeated extents resolve to a no-op wherever that is consistent.
    perm, taken = [], set()
    for i, want in enumerate(img_size):
        cand = [j for j, s in enumerate(ann_size) if s == want and j not in taken]
        if not cand:
            raise ValueError(f"annotation {ann_size} is not a permutation of image {img_size}")
        pick = i if i in cand else cand[0]
        perm.append(pick)
        taken.add(pick)
    # GetArrayFromImage reverses the axis order, so image sitk axis i is annotation numpy
    # axis (2 - perm[i]); the image reader's output is ordered by image sitk axes (2,1,0).
    transpose = tuple(2 - perm[i] for i in (2, 1, 0))
    return perm[slice_axis], (None if transpose == (0, 1, 2) else transpose)


@lru_cache(maxsize=8192)
def _annotation_axis_plan(ann_path, img_path, slice_axis):
    """Cached ``(ann_slice_axis, transpose)`` for a file pair, or None when no fix is needed.

    Cached because it costs two SimpleITK header reads and the answer is a property of the
    dataset, not of the sample: without this every __getitem__ would pay for it.
    The cache is per process, so every DataLoader worker pays it again per volume (~150 ms
    for two .nii.gz headers on NFS); with the HDF5 mirror the sizes come from its metadata.
    """
    ann_mirror, img_mirror = h5_mirror.lookup(ann_path), h5_mirror.lookup(img_path)
    if ann_mirror is not None and img_mirror is not None:
        ann_size, img_size = ann_mirror['sitk_size'], img_mirror['sitk_size']
    else:
        hdr = sitk.ImageFileReader()
        hdr.SetFileName(str(ann_path)); hdr.ReadImageInformation()
        ann_size = hdr.GetSize()
        hdr.SetFileName(str(img_path)); hdr.ReadImageInformation()
        img_size = hdr.GetSize()
    if tuple(ann_size) == tuple(img_size):
        return None
    plan = annotation_axis_mapping(ann_size, img_size, slice_axis)
    warnings.warn(
        f"annotation geometry {tuple(ann_size)} does not match image geometry "
        f"{tuple(img_size)} ({ann_path}); reading the annotation along axis {plan[0]} and "
        f"transposing by {plan[1]}. This is a bug in the *_sitk conversion for this "
        f"dataset, worked around here so the annotation is usable.")
    return plan


class SimpleITK2DSliceAnnotationReader(SimpleITKMulti2DSliceReader):
    """Inherited from SimpleITKReader, read 2D slice annotation from file."""
    def __init__(self):
        super().__init__(input_key='gt_semantic_seg', data_key='gt_semantic_seg', dtype=np.uint8)

    def extract_metadata(self, results):
        file_path   = str(results[self.input_key])
        slice_index = results['slice_index']
        slice_axis  = results['slice_axis']
        adjacent_slices = results.get('adjacent_slices', 0)
        axial_axis = results.get('axial_axis', 1)
        if adjacent_slices != 0:
            assert adjacent_slices>0
            warnings.warn(f'Undefined behavior for adjacent_slices != 0 for annotations. Adjacent slices will not be loaded.')
            adjacent_slices = 0
        assert slice_index is not None, f"slice_index is required for {1} for file {file_path}.\n" \
        "Please read first an image using SimpleITK2DImageReader. This will determine a slice_index. \n" \
                "Otherwise provide manually a slice_index to `results`."
        assert type(slice_index) == int
        return file_path, slice_index, slice_axis, adjacent_slices, axial_axis
    
    def convert_to_common_mask_layout(self, mask, layout):
        """
        Convert class idxes from e.g. 0,1,2,3,4,5,6 to a layout:
        0 -> 0, 1->2, ..., 6->10
        layout: list of binary values e.g. [1, 0, 1, 0, 1, 1, 0, 1, 1] for OCTA500 -> DOCTR
        """
        return mask

    def _resolve_axes(self, results):
        """Axis-correction plan for this sample, or None when the geometries agree."""
        img_path = results.get('filename')
        if img_path is None:
            return None
        return _annotation_axis_plan(str(results[self.input_key]), str(img_path),
                                     results['slice_axis'])

    def _read_reordered(self, results, ann_slice_axis, transpose):
        """Read one annotation slice from a volume whose axes disagree with the image."""
        file_path, slice_index, slice_axis, _adjacent, _axial = self.extract_metadata(results)
        mirror = h5_mirror.lookup(file_path)
        if not h5_mirror.usable_for(mirror, ann_slice_axis):
            mirror = None
        if mirror is None:
            reader = sitk.ImageFileReader()
            reader.SetFileName(file_path)
            reader.ReadImageInformation()

        if ann_slice_axis is None:
            # 2D annotation of a single-B-scan volume: read it whole.
            if mirror is not None:
                arr = h5_mirror.read_full(mirror)               # (Y, X)
            else:
                arr = sitk.GetArrayFromImage(reader.Execute())  # (Y, X)
            arr = arr[None]                                    # -> (1, Y, X)
        else:
            extract_size = list(mirror['sitk_size'] if mirror is not None else reader.GetSize())
            extract_size[ann_slice_axis] = 1
            index = [0, 0, 0]
            index[ann_slice_axis] = slice_index
            if mirror is not None:
                arr = h5_mirror.read_extract(mirror, index, extract_size)
            else:
                reader.SetExtractIndex(index)
                reader.SetExtractSize(extract_size)
                arr = sitk.GetArrayFromImage(reader.Execute())
            if transpose is not None:
                arr = np.transpose(arr, transpose)
        if slice_axis == 0:
            arr = np.transpose(arr, (2, 1, 0))
        results[self.data_key] = arr.astype(self.dtype)
        return results


    def __call__(self, results):
        # Datasets without layer segmentation (e.g. RETOUCH) carry no gt_semantic_seg
        # file. Emit an all-255 (ignore) map so the dice loss masks these pixels out.
        if _is_missing(results.get(self.input_key, None)):
            results[self.data_key] = np.full_like(results['img'], 255, dtype=self.dtype)
            return results

        # Reconcile a mis-ordered annotation volume with its image (see
        # annotation_axis_mapping). A no-op whenever the two geometries already agree,
        # which is the case for 7 of the 10 fine-tuning datasets.
        plan = self._resolve_axes(results)
        if plan is not None:
            return self._read_reordered(results, *plan)

        # call super to inherit.
        results = super().__call__(results)
        #results[self.data_key] = results[self.data_key].astype(self.dtype)
        #assert results[self.data_key].dtype == np.uint8, \
        #    f"Expected gt_semantic_seg to have dtype uint8, got {results[self.data_key].dtype} for file {results[self.input_key]}"

        return results


class SimpleITKFluidSliceReader(SimpleITK2DSliceAnnotationReader):
    """Reads a 2D fluid label slice (values 0..n_fluids) from a 3D SITK volume.

    Behaves like the layer annotation reader but for the 'gt_fluids' key. Datasets
    without fluid labels carry no file; for those an all-background (zeros) map is
    emitted and ``has_fluids`` is set to 0 so the BCE loss only applies to annotated
    (RETOUCH) samples.
    """
    def __init__(self):
        SimpleITKMulti2DSliceReader.__init__(
            self, input_key='gt_fluids', data_key='gt_fluids', dtype=np.uint8)

    def __call__(self, results):
        if _is_missing(results.get(self.input_key, None)):
            results[self.data_key] = np.zeros_like(results['img'], dtype=self.dtype)
            results['has_fluids'] = 0
            return results
        results = super().__call__(results)
        results['has_fluids'] = 1
        return results


# bboxes.json files are tiny (a per-B-scan list of int pairs) and there are at most
# ~70 RETOUCH volumes, so a small bounded cache holds them all on the normal Python
# heap (kilobytes per file, no shared memory) without ever churning.
@lru_cache(maxsize=128)
def _load_bbox_json(path):
    with open(path) as f:
        return json.load(f)


class BBoxSliceReader:
    """Attach the precomputed axial retina bounding box for the current B-scan.

    The box ``[ymin, ymax]`` (along the axial / height axis) is read from the
    ``bboxes.json`` that ``src/utils/compute_retouch_bboxes.py`` writes next to each
    volume, indexed by the ``slice_index`` the image reader picked. Only RETOUCH
    carries these files; every other dataset (and any slice lacking a box) gets the
    dummy ``[-1, -1]`` so the value is never ``None`` and ``default_collate`` stays
    uniform across mixed batches. ``CropCareLessWithRelativeCoordinatesd`` treats a
    negative box as "no box" and falls back to its full-height behaviour.
    """
    DUMMY = (-1, -1)

    def __init__(self, input_key='bboxes', data_key='bbox'):
        self.input_key = input_key
        self.data_key = data_key

    def _resolve_path(self, results):
        path = results.get(self.input_key, None)
        if not _is_missing(path):
            return str(path)
        # Fall back to a bboxes.json sitting next to the data volume.
        fname = results.get('filename', None)
        if not _is_missing(fname):
            candidate = os.path.join(os.path.dirname(str(fname)), 'bboxes.json')
            if os.path.exists(candidate):
                return candidate
        return None

    def __call__(self, results):
        path = self._resolve_path(results)
        slice_index = results.get('slice_index', None)
        bbox = self.DUMMY
        if path is not None and os.path.exists(path) and slice_index is not None:
            bscans = _load_bbox_json(path).get('bscans', [])
            si = int(slice_index)
            if 0 <= si < len(bscans):
                b = bscans[si]
                if b.get('bbox_ymin') is not None and b.get('bbox_ymax') is not None:
                    bbox = (int(b['bbox_ymin']), int(b['bbox_ymax']))
        results[self.data_key] = np.array(bbox, dtype=np.int64)
        return results


# Bump whenever augmentations.estimate_retina_surfaces changes: the precompute skips existing
# files, so an unversioned name would silently keep serving the old estimate.
#   v2: rpe = deepest row >= 0.8 x column max (v1 used the brightest row).
LABELFREE_GEOMETRY_VERSION = 2


def labelfree_geometry_cache_name(filename, slice_axis):
    """File name of a volume's precomputed label-free geometry (compute_labelfree_geometry.py)."""
    import hashlib
    digest = hashlib.sha1(os.path.abspath(str(filename)).encode()).hexdigest()[:16]
    return f"{digest}_ax{int(slice_axis)}_v{LABELFREE_GEOMETRY_VERSION}.npz"


# One entry per volume, ~100 kB decompressed: a few hundred volumes fit comfortably.
@lru_cache(maxsize=512)
def _load_labelfree_geometry(path):
    with np.load(path) as z:
        return z['top'], z['rpe'], z['valid']


class LabelFreeGeometryReader:
    """Attach the precomputed intensity-based retina estimate for the current B-scan.

    ``results['retina_est']`` is a (2, W) float32 array: row 0 the retina top (~ILM), row 1 the
    deepest bright band (~RPE/BM), -1 in columns without tissue. It replaces ``gt_surface`` in
    RandFlattenRetinad / CropCareLessWithRelativeCoordinatesd under ``retina_geometry:
    intensity``, and the crop drops it again so it never reaches the collate. A missing cache
    file raises: silently falling back to GT would defeat the point.
    """
    def __init__(self, cache_dir, data_key='retina_est'):
        self.cache_dir = cache_dir
        self.data_key = data_key

    def __call__(self, results):
        slice_axis = results.get('slice_axis', None)
        slice_index = results.get('slice_index', None)
        if slice_axis is None or slice_index is None:
            raise ValueError("LabelFreeGeometryReader needs slice_axis and slice_index; "
                             "put it after the image reader.")
        path = os.path.join(self.cache_dir,
                            labelfree_geometry_cache_name(results['filename'], slice_axis))
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No label-free geometry for {results['filename']} ({path}). Run "
                "`python -m src.utils.compute_labelfree_geometry --config-name <cfg>` first.")
        top, rpe, valid = _load_labelfree_geometry(path)
        si = int(slice_index)
        est = np.stack([top[si], rpe[si]]).astype(np.float32)
        est[:, ~valid[si]] = -1.0
        width = results['img'].shape[-1]
        if est.shape[-1] != width:
            raise ValueError(f"Cached geometry width {est.shape[-1]} != image width {width} "
                             f"for {results['filename']}: stale cache, recompute it.")
        results[self.data_key] = est
        return results


class SimpleITKVolumeImageReader(SimpleITKVolumeReader):
    """Inherited from SimpleITKVolumeReader, read 3D volume image from file."""
    def __init__(self, dtype=np.float32):
        super().__init__(input_key='filename', data_key='img', dtype=dtype)
        
class SimpleITKVolumeAnnotationReader(SimpleITKVolumeReader):
    """Inherited from SimpleITKVolumeReader, read 3D volume annotation from file."""
    def __init__(self):
        super().__init__(input_key='gt_semantic_seg', data_key='gt_semantic_seg', dtype=np.uint8)

    def __call__(self, results):
        # call super to inherit.
        results = super().__call__(results)
        results[self.data_key] = results[self.data_key].astype(self.dtype)
        assert results[self.data_key].dtype == np.uint8, \
            f"Expected gt_semantic_seg to have dtype uint8, got {results[self.data_key].dtype} for file {results[self.input_key]}"
        return results

class NumpySurfaceReader():
    """Reads and selects K one dimensional surfaces from a numpy file.
    (K, W)
    """
    def __init__(self, select_surfaces: list = 'all', n_boundaries: int = None):
        """
        layout: list with binary values.
        n_boundaries: number of boundaries to emit as a masked placeholder (-1) when a
            sample has no surface annotation (e.g. RETOUCH). Defaults to None.
        """
        self.data_key = 'gt_surface'
        self.input_key = 'gt_surface'
        self.dtype = np.float32
        self.selected_surfaces = select_surfaces
        self.n_boundaries = n_boundaries

    def extract_metadata(self, results):
        file_path = str(results[self.input_key])
        slice_index = results.get('slice_index', None)
        slice_axis = results.get('slice_axis', 1)
        slice_axis = results.get('slice_axis', 1)
        layout = results.get('layout', None)
        return file_path, slice_index, slice_axis, layout
    
    def convert_to_layout(self, surfaces, layout):
        layout_idxes = np.where(layout)[0]
        assert len(layout_idxes) == surfaces.shape[0], f"Layout length {len(layout_idxes)} does not match number of surfaces {surfaces.shape[0]}"
        layout_surfaces = (-100) * np.ones((len(layout), surfaces.shape[1]), dtype=surfaces.dtype)
        layout_surfaces[layout_idxes] = surfaces
        return layout_surfaces
    
    def __call__(self, results):
        # Datasets without surface annotation (e.g. RETOUCH) carry no gt_surface file.
        # Emit (n_boundaries, W) filled with -100 so the boundary regression loss masks it out.
        if _is_missing(results.get(self.input_key, None)):
            assert self.n_boundaries is not None, \
                "n_boundaries must be set on NumpySurfaceReader to emit a placeholder gt_surface."
            W = results['img'].shape[-1]
            surfaces = (-100) * np.ones((self.n_boundaries, W), dtype=self.dtype)
            results[self.data_key] = surfaces
            results['num_surfaces'] = surfaces.shape[0]
            results['has_surfaces'] = 0
            return results
        file_path, slice_index, slice_axis, layout = self.extract_metadata(results)
        if slice_axis == 0:
            surfaces = np.load(file_path).astype(self.dtype)
            #assert surfaces.max() < 640, f"Unexpected surface values {surfaces.max()} in file {file_path}. Please check the file content and the slice_axis."
            surfaces = surfaces[:, :, slice_index]
        elif slice_axis == 2:
            surfaces = np.load(file_path).astype(self.dtype)
            #assert surfaces.max() < 640, f"Unexpected surface values {surfaces.max()} in file {file_path}. Please check the file content and the slice_axis."
            surfaces = surfaces[:, slice_index]
        else:
            raise ValueError(f"slice_axis must be 0 or 2, got {slice_axis}")
        
        if self.selected_surfaces != 'all':
            surfaces = surfaces[self.selected_surfaces]
        if layout is not None:
            surfaces = self.convert_to_layout(surfaces, layout)
        
        results[self.data_key] = surfaces
        results['num_surfaces'] = surfaces.shape[0]
        results['has_surfaces'] = 1
        return results

class NumpyPromptReader():
    """Reads a sparse prompts file with shape
    
    """
    def __init__(self, input_key=None):
        self.data_key = 'prompt_coords'
        # must contain sparse_prompts_*
        self.input_key_pattern = "sparse_prompts_"
        self.dtype = np.float32
        self.input_key = input_key

    def get_input_key(self, results):
        if self.input_key is None:
            # check keys for input_key_pattern
            matching_keys = [key for key in results.keys() if self.input_key_pattern in key]
            if len(matching_keys) == 0:
                raise ValueError(f"No key matching {self.input_key_pattern} found in results.")
            assert len(matching_keys) == 1, f"Multiple keys matching {self.input_key_pattern} found in results: {matching_keys}. Please ensure only one key matches the pattern."
            input_key = matching_keys[0]
        else:
            input_key = self.input_key
        return input_key
    
    def extract_metadata(self, results, input_key):
        file_path = str(results[input_key])
        
        slice_index = results.get('slice_index', None)
        slice_axis = results.get('slice_axis', 1)
        slice_axis = results.get('slice_axis', 1)
        return file_path, slice_index, slice_axis
    
    def __call__(self, results):
        input_key = self.get_input_key(results)
        file_path, slice_index, slice_axis = self.extract_metadata(results, input_key)
        assert slice_axis == 2, f"Only slice_axis == 2 is supported for NumpyPromptReader, got {slice_axis}"
        surfaces = np.load(file_path)[:, slice_index] # (L, 2, num_prompts_per_boundary_per_bscan)
        del results[input_key] # remove the sparse_prompts key from results to save memory
        results[self.data_key] = surfaces.astype(self.dtype)
        #results['num_surfaces'] = surfaces.shape[0]
        return results


class NumpySurfaceReader2D():
    """Reads K one two dimensional surfaces from a numpy file.
    (K, H, W)
    """
    def __init__(self):
        self.data_key = 'gt_surface'
        self.input_key = 'gt_surface'
        self.dtype = np.float32
    
    def extract_metadata(self, results):
        file_path = str(results[self.input_key])
        return file_path
    
    def __call__(self, results):
        file_path = self.extract_metadata(results)
        surfaces = np.load(file_path)
        results[self.data_key] = surfaces.astype(self.dtype)
        results['num_surfaces'] = surfaces.shape[0]
        return results