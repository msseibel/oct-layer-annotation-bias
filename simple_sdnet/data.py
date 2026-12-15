"""Multi-dataset B-scan loading for supervised simple_sdnet training.

Records come from data/splits.json (one entry per volume) and become one sample per annotated
B-scan. Images and boundaries are read and augmented with an earlier SDNet transform
suite (vendored in simple_sdnet/vendor, see PROVENANCE.md): the `big_train_layers_minmax` /
`big_valid_layers_minmax` pipelines, i.e. native-resolution 352x320 crops that keep the retina
inside, flips, flattening, noise / smoothing / contrast, per-image min-max scaling.

Two steps are new (LabelFrame, right after the boundary reader, so in the stored pixel frame):
  1. the arm's label operations: lateral shift (new(x) = line(x - s)) and per-line row shift
     (data/label_ops/<arm>.json, see simple_sdnet/tools/make_label_ops.py);
  2. scattering the stored lines into the shared frame (simple_sdnet.frame, frame "v1" = GLOBAL or
     "iowa"); slots the dataset does not annotate, and dropped lines, are filled with MISSING (< 0),
     which every transform and the loss treat as "not annotated".
Injected bias (simple_sdnet/tools/make_injection_ops.py): a label op may carry
`beta_um` (one value for the dataset) and `volume_beta_um` ({volume: value}). beta is in the bias sign
convention (edge - line: beta > 0 moves every line of the B-scan UP by beta um); it becomes the row
shift -beta / axial_um of the volume (source pixels), on top of `row_shift_px`.
Style prompt (simple_sdnet/style.py): a record may carry
`style` (axial um per main slot, bias sign, and a lateral shift in um), drawn per B-scan access by
BScanDataset; LabelFrame applies it in source pixels on top of the arm's label operations, and
`keep_slots` masks every other slot out of the loss.
B-scan selection: a split file with a `bscans` entry per dataset ({volume: [indices]}) restricts the
index to those B-scans (splits_injection_v1.json); without it every annotated B-scan is used.

Validation is deterministic: the random crop is seeded per sample, and no augmentation is applied.
"""
import hashlib
import json
import os
import zlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from monai.transforms import Compose, Lambdad, RandAdjustContrastd, RandGaussianNoised, RandGaussianSmoothd, RandomOrder
from torch.utils.data import Dataset

from . import frame
from .vendor import augmentations, readers

MISSING = -100.0
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------------------------
# label operations + shared frame
# ---------------------------------------------------------------------------------------------
def load_label_ops(arm_or_path):
    path = arm_or_path if arm_or_path.endswith(".json") else os.path.join(REPO, "data", "label_ops", f"{arm_or_path}.json")
    with open(path) as f:
        return json.load(f)["datasets"]


def shift_x(line, s):
    """new(x) = line(x - s) with linear interpolation; columns whose source is unannotated stay
    unannotated (same semantics as sanity_checks.shift_x)."""
    if s == 0:
        return line
    x = np.arange(len(line), dtype=np.float64)
    ok = line >= 0
    if ok.sum() < 2:
        return np.full_like(line, MISSING)
    out = np.interp(x - s, x[ok], line[ok], left=MISSING, right=MISSING)
    src = np.clip(np.rint(x - s).astype(int), 0, len(line) - 1)
    out[~ok[src]] = MISSING
    return out.astype(line.dtype)


def trim_flat_ends(local, min_run=2):
    """Mark leading / trailing runs of exactly equal values (>= min_run columns) as unannotated:
    a converter that extends a curve to the image border by clamping (np.interp) leaves such runs,
    which are not annotation. A drawn float line is never exactly constant over several columns."""
    out = local.copy()
    for row in out:
        ok = np.nonzero(row >= 0)[0]
        if len(ok) < 2:
            continue
        for idx in (ok, ok[::-1]):
            v, n = row[idx[0]], 0
            while n < len(idx) and row[idx[n]] == v:
                n += 1
            if n >= min_run:
                row[idx[:n - 1]] = MISSING        # keep the last clamped column (the true end point)
    return out


def injected_beta_um(op, volume):
    """Injected bias of a volume in um, bias sign convention (> 0 = lines moved up)."""
    return float(op.get("beta_um", 0.0)) + float((op.get("volume_beta_um") or {}).get(volume, 0.0))


class LabelFrame:
    """(L_local, W) stored lines -> (G, W) shared frame, after the arm's label operations."""

    def __init__(self, label_ops, frame_name="v1", keep_slots=None):
        """keep_slots: slot names to keep (None = all); the others are set to MISSING (not trained)."""
        self.ops = label_ops
        self.frame_name = frame_name
        self.n_slots = len(frame.slots(frame_name))
        self.slots = {d: frame.slot_index(d, frame_name) for d in frame.DATASETS}
        self.keep = None if keep_slots is None else {frame.slots(frame_name).index(n) for n in keep_slots}

    def __call__(self, results):
        ds = results["dataset"]
        local = np.asarray(results["gt_surface"], dtype=np.float32)
        local = np.where(np.isfinite(local) & (local > 0), local, MISSING)   # 0 / NaN / codes = unannotated
        if frame.DATASETS[ds].get("trim_flat_ends"):
            local = trim_flat_ends(local)
        # datasets without label operations (evaluation-only sets) keep their stored lines
        op = self.ops.get(ds) or dict(row_shift_px=[0.0] * local.shape[0], col_shift=0.0)
        rows = np.asarray(op["row_shift_px"], dtype=np.float32)
        assert len(rows) == local.shape[0], f"{ds}: {local.shape[0]} stored lines, label ops for {len(rows)}"
        beta = injected_beta_um(op, results.get("volume"))
        if beta:
            rows = rows - np.float32(beta / float(results["axial_um"]))
        col = float(op["col_shift"])
        style_ax = None
        if results.get("style") is not None:                 # style prompt: bias sign, um -> source px
            from .style import style_to_slots
            style_ax, lat_um = style_to_slots(results["style"], self.frame_name)
            style_ax = style_ax / np.float32(results["axial_um"])
            col += lat_um / float(results["lateral_um"])
        out = np.full((self.n_slots, local.shape[1]), MISSING, dtype=np.float32)
        for i, g in enumerate(self.slots[ds]):
            if g is None or (self.keep is not None and g not in self.keep):
                continue
            line = shift_x(local[i], col)
            r = rows[i] - (style_ax[g] if style_ax is not None else 0.0)
            out[g] = np.where(line >= 0, line + r, MISSING)
        results["gt_surface"] = out
        results["has_surfaces"] = 1
        return results


class ResampleToSpacing:
    """Resample the B-scan plane to a common pixel spacing (target_um = (axial, lateral) um/px).

    Each volume uses its own header spacing (record keys axial_um / lateral_um), so e.g. DOCTR eyes
    with 11.1-13.3 um/A-scan all end at the target. Only the B-scan plane is touched (rows and
    A-scans), never the B-scan axis. Image: bilinear, antialiased (HCMS and A2A are downsampled
    laterally). gt_surface: the curve is resampled along x and its row values rescaled, with the
    same half-pixel-centre convention as ResizeWithCoordinatesd. Applied after LabelFrame, so the
    arms' label operations stay in source pixels. Records scale_h / scale_w (new / source px);
    ResizeWithCoordinatesd multiplies its own factor onto them, so errors convert back to source px.
    """

    def __init__(self, target_um):
        self.axial, self.lateral = float(target_um[0]), float(target_um[1])

    def __call__(self, results):
        img = np.asarray(results["img"])
        H, W = img.shape[-2:]
        h = max(1, int(round(H * float(results["axial_um"]) / self.axial)))
        w = max(1, int(round(W * float(results["lateral_um"]) / self.lateral)))
        results["scale_h"], results["scale_w"] = h / H, w / W
        if (h, w) == (H, W):
            return results
        t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))
        lead = t.shape[:-2]
        t = F.interpolate(t.reshape(1, -1, H, W), size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        results["img"] = t.reshape(*lead, h, w).numpy()
        if "gt_surface" in results:                   # unlabelled donors (SVDNA extra pools) carry no lines
            results["gt_surface"] = augmentations.ResizeWithCoordinatesd(["gt_surface"], (h, w))._resize_surface(
                np.asarray(results["gt_surface"], dtype=np.float32), H, W)
        bbox = results.get("bbox")
        if bbox is not None and int(bbox[0]) >= 0 and int(bbox[1]) > int(bbox[0]):   # RETOUCH retina box, rows
            results["bbox"] = np.array([int(np.floor(bbox[0] * h / H)), int(np.ceil(bbox[1] * h / H))], dtype=np.int64)
        return results


class PadToMinHeight:
    """Evaluation step: pad a B-scan that is shorter than the network input (after
    ResampleToSpacing) at the BOTTOM to `min_h` rows with its minimum intensity. Without it the crop keeps
    the short image and the resize stretches it to the input height, i.e. the network would see the
    anatomy at a different axial scale (DOCTR SELFF-OCT: 200 rows x 5.6 um = 289 rows on the 3.87 um grid,
    input 352). Bottom padding leaves gt_surface rows and the bbox unchanged. No-op for the paper's
    evaluation sets (all >= 352 rows on the common grid)."""

    def __init__(self, min_h):
        self.min_h = int(min_h)

    def __call__(self, results):
        img = results["img"]
        H = img.shape[-2]
        if H >= self.min_h:
            return results
        pad = self.min_h - H
        if isinstance(img, torch.Tensor):
            fill = img.min()
            extra = torch.full(img.shape[:-2] + (pad, img.shape[-1]), float(fill), dtype=img.dtype, device=img.device)
            results["img"] = torch.cat([img, extra], dim=-2)
        else:
            a = np.asarray(img)
            widths = [(0, 0)] * a.ndim
            widths[-2] = (0, pad)
            results["img"] = np.pad(a, widths, mode="constant", constant_values=a.min())
        return results


class RetinaFromImage:
    """Evaluation step: attach `retina_est` (2, W) = (top, rpe) rows from the image alone
    (augmentations.estimate_retina_surfaces; -1 where a column holds no tissue), so that the crop's
    vertical placement does not read the labels (retina_source='intensity'). Runs after
    ResampleToSpacing, so the estimate lives on the same grid as the crop. The crop pops it again."""

    def __call__(self, results):
        top, rpe, valid = augmentations.estimate_retina_surfaces(np.asarray(results["img"]))
        est = np.stack([top, rpe]).astype(np.float32)
        est[:, ~valid] = -1.0
        results["retina_est"] = est
        return results


def bscan_seed(record, seed=0):
    """Seed of the deterministic evaluation crop from the image identity (file, B-scan), not from the
    record's position in a list: the same B-scan gets the same crop in every set, run and annotation
    set (e.g. both Chiu graders)."""
    key = f"{os.path.realpath(record['filename'])}|{int(record['slice_index'])}".encode()
    return (seed * 1_000_003 + zlib.crc32(key)) % 2**32


def svdna(src, donor, k):
    """SVDNA style transfer (Koch et al., MICCAI 2022), batched.

    src, donor: (B, H, W) float tensors in [0, 1], same size; k: (B,) ints. Keeps the source's first
    k singular components (content) and takes the donor's remaining ones (noise / texture), clips to
    [0, 1] and histogram-matches the result to the donor (exact, by ranks). Labels are unchanged.
    """
    Us, Ss, Vs = torch.linalg.svd(src, full_matrices=False)
    Ud, Sd, Vd = torch.linalg.svd(donor, full_matrices=False)
    m = torch.arange(Ss.shape[-1], device=src.device)[None] < k[:, None]          # (B, r)
    U = torch.where(m[:, None, :], Us, Ud)
    S = torch.where(m, Ss, Sd)
    V = torch.where(m[:, :, None], Vs, Vd)
    out = (U * S[:, None, :]) @ V
    out = out.clamp(0.0, 1.0).flatten(1)
    matched = torch.empty_like(out)
    matched.scatter_(1, out.argsort(dim=1), donor.flatten(1).sort(dim=1).values)
    return matched.view_as(src)


class SVDNAd:
    """Training-pipeline step: replaces results['img'] (after the first min-max rescaling) by its SVDNA
    transfer to results['svdna_donor'] (a same-size image in [0, 1], attached by BScanDataset)."""

    def __init__(self, k_min=20, k_max=50):
        self.k_min, self.k_max = int(k_min), int(k_max)

    def __call__(self, results):
        donor = results.pop("svdna_donor", None)
        if donor is None:
            return results
        img = torch.as_tensor(np.asarray(results["img"]), dtype=torch.float32)
        d = torch.as_tensor(np.asarray(donor), dtype=torch.float32).reshape(img.shape)
        k = torch.randint(self.k_min, self.k_max + 1, (1,))
        out = svdna(img.reshape(1, *img.shape[-2:]), d.reshape(1, *d.shape[-2:]), k)
        results["img"] = out.reshape(img.shape).numpy()
        return results


# ---------------------------------------------------------------------------------------------
# pipelines (from the earlier SDNet code base, big_*_layers_minmax branches)
# ---------------------------------------------------------------------------------------------
def build_pipeline(train, label_ops, image_size=(352, 320), crop_allow_space_outside_retina=0.25,
                   target_spacing_um=None, svdna_k=(20, 50), frame_name="v1", keep_slots=None,
                   eval_crop="label"):
    """target_spacing_um = (axial, lateral): resample every B-scan to that pixel spacing before the
    crop (None = source pixels).
    eval_crop (validation pipeline only): 'label' = the crop fits the retina from gt_surface (training
    validation); 'image' = from the image alone (RetinaFromImage), so the network input does not depend on
    which annotation set a B-scan is evaluated under (the paper's evaluation)."""
    keys = ["img", "gt_surface"]
    head = [readers.SimpleITKMulti2DSliceImageReader(),
            readers.NumpySurfaceReader("all"),
            LabelFrame(label_ops, frame_name, keep_slots),
            readers.BBoxSliceReader()]
    if target_spacing_um is not None:
        head.append(ResampleToSpacing(target_spacing_um))
    assert eval_crop in ("label", "image"), eval_crop
    label_free = (not train) and eval_crop == "image"
    if not train:
        head.append(PadToMinHeight(image_size[0]))
    if label_free:
        head.append(RetinaFromImage())
    crop = augmentations.CropCareLessWithRelativeCoordinatesd(
        keys=keys, source_key="img", select_fn="random", spatial_size=image_size,
        max_portion_outside_of_retina=crop_allow_space_outside_retina, try_fit_retina=True,
        retina_source="intensity" if label_free else "gt")
    resize = augmentations.ResizeWithCoordinatesd(keys=keys, target_size=image_size)
    if not train:
        return Compose(head + [crop, resize,
                               augmentations.InstanceRescaling01(["img"], recompute_min_max=True),
                               augmentations.ConvertToTorch()])
    noise_and_clip = Compose([RandGaussianNoised(keys=["img"], mean=0.0, std=0.2, prob=0.2),
                              Lambdad(keys=["img"], func=lambda x: torch.clamp(x, 0.0, 1.0))])
    return Compose(head + [
        augmentations.RandFlattenRetinad(order=3, prob=0.25, keys=["img"], interpolation={"img": "bilinear"}),
        crop, resize,
        augmentations.RandFlipWithCoordinatesd(keys=keys, prob=0.5, spatial_axis=1),
        augmentations.InstanceRescaling01(["img"]),
        SVDNAd(*svdna_k),                       # no-op unless BScanDataset attached a donor
        RandomOrder([noise_and_clip,
                     RandGaussianSmoothd(keys=["img"], sigma_x=(0.0, 1.5), sigma_y=(0.0, 1.5), prob=0.2),
                     RandAdjustContrastd(keys=["img"], gamma=(0.8, 2.0), prob=0.2)]),
        augmentations.InstanceRescaling01(["img"], recompute_min_max=True),
        augmentations.ConvertToTorch(),
    ])


# ---------------------------------------------------------------------------------------------
# B-scan index
# ---------------------------------------------------------------------------------------------
def spacing_um(img_path, axial_override=None, lateral_override=None):
    """(axial, lateral) um/px of a volume's B-scan plane from its header (sitk x = A-scan / lateral,
    y = axial). Headers are in mm (OCTA500, DOCTR, OCT5k) or um (HCMS, HEG, A2A): < 0.1 means mm."""
    import SimpleITK as sitk
    r = sitk.ImageFileReader()
    r.SetFileName(img_path)
    r.ReadImageInformation()
    lat, ax = r.GetSpacing()[0], r.GetSpacing()[1]
    um = lambda v: float(v * 1000 if v < 0.1 else v)
    return (float(axial_override) if axial_override is not None else um(ax),
            float(lateral_override) if lateral_override is not None else um(lat))


def _axial_um(img_path, override):
    return spacing_um(img_path, override)[0]


def build_index(split, datasets, data_root, splits_json=None, min_valid_frac=0.5, cache_dir=None):
    """One record per B-scan whose ILM and BM (first / last stored line) are annotated in at
    least `min_valid_frac` of the columns. Cached per (split, dataset) as JSON."""
    splits_json = splits_json or os.path.join(REPO, "data", "splits.json")
    if not os.path.isabs(splits_json):
        splits_json = os.path.join(REPO, splits_json)
    spec_all = json.load(open(splits_json))["datasets"]
    records = []
    for ds in datasets:
        meta = frame.DATASETS[ds]
        vols = spec_all[ds]["volumes"][split]
        bsel = spec_all[ds].get("bscans")                    # {volume: [B-scan indices]} or None
        # new data or record fields -> new cache ("v2": records carry lateral_um)
        key_items = ["v2", meta["bfile"], meta["axial_um"], meta.get("lateral_um")] + vols
        if bsel is not None:
            key_items += [bsel[v] for v in vols]
        key = hashlib.md5(json.dumps(key_items).encode()).hexdigest()[:8]
        cache = os.path.join(cache_dir, f"index_{ds}_{split}_{min_valid_frac}_{key}.json") if cache_dir else None
        if cache and os.path.exists(cache):
            recs = json.load(open(cache))
        else:
            recs = []
            for vol in vols:
                d = os.path.join(data_root, vol)
                B = np.load(os.path.join(d, meta["bfile"]))
                ok = (B[0] > 0) & (B[-1] > 0)                       # (n_bscans, W)
                img = os.path.join(d, "data.nii.gz")
                um, lat_um = spacing_um(img, meta["axial_um"], meta.get("lateral_um"))
                keep = np.nonzero(ok.mean(axis=1) >= min_valid_frac)[0]
                if bsel is not None:
                    want = np.asarray(bsel[vol], dtype=int)
                    missing = sorted(set(want.tolist()) - set(keep.tolist()))
                    assert not missing, f"{vol}: selected B-scans fail min_valid_frac: {missing[:5]}"
                    keep = want
                for s in keep:
                    recs.append(dict(dataset=ds, volume=vol, filename=img, gt_surface=os.path.join(d, meta["bfile"]),
                                     slice_index=int(s), slice_axis=2, axial_axis=1, axial_um=um,
                                     lateral_um=lat_um))
            if cache:                            # atomic: parallel runs may build the same cache
                os.makedirs(cache_dir, exist_ok=True)
                tmp = f"{cache}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    json.dump(recs, f)
                os.replace(tmp, cache)
        records += recs
    return records


def subsample_evenly(records, n_max):
    """Deterministic, evenly spaced subset (keeps the volume mix of a sorted index)."""
    if n_max is None or len(records) <= n_max:
        return records
    idx = np.round(np.linspace(0, len(records) - 1, n_max)).astype(int)
    return [records[i] for i in idx]


class _DonorDraw(Dataset):
    def __init__(self, records, picks, donor_pipeline, seed):
        self.records, self.picks, self.donor_pipeline, self.seed = records, picks, donor_pipeline, seed

    def __len__(self):
        return len(self.picks)

    def __getitem__(self, j):
        np.random.seed((self.seed * 7_919 + j) % 2**32)          # random but reproducible crop
        random.seed(self.seed * 7_919 + j)
        img = np.asarray(self.donor_pipeline(dict(self.records[self.picks[j]]))["img"], dtype=np.float32)
        return torch.from_numpy(img.astype(np.float16))


def build_donor_bank(records, by_ds, donor_pipeline, n_per_ds, seed, num_workers, extra_pools=None):
    """{pool: float16 array (n, 1, H, W)} of random donor crops, read in parallel once.
    Pools are the training datasets (`records` / `by_ds`, labelled pipeline) plus `extra_pools`
    {name: (records, unlabelled pipeline)} of image-only sources."""
    rng = np.random.default_rng(seed)
    jobs = {ds: (records, by_ds[ds], donor_pipeline) for ds in sorted(by_ds)}
    for name, (recs, pipe) in (extra_pools or {}).items():
        jobs[name] = (recs, list(range(len(recs))), pipe)
    bank = {}
    for name, (recs, idx_all, pipe) in jobs.items():
        idx = rng.choice(idx_all, size=min(n_per_ds, len(idx_all)), replace=False)
        loader = torch.utils.data.DataLoader(_DonorDraw(recs, idx.tolist(), pipe, seed), batch_size=16,
                                             num_workers=num_workers)
        bank[name] = torch.cat(list(loader)).numpy()
    print("[svdna] donor bank: " + ", ".join(f"{d} {len(v)}" for d, v in bank.items()), flush=True)
    return bank


def unlabelled_records(data_root, folder, slice_axis=2, axial_axis=1, min_bbox_rows=20):
    """One record per B-scan of every volume under data_root/folder that has a retina box in its
    bboxes.json (RETOUCH layout): image-only SVDNA donors (no lines are read)."""
    import glob as _glob
    recs = []
    for img in sorted(_glob.glob(os.path.join(data_root, folder, "*", "data.nii.gz"))):
        bpath = os.path.join(os.path.dirname(img), "bboxes.json")
        if not os.path.exists(bpath):
            continue
        ax_um, lat_um = spacing_um(img)
        for si, b in enumerate(json.load(open(bpath)).get("bscans", [])):
            if b.get("bbox_ymin") is None or b.get("bbox_ymax") is None:
                continue
            if b["bbox_ymax"] - b["bbox_ymin"] < min_bbox_rows:
                continue
            recs.append(dict(dataset=folder, filename=img, slice_index=si, slice_axis=slice_axis,
                             axial_axis=axial_axis, axial_um=ax_um, lateral_um=lat_um))
    return recs


def build_unlabelled_donor_pipeline(image_size, target_spacing_um):
    """Image-only donor crop: read B-scan, retina box (bboxes.json), resample (box rescaled),
    retina-aware random crop, min-max rescale. Same crop and intensity steps as the labelled donors."""
    head = [readers.SimpleITKMulti2DSliceImageReader(), readers.BBoxSliceReader()]
    if target_spacing_um is not None:
        head.append(ResampleToSpacing(target_spacing_um))
    crop = augmentations.CropCareLessWithRelativeCoordinatesd(
        keys=["img"], source_key="img", select_fn="random", spatial_size=image_size,
        max_portion_outside_of_retina=0.25, try_fit_retina=True)
    return Compose(head + [crop, augmentations.ResizeWithCoordinatesd(keys=["img"], target_size=image_size),
                           augmentations.InstanceRescaling01(["img"], recompute_min_max=True)])


def worker_single_thread(_):
    """DataLoader worker_init_fn: one intra-op thread per worker (SVDNA's SVDs would otherwise
    oversubscribe the CPU with one thread pool per worker)."""
    torch.set_num_threads(1)


class BScanDataset(Dataset):
    OUT_KEYS = ("img", "gt_surface", "dataset_id", "axial_um", "scale_h", "scale_w", "flipped", "slice_index")

    def __init__(self, records, pipeline, train, seed=0, svdna_mode=None, donor_pipeline=None,
                 donor_bank_per_dataset=256, bank_workers=12, extra_donor_pools=None,
                 style_sampler=None, cond_mode=None, cond_datasets=None, fixed_style=None,
                 eval_seed="index"):
        """svdna_mode (training only): None = no style transfer; 'cross' = donor dataset drawn
        uniformly from ALL datasets in `records` (own included), so the style is independent of the
        sample's dataset; 'within' = donor from the sample's own dataset (matched-degradation
        control). In both modes every sample is transferred (no raw images, which would carry their
        own dataset's style). Donors are random B-scans of the donor dataset run through
        `donor_pipeline` (validation-style: resample, random crop, min-max). For speed they are drawn
        once into a bank of `donor_bank_per_dataset` random B-scans per dataset (built in the main
        process, shared by the DataLoader workers) and picked from it with a random horizontal flip.
        extra_donor_pools {name: (records, pipeline)}: image-only sources (e.g. RETOUCH Cirrus) that
        join the 'cross' donor draw as further pools (uniform over all pools); never trained on.

        Style prompt (simple_sdnet/style.py): style_sampler(rng) draws a style for EVERY __getitem__
        (training: a new one at every access; validation: deterministic per index, since the rng is
        seeded per sample); fixed_style applies one given style to every sample instead (evaluation).
        cond_mode adds `cond` to the sample: 'style' = the prompt vector of the applied style (lateral
        sign follows the flip), 'zero' = zeros of the same size (no-prompt control), 'dataset' = one-hot
        of the sample's dataset over cond_datasets (injection E4 S3b); None = no `cond`."""
        self.records, self.pipeline, self.train, self.seed = records, pipeline, train, seed
        assert eval_seed in ("index", "bscan"), eval_seed
        self.eval_seed = eval_seed
        assert cond_mode in (None, "style", "zero", "dataset"), cond_mode
        assert not (style_sampler is not None and fixed_style is not None)
        self.style_sampler, self.fixed_style, self.cond_mode = style_sampler, fixed_style, cond_mode
        self.cond_datasets = list(cond_datasets or [])
        if cond_mode == "dataset":
            assert self.cond_datasets, "cond_mode 'dataset' needs cond_datasets"
        self.ds_names = sorted(frame.DATASETS)
        assert svdna_mode in (None, "cross", "within"), svdna_mode
        self.svdna_mode, self.donor_pipeline = svdna_mode, donor_pipeline
        self.by_ds = {}
        for i, r in enumerate(records):
            self.by_ds.setdefault(r["dataset"], []).append(i)
        self.bank = None
        if train and svdna_mode is not None:
            assert not extra_donor_pools or svdna_mode == "cross", "extra donor pools only make sense in cross mode"
            self.bank = build_donor_bank(records, self.by_ds, donor_pipeline, donor_bank_per_dataset, seed, bank_workers,
                                         extra_pools=extra_donor_pools)

    def _donor(self, ds):
        pool = sorted(self.bank) if self.svdna_mode == "cross" else [ds]
        bank = self.bank[random.choice(pool)]
        img = bank[random.randrange(len(bank))].astype(np.float32)
        return img[..., ::-1].copy() if random.random() < 0.5 else img

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        if not self.train:                       # deterministic crop for validation / test
            # eval_seed 'index': seeded by the position in the list (training validation);
            # 'bscan': by the image identity (bscan_seed), the paper's evaluation
            sd = (bscan_seed(self.records[i], self.seed) if self.eval_seed == "bscan"
                  else (self.seed * 1_000_003 + i) % 2**32)
            np.random.seed(sd)
            random.seed(sd)
        r = dict(self.records[i])
        if self.train and self.svdna_mode is not None:
            r["svdna_donor"] = self._donor(r["dataset"])
        if self.style_sampler is not None:
            r["style"] = self.style_sampler(random)
        elif self.fixed_style is not None:
            r["style"] = self.fixed_style
        out = self.pipeline(r)
        img = torch.as_tensor(np.asarray(out["img"]), dtype=torch.float32)
        if img.ndim == 2:
            img = img[None]
        extra = {}
        if self.cond_mode is not None:
            from .style import PROMPT_DIM, prompt_vector, zero_style
            if self.cond_mode == "dataset":
                c = np.zeros(len(self.cond_datasets), np.float32)
                c[self.cond_datasets.index(r["dataset"])] = 1.0
            elif self.cond_mode == "zero":
                c = np.zeros(PROMPT_DIM, np.float32)
            else:
                c = prompt_vector(r.get("style") or zero_style(), flipped=bool(out.get("flipped", 0)))
            extra["cond"] = torch.from_numpy(c)
        return dict(**extra, img=img,
                    gt_surface=torch.as_tensor(np.asarray(out["gt_surface"]), dtype=torch.float32),
                    dataset_id=self.ds_names.index(r["dataset"]),
                    axial_um=float(r["axial_um"]),
                    scale_h=float(out.get("scale_h", 1.0)), scale_w=float(out.get("scale_w", 1.0)),
                    flipped=int(out.get("flipped", 0)), slice_index=int(r["slice_index"]),
                    index=i)


def sampling_weights(records, alpha):
    """Per-record weight so that dataset d is drawn with probability ~ n_d ** alpha
    (alpha = 1: proportional to size, 0: every dataset equally often)."""
    names = [r["dataset"] for r in records]
    counts = {d: names.count(d) for d in set(names)}
    p_ds = {d: c ** alpha for d, c in counts.items()}
    z = sum(p_ds.values())
    w = np.array([p_ds[d] / z / counts[d] for d in names])
    return torch.as_tensor(w, dtype=torch.double), {d: p_ds[d] / z for d in sorted(counts)}
