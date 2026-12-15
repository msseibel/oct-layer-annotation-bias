"""Evaluation of the injected-bias experiments, and the prediction caches every other evaluation reads.

Run names: S0 = native model (seeds 0, 1), S1 / S1v2 = shifted model, S2 / S2b = random-shift control
(S2: per volume, S2b: per B-scan access), S3b = ID model.

Two stages; predictions are cached per run, so the analysis can be rerun on a CPU node.

1. predict (GPU): every run's checkpoint on every evaluation set, identical inputs for all runs
   (stored = native labels, deterministic validation crop, the same record order and seed). Per
   B-scan, slot and A-scan (crop pixels of the common grid, 3.87 um/px axial):
     pos      raw soft-argmax of the slot's own column distribution (readout `raw`)
     spread   S = sum_z F(z) (1 - F(z)) = 0.5 E|B - B'| of the column distribution (F = its CDF);
              full depth (no window)
     pcross   P(B_{k+1} < B_k) for adjacent frame slots k, k+1 (independent columns): topology
   plus the native labels, um per crop pixel, volume and an input checksum (all runs must match).
   Cache: <run>/eval_inj/pred_<set>_<ckpt>.npz.

2. analyse (CPU): against a reference run (S0 seed 0), in the bias sign convention
   (reference - model; + = the model's line lies higher / shallower):
     delta     Delta_hat = pos_ref - pos_run in um. Per volume: median over the A-scans where the
               retina is present (native first and last line annotated). Per subject: mean of its
               volumes. Per dataset: mean over subjects, 95% cluster bootstrap over subjects (DOCTR:
               both eyes of a subject resampled together).
     beta      the shift of this volume's labels under the run's label ops (label_ops.json of the run):
               dataset beta (S1) for every volume of the dataset, test volumes included; volume beta
               (S2) for the train / valid volumes it lists, 0 for test volumes; 0 for test-only sets.
               A shift the network can infer (dataset shift; memorised training volume) gives
               delta ~ beta; an unseen volume's S2 shift gives delta ~ 0. r = delta / beta (S1).
     recovery  per run and set: OLS of the per-volume delta (mean over the dataset's annotated main
               slots) on the per-volume beta, pooled over the training datasets: slope 1 = the shift
               is reproduced, 0 = ignored. For S2, train vs valid separates memorised volumes (train
               slope ~ 1) from a shift predicted from the image (valid slope ~ 0).
     sd_vol    between-volume SD of the per-volume delta; compare with the S0 seed pair.
     noise     the S0 seed-1 run is analysed like every other run; its |delta| per (set, dataset,
               slot) is the noise floor. above_noise: the run's CI lies entirely outside
               [-|delta_seed|, +|delta_seed|].
     error     annotated slots, label columns only: bias = label - pred (bias sign) and MAD, against
               the native labels and against the run's injected labels (native - beta).
     spread    S per volume (median over A-scans, um), paired difference to the reference; for S2
               runs also the S expected for an equal mixture of {-D, 0, +D} around a Gaussian with
               the reference's S (expected_spread_mixture). The expectation is computed PER VOLUME from that
               volume's reference S (per_volume.csv spread_expected_um) and aggregated like spread_um
               (summary.csv spread_expected_S2_um).
     topology  per dataset and adjacent slot pair: share of A-scans whose raw positions cross, and
               the mean crossing probability pcross.

Evaluation sets:
  test   test split of the training datasets (ID) + the test-only / evaluation-only sets of the split
         file (HEG, AROI lines: OOD with labels); every annotated B-scan (evaluation v3, TEST_SPLITS)
  train  train split of the training datasets, --n_per_volume evenly spaced B-scans per volume
  valid  valid split, same
  ood    labelled OOD sets outside the injection split (--ood_splits, default data/eval_ood_v1.json:
         Chiu 2015 DME, graders 1 and 2 as chiu2015 / chiu2015_r2). Columns with fluid (frame.DATASETS
         fluid_file, mapped onto crop columns) are excluded from every value and reported separately
         (delta_fluid_um in per_volume.csv / summary.csv).
  ood2   held-out label sets for the bias-free evaluation (--ood2_splits, default data/eval_ood_v2.json):
         DOCTR SELFF-OCT test eyes (not in the paper), HEG with its own and OCTAVE's labels, OCT5k graders 1-3, OCTAVE, Isfahan DME
         manual / semi-automatic; annotation sets of the same images on identical B-scans (SAME_IMAGES).
  goals  GOALS circumpapillary B-scans with labels, native pixel grid, no resampling (data/eval_goals_v1.json; not in the paper).
The similarity regression on p(j | x) is in probe_injection.py.

Usage (GPU for the predictions, from the repo root):
  python evaluate_injection.py --ref outputs/inj7/inj_S0_seed0/<ts> \
      --runs outputs/inj7/inj_S0_seed1/<ts> outputs/inj7/inj_S1v2_P1_d15p5_seed0/<ts> ... --out outputs/inj_eval
Analysis only (cached predictions): add --skip_predict (CPU is enough).
Smoke test: --limit 16 (B-scans per dataset and set) --out <scratch>.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from simple_sdnet import data, frame  # noqa: E402
import evaluate  # noqa: E402  (load_model, find_ckpt)

# Checkpoints written with numpy 2 pickle numpy objects as `numpy._core.*`; under numpy 1.x (`numpy.core`)
# they do not unpickle. Alias the modules so torch.load can unpickle them (load only).
if not hasattr(np, "_core"):
    import importlib
    sys.modules.setdefault("numpy._core", importlib.import_module("numpy.core"))
    for _m in ("multiarray", "numeric", "_multiarray_umath", "umath", "fromnumeric"):
        try:
            sys.modules.setdefault(f"numpy._core.{_m}", importlib.import_module(f"numpy.core.{_m}"))
        except ImportError:
            pass

SETS = ("test", "train", "valid", "ood", "ood2", "goals")
OOD_SPLITS = "data/eval_ood_v1.json"
OOD2_SPLITS = "data/eval_ood_v2.json"
GOALS_SPLITS = "data/eval_goals_v1.json"   # set "goals": GOALS on its native pixel grid (frame.py)
N_BOOT = 2000
FRAME = "iowa"
# Evaluation rule: all B-scans of every evaluated set (no --n_per_volume subsample;
# the split's own cap of 100 equidistant B-scans per volume stays), and a network input that depends on the
# image only: the crop is placed from the image (data.RetinaFromImage, eval_crop='image') and seeded by the
# B-scan's identity (data.bscan_seed). Cached predictions carry the version in their name, so caches of the
# earlier evaluation (label-placed crop, list-position seed) are never mixed in.
EVAL_VERSION = "v2"
# Evaluation v3 of the set `test` (the paper's): every annotated B-scan of the test volumes, without the split's cap of
# 100 equidistant B-scans per volume (a training-size decision; the metrics weight volumes and subjects equally, so the
# cap balanced nothing). The B-scans come from TEST_SPLITS (make_alltest_split.py: the injection split without `bscans`;
# same volumes, min_valid_frac as before). Caches of `test` carry the set's version (set_tag), so v2 and v3 never mix;
# the other sets (ood, ood2, ...) were never capped and keep their v2 caches.
TEST_SPLITS = "data/splits_injection_v1_alltest.json"
SET_VERSION = {"test": "v3"}
# annotation sets of the same images: their inputs must be identical B-scan by B-scan
SAME_IMAGES = [("chiu2015", "chiu2015_r2"), ("heg_obs", "heg_octave"), ("oct5k_g1", "oct5k_g2"), ("oct5k_g1", "oct5k_g3"),
               ("isfahan_manual", "isfahan_semiauto")]


def ckpt_tag(ckpt, limit=0):
    return f"{ckpt}_{EVAL_VERSION}" + (f"_limit{limit}" if limit else "")


def set_tag(tag, which):
    """The cache tag of set `which`: the checkpoint tag with that set's evaluation version (SET_VERSION)."""
    if which in SET_VERSION:
        assert tag.count(f"_{EVAL_VERSION}") == 1, tag
        return tag.replace(f"_{EVAL_VERSION}", f"_{SET_VERSION[which]}")
    return tag


def check_same_images(P, which):
    """Assert that annotation sets of the same images got identical inputs (checksum per B-scan)."""
    for a, b in SAME_IMAGES:
        ka = {(v, int(s)): c for d, v, s, c in zip(P["dataset"], P["volume"], P["slice_index"], P["checksum"]) if d == a}
        kb = {(v, int(s)): c for d, v, s, c in zip(P["dataset"], P["volume"], P["slice_index"], P["checksum"]) if d == b}
        if not ka and not kb:
            continue
        assert set(ka) == set(kb), f"{which}: {a} and {b} cover different B-scans ({len(set(ka) ^ set(kb))} differ)"
        bad = [k for k in ka if not np.isclose(ka[k], kb[k], rtol=1e-9)]
        assert not bad, f"{which}: {a} and {b} got different inputs on {len(bad)} B-scans, e.g. {bad[:3]}"
        print(f"[check] {which}: {a} / {b}: {len(ka)} B-scans, identical inputs", flush=True)


# ---------------------------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------------------------
def subject_of_volume(ds, vol):
    """As simple_sdnet/tools/make_injection_splits.py, but AROI parsed with a regex: one AROI volume is
    named DB__<patient>_... (double underscore), which the split script maps to the subject ''."""
    name = vol.split("/")
    if ds in ("doctr_spectralis", "doctr_selff"):
        return name[1]                                          # DOCTR-RELEASEv4/<subject>/<eye>/SD-OCT
    if ds == "aroi_lines":
        m = re.match(r"^DB_+([^_]+)_", name[-1])
        return m.group(1) if m else name[-1]
    return name[-1]


def per_volume_subsample(recs, n):
    """At most n evenly spaced records per volume (records of a volume are contiguous and sorted)."""
    if not n:
        return recs
    out, by = [], {}
    for r in recs:
        by.setdefault(r["volume"], []).append(r)
    for v in by:
        out += data.subsample_evenly(by[v], n)
    return out


def set_records(cfg, split_spec, which, data_root, n_per_volume, limit, ood_splits=OOD_SPLITS, ood2_splits=OOD2_SPLITS):
    train_ds = list(cfg["train_datasets"])
    splits_json = cfg["splits_json"]
    if which in ("ood", "ood2", "goals"):                    # labelled OOD sets outside the injection split
        path = {"ood": ood_splits, "ood2": ood2_splits, "goals": GOALS_SPLITS}[which]
        path = path if os.path.isabs(path) else os.path.join(REPO, path)
        datasets, splits_json = list(json.load(open(path))["eval_only"]), path
    elif which == "test":
        datasets = train_ds + [d for d in split_spec.get("test_only", []) + split_spec.get("eval_only", [])
                               if d in split_spec["datasets"] and d not in train_ds]
        assert os.path.basename(splits_json) == "splits_injection_v1.json", f"test split v3 derives from v1, not {splits_json}"
        splits_json = TEST_SPLITS                            # evaluation v3: every annotated B-scan (SET_VERSION)
    else:
        datasets = train_ds
    recs = []
    for ds in datasets:
        r = data.build_index("test" if which in ("ood", "ood2", "goals") else which, [ds], data_root, splits_json=splits_json,
                             min_valid_frac=cfg["min_valid_frac"])
        if which in ("train", "valid"):
            r = per_volume_subsample(r, n_per_volume)
        if limit:
            r = data.subsample_evenly(r, limit)
        recs += r
    return recs, datasets


# ---------------------------------------------------------------------------------------------
# stage 1: predictions
# ---------------------------------------------------------------------------------------------
class _CropStash:
    """Pipeline wrapper that remembers the horizontal crop offset of the last sample."""

    def __init__(self, pipe):
        self.pipe, self.x0 = pipe, -1

    def __call__(self, r):
        out = self.pipe(r)
        self.x0 = int(out.get("borders_cropped", [0, -1])[1])
        return out


class EvalDataset(data.BScanDataset):
    """BScanDataset (identical samples) plus, for datasets with a fluid file (frame.DATASETS
    fluid_file), the per-column fluid flag in crop columns. A crop column covers the source columns
    within half a crop pixel of (crop_x0 + c + 0.5) / scale_w - 0.5 (scale_w: source -> crop; the
    evaluation crop has the network size, so the final resize is the identity); it counts as fluid if
    any of them has a fluid pixel (fluid value 1; 255 = not graded)."""

    def __init__(self, records, pipeline, seed=0, eval_seed="bscan"):
        super().__init__(records, _CropStash(pipeline), train=False, seed=seed, eval_seed=eval_seed)

    def __getitem__(self, i):
        d = super().__getitem__(i)
        r = self.records[i]
        W = d["img"].shape[-1]
        fluid = np.zeros(W, dtype=bool)
        ff = frame.DATASETS[r["dataset"]].get("fluid_file")
        if ff:
            x0 = self.pipeline.x0
            assert x0 >= 0, "no crop offset recorded"
            import SimpleITK as sitk
            rd = sitk.ImageFileReader()
            rd.SetFileName(os.path.join(os.path.dirname(r["filename"]), ff))
            rd.ReadImageInformation()
            size = list(rd.GetSize())                          # (width, depth, n_bscans)
            rd.SetExtractIndex([0, 0, int(r["slice_index"])])
            rd.SetExtractSize([size[0], size[1], 1])
            m = sitk.GetArrayFromImage(rd.Execute())[0]        # (depth, width)
            col = (m == 1).any(axis=0)
            sw = float(d["scale_w"])
            c = np.arange(W)
            lo = np.floor((x0 + c) / sw - 0.5).astype(int)
            hi = np.ceil((x0 + c + 1) / sw - 0.5).astype(int)
            cs = np.concatenate([[0], np.cumsum(col)])
            lo, hi = np.clip(lo, 0, len(col)), np.clip(hi + 1, 0, len(col))
            fluid = (cs[hi] - cs[lo]) > 0
        d["fluid"] = torch.from_numpy(fluid)
        return d


def zero_cond_dim(cfg):
    """cond_dim of a conditioned run that is evaluated here; only zero-prompt runs (SP-0) are allowed: their
    prompt is always the zero vector, so feeding zeros is their only input. Prompted runs (SP: style, S3b:
    dataset one-hot) need their prompt and are evaluated by evaluate_style_prompt.py."""
    cd = int((cfg.get("model") or {}).get("cond_dim", 0) or 0)
    if cd and (cfg.get("style") or {}).get("prompt") != "zero":
        raise ValueError(f"conditioned run (cond_dim {cd}) with a non-zero prompt: use evaluate_style_prompt.py")
    return cd


@torch.no_grad()
def predict_set(model, cfg, recs, batch_size, num_workers, device):
    size = (cfg["image_height"], cfg["image_width"])
    cond_dim = zero_cond_dim(cfg)
    pipe = data.build_pipeline(False, data.load_label_ops("native"), size,
                               target_spacing_um=cfg.get("target_spacing_um"), frame_name=FRAME, eval_crop="image")
    dl = DataLoader(EvalDataset(recs, pipe, seed=0, eval_seed="bscan"), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers)
    out = {k: [] for k in ("pos", "spread", "pcross", "gt", "um_per_px", "checksum", "index", "flipped", "fluid")}
    for b in dl:
        img = b["img"].to(device)
        o = model(img, torch.zeros(img.shape[0], cond_dim, device=device)) if cond_dim else model(img)
        p = o["bnd_probs"].float()                              # (B, G, H, W)
        F = p.cumsum(2).clamp(0, 1)
        out["pos"].append(o["raw_positions"].float().cpu().numpy())
        out["spread"].append((F * (1 - F)).sum(2).cpu().numpy().astype(np.float16))
        out["pcross"].append((p[:, 1:] * (1 - F[:, :-1])).sum(2).cpu().numpy().astype(np.float16))
        out["gt"].append(b["gt_surface"].numpy().astype(np.float32))
        out["um_per_px"].append((b["axial_um"] / b["scale_h"]).numpy())
        out["checksum"].append(img.double().flatten(1).sum(1).cpu().numpy())
        out["index"].append(b["index"].numpy())
        out["flipped"].append(b["flipped"].numpy())
        out["fluid"].append(b["fluid"].numpy())
        for k in ("pos_ruleA", "pos_ruleB", "fallback",      # pixel classifiers (TCCT): extraction rules
                  "pos_soft"):                                # SD-LayerNet: soft-argmax before the ordering
            if k in o:
                out.setdefault(k, []).append(o[k].cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}
    assert (np.diff(out["index"]) == 1).all() and not out["flipped"].any()
    out["dataset"] = np.array([r["dataset"] for r in recs])
    out["volume"] = np.array([r["volume"] for r in recs])
    out["slice_index"] = np.array([r["slice_index"] for r in recs])
    out["H"] = np.int64(size[0])
    del out["index"], out["flipped"]
    return out


def cache_path(run, which, ckpt_tag):
    return os.path.join(run, "eval_inj", f"pred_{which}_{set_tag(ckpt_tag, which)}.npz")


def run_predictions(runs, args, device):
    """runs[0] is the reference; its data_root is used for every run (identical inputs; a run trained on
    another machine stores that machine's path) unless --data_root is given."""
    from omegaconf import OmegaConf
    root = args.data_root or OmegaConf.load(os.path.join(runs[0], "config_resolved.yaml"))["data_root"]
    for run in runs:
        ckpt = evaluate.find_ckpt(run, args.ckpt)
        tag = ckpt_tag(args.ckpt, args.limit)
        todo = [s for s in args.sets if args.overwrite or not os.path.exists(cache_path(run, s, tag))]
        if not todo:
            print(f"[predict] {run}: cached", flush=True)
            continue
        model, cfg = evaluate.load_model(run, ckpt, device)
        assert cfg.get("frame") == FRAME, f"{run}: frame {cfg.get('frame')}, expected {FRAME}"
        spec = json.load(open(os.path.join(run, "splits.json")))
        for which in todo:
            t0 = time.time()
            recs, _ = set_records(cfg, spec, which, root, args.n_per_volume, args.limit, args.ood_splits, args.ood2_splits)
            res = predict_set(model, cfg, recs, args.batch_size, args.num_workers, device)
            res["ckpt"] = np.array(os.path.relpath(ckpt, run))
            path = cache_path(run, which, tag)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **res)
            os.replace(tmp, path)
            print(f"[predict] {run} {which}: {len(recs)} B-scans, {time.time() - t0:.0f} s -> {path}", flush=True)
        del model
        if device != "cpu":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------
# stage 2: analysis
# ---------------------------------------------------------------------------------------------
def run_info(run):
    ops = json.load(open(os.path.join(run, "label_ops.json")))
    from omegaconf import OmegaConf
    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run, "config_resolved.yaml")), resolve=True)
    name = os.path.basename(os.path.dirname(os.path.normpath(run)))
    return dict(run=run, name=name, arm=cfg["arm"], seed=cfg["seed"], scenario=ops.get("config", {}).get("scenario", "?"),
                D_um=ops.get("config", {}).get("D_um"), ops=ops["datasets"], cfg=cfg)


def beta_of(info, ds, vol):
    """Injected shift (um, bias sign) of this volume's labels under the run's label ops."""
    return float(data.injected_beta_um(info["ops"].get(ds, {}), vol))


def cluster_mean(vals, subj, rng, n_boot=N_BOOT):
    """vals {volume: value}; mean over subjects of the subject means, 95% cluster-bootstrap CI."""
    by = {}
    for v, x in vals.items():
        if np.isfinite(x):
            by.setdefault(subj[v], []).append(x)
    s = np.array([np.mean(x) for x in by.values()])
    if len(s) == 0:
        return math.nan, math.nan, math.nan, 0
    if len(s) == 1:
        return float(s[0]), math.nan, math.nan, 1
    bs = s[rng.integers(0, len(s), (n_boot, len(s)))].mean(1)
    return float(s.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(s)


def expected_spread_mixture(offsets, weights, sigma):
    """S of a mixture of offsets c_o (shares pi_o) around N(0, sigma^2); """
    c = np.asarray(offsets, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    s = math.sqrt(2.0) * sigma

    def mean_abs(mu):
        if s == 0:
            return abs(mu)
        return s * math.sqrt(2 / math.pi) * math.exp(-mu ** 2 / (2 * s ** 2)) + mu * math.erf(mu / (s * math.sqrt(2)))
    return float(0.5 * sum(w[i] * w[j] * mean_abs(c[i] - c[j]) for i in range(len(c)) for j in range(len(c))))


def load_pred(run, which, tag):
    z = np.load(cache_path(run, which, tag), allow_pickle=False)
    return {k: z[k] for k in z.files}


def per_volume_stats(ref, P, slots, annotated_by, beta):
    """Per (dataset, volume, slot): median delta / spread / errors over the masked A-scans.
    beta {volume: um}: the run's injected shift (errors against the injected labels).
    Fluid columns (Chiu) are excluded from every value and reported separately (delta_fluid_um).
    Returns {(ds, vol, slot_name): dict}."""
    H = int(ref["H"])
    gt = ref["gt"]
    lab_ok = (gt > 0) & (gt < H)
    fluid_all = fluid_of(ref)
    out = {}
    for ds in np.unique(ref["dataset"]):
        own = [g for g in frame.FRAMES[FRAME]["lines"][ds] if g is not None]
        first, last = slots.index(own[0]), slots.index(own[-1])
        for vol in np.unique(ref["volume"][ref["dataset"] == ds]):
            b = np.nonzero((ref["dataset"] == ds) & (ref["volume"] == vol))[0]
            um = ref["um_per_px"][b][:, None]                                    # (nb, 1)
            fl = fluid_all[b]
            retina_any = lab_ok[b, first] & lab_ok[b, last]                      # (nb, W)
            retina, retina_fl = retina_any & ~fl, retina_any & fl
            for k, g in enumerate(slots):
                d = (ref["pos"][b, k] - P["pos"][b, k]) * um
                s_run = P["spread"][b, k].astype(np.float32) * um
                s_ref = ref["spread"][b, k].astype(np.float32) * um
                row = dict(n_cols=int(retina.sum()),
                           delta_um=float(np.median(d[retina])) if retina.any() else math.nan,
                           spread_um=float(np.median(s_run[retina])) if retina.any() else math.nan,
                           spread_ref_um=float(np.median(s_ref[retina])) if retina.any() else math.nan)
                if fl.any():
                    row.update(n_cols_fluid=int(retina_fl.sum()),
                               delta_fluid_um=float(np.median(d[retina_fl])) if retina_fl.any() else math.nan,
                               spread_fluid_um=float(np.median(s_run[retina_fl])) if retina_fl.any() else math.nan)
                if g in annotated_by[ds]:
                    m = lab_ok[b, k] & ~fl
                    e = (gt[b, k] - P["pos"][b, k]) * um                         # label - pred, bias sign
                    ei = e - beta[vol]                     # injected labels lie beta higher (smaller row)
                    row.update(n_lab=int(m.sum()),
                               bias_native_um=float(e[m].mean()) if m.any() else math.nan,
                               mad_native_um=float(np.abs(e[m]).mean()) if m.any() else math.nan,
                               bias_inj_um=float(ei[m].mean()) if m.any() else math.nan,
                               mad_inj_um=float(np.abs(ei[m]).mean()) if m.any() else math.nan)
                out[(ds, vol, g)] = row
    return out


def fluid_of(P):
    """(N, W) fluid-column flags; zeros for caches without fluid information."""
    return P["fluid"].astype(bool) if "fluid" in P else np.zeros(P["pos"].shape[::2], dtype=bool)


def topology(P, slots):
    """Per dataset and slot pair: share of A-scans whose raw positions cross, over A-scans with the
    retina present. Pairs: neighbours in the frame (also the mean crossing probability pcross) and
    consecutive lines of the dataset's own annotation (`own_consecutive`; pcross only if they are
    frame neighbours)."""
    H = int(P["H"])
    gt = P["gt"]
    lab_ok = (gt > 0) & (gt < H)
    rows = []
    for ds in np.unique(P["dataset"]):
        own = [g for g in frame.FRAMES[FRAME]["lines"][ds] if g is not None]
        b = P["dataset"] == ds
        retina = lab_ok[b, slots.index(own[0])] & lab_ok[b, slots.index(own[-1])] & ~fluid_of(P)[b]
        own_pairs = {(slots.index(u), slots.index(v)) for u, v in zip(own[:-1], own[1:])}
        for k, l in sorted({(k, k + 1) for k in range(len(slots) - 1)} | own_pairs):
            cross = P["pos"][b, l] < P["pos"][b, k]
            pc = P["pcross"][b, k].astype(np.float32) if l == k + 1 else None
            rows.append(dict(dataset=ds, upper=slots[k], lower=slots[l],
                             both_annotated=slots[k] in own and slots[l] in own, own_consecutive=(k, l) in own_pairs,
                             cross_share=float(cross[retina].mean()) if retina.any() else math.nan,
                             pcross_mean=float(pc[retina].mean()) if pc is not None and retina.any() else math.nan))
    return rows


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0:
        return dict(n=int(len(x)), slope=math.nan, intercept=math.nan, r2=math.nan)
    A = np.stack([x, np.ones_like(x)], 1)
    (s, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ((y - A @ [s, c]) ** 2).sum() / ss if ss > 0 else math.nan
    return dict(n=int(len(x)), slope=float(s), intercept=float(c), r2=float(r2))


def fmt(x, nd=1, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def analyse(ref_run, runs, args):
    rng = np.random.default_rng(0)
    tag = ckpt_tag(args.ckpt, args.limit)
    slots = frame.slots(FRAME)
    F = frame.FRAMES[FRAME]
    main, secondary, no_cross = frame.IOWA_MAIN, F["secondary"], F["no_cross_eval"]
    ref_info = run_info(ref_run)
    infos = [run_info(r) for r in runs]
    train_ds = list(ref_info["cfg"]["train_datasets"])
    for i in infos:
        assert list(i["cfg"]["train_datasets"]) == train_ds and i["cfg"]["splits_json"] == ref_info["cfg"]["splits_json"]
    annotated_by = {ds: [g for g in F["lines"][ds] if g is not None] for ds in F["lines"]}
    seed_runs = [i for i in infos if i["scenario"] == "S0"]
    os.makedirs(args.out, exist_ok=True)
    vol_rows, sum_rows, rec_rows, topo_rows = [], [], [], []
    for which in args.sets:
        ref = load_pred(ref_run, which, tag)
        check_same_images(ref, which)
        subj = {v: subject_of_volume(d, v) for d, v in zip(ref["dataset"], ref["volume"])}
        ds_of = dict(zip(ref["volume"], ref["dataset"]))
        topo_rows += [dict(run=ref_info["name"], set=which, **r) for r in topology(ref, slots)]
        noise = {}
        ordered = sorted(infos, key=lambda i: i["scenario"] != "S0")              # S0 seed pair first
        for info in ordered:
            P = load_pred(info["run"], which, tag)
            assert np.array_equal(P["volume"], ref["volume"]) and np.array_equal(P["slice_index"], ref["slice_index"])
            assert np.allclose(P["checksum"], ref["checksum"], rtol=1e-9), f"{info['name']} {which}: inputs differ"
            topo_rows += [dict(run=info["name"], set=which, **r) for r in topology(P, slots)]
            beta = {v: beta_of(info, ds_of[v], v) for v in ds_of}
            st = per_volume_stats(ref, P, slots, annotated_by, beta)
            if info["scenario"] in ("S2", "S2b"):          # mixture expectation per volume
                D = float(info["D_um"])
                for row in st.values():
                    sr = row["spread_ref_um"]
                    row["spread_expected_um"] = (expected_spread_mixture([-D, 0, D], [1, 1, 1], sr * math.sqrt(math.pi))
                                                 if np.isfinite(sr) else math.nan)
            for (ds, vol, g), row in st.items():
                vol_rows.append(dict(run=info["name"], scenario=info["scenario"], set=which, dataset=ds, volume=vol,
                                     subject=subj[vol], slot=g, annotated=g in annotated_by[ds], beta_um=beta[vol], **row))
            # dataset summaries
            for ds in np.unique(ref["dataset"]):
                vols = sorted(set(ref["volume"][ref["dataset"] == ds]))
                for g in slots:
                    if g in no_cross and g not in annotated_by[ds]:
                        continue
                    R = [st[(ds, v, g)] for v in vols]
                    betas = np.array([beta[v] for v in vols])
                    dv = {v: r["delta_um"] for v, r in zip(vols, R)}
                    est, lo, hi, n_s = cluster_mean(dv, subj, rng)
                    sp = cluster_mean({v: r["spread_um"] for v, r in zip(vols, R)}, subj, rng)
                    sref = cluster_mean({v: r["spread_ref_um"] for v, r in zip(vols, R)}, subj, rng)
                    dsp = cluster_mean({v: r["spread_um"] - r["spread_ref_um"] for v, r in zip(vols, R)}, subj, rng)
                    beta_ds = float(betas[0]) if np.ptp(betas) == 0 else math.nan       # nan: varies per volume (S2)
                    if any("delta_fluid_um" in r for r in R):
                        fl = cluster_mean({v: r.get("delta_fluid_um", math.nan) for v, r in zip(vols, R)}, subj, rng)
                        fluid_extra = dict(delta_fluid_um=fl[0], delta_fluid_lo=fl[1], delta_fluid_hi=fl[2],
                                           n_cols_fluid=int(sum(r.get("n_cols_fluid", 0) for r in R)))
                    else:
                        fluid_extra = {}
                    row = dict(run=info["name"], scenario=info["scenario"], set=which, dataset=ds, slot=g,
                               group=("main" if g in main else "secondary" if g in secondary else "training_only"),
                               annotated=g in annotated_by[ds], n_subjects=n_s, n_volumes=len(vols),
                               beta_um=beta_ds, delta_um=est, delta_lo=lo, delta_hi=hi,
                               r=est / beta_ds if np.isfinite(beta_ds) and beta_ds != 0 else math.nan,
                               sd_vol_delta_um=float(np.nanstd(list(dv.values()))),
                               spread_um=sp[0], spread_ref_um=sref[0], dspread_um=dsp[0], dspread_lo=dsp[1], dspread_hi=dsp[2],
                               n_cols=int(sum(r["n_cols"] for r in R)), **fluid_extra)
                    if info["scenario"] in ("S2", "S2b"):
                        # own generator: only the point estimate is used, and the shared rng (bootstrap CIs of
                        # every later row) must stay as before
                        row["spread_expected_S2_um"] = cluster_mean(
                            {v: r["spread_expected_um"] for v, r in zip(vols, R)}, subj, np.random.default_rng(0), n_boot=1)[0]
                    if g in annotated_by[ds]:
                        for key in ("bias_native_um", "mad_native_um", "bias_inj_um", "mad_inj_um"):
                            row[key] = cluster_mean({v: r.get(key, math.nan) for v, r in zip(vols, R)}, subj, rng)[0]
                    if info["scenario"] == "S0":
                        noise[(ds, g)] = abs(est)
                    nf = noise.get((ds, g), math.nan)
                    row["noise_floor_um"] = nf
                    row["above_noise"] = (bool(lo > nf or hi < -nf) if info["scenario"] != "S0" and np.isfinite(nf)
                                          and np.isfinite(lo) else None)
                    sum_rows.append(row)
            # recovery: per-volume delta (mean over the dataset's annotated main slots) on beta
            xs, ys, per_ds = [], [], {}
            for ds in train_ds:
                if ds not in set(ref["dataset"]):
                    continue
                gs = [g for g in annotated_by[ds] if g in main]
                for v in sorted(set(ref["volume"][ref["dataset"] == ds])):
                    y = np.nanmean([st[(ds, v, g)]["delta_um"] for g in gs])
                    x = beta[v]
                    xs.append(x); ys.append(y)
                    per_ds.setdefault(ds, ([], []))[0].append(x)
                    per_ds[ds][1].append(y)
            rec_rows.append(dict(run=info["name"], scenario=info["scenario"], set=which, dataset="pooled", **ols(xs, ys),
                                 sd_vol_delta_um=float(np.nanstd(ys)) if ys else math.nan))
            for ds, (x, y) in per_ds.items():
                rec_rows.append(dict(run=info["name"], scenario=info["scenario"], set=which, dataset=ds, **ols(x, y),
                                     sd_vol_delta_um=float(np.nanstd(y))))
            print(f"[analyse] {which} {info['name']} done", flush=True)
    write_csv(os.path.join(args.out, "per_volume.csv"), vol_rows)
    write_csv(os.path.join(args.out, "summary.csv"), sum_rows)
    write_csv(os.path.join(args.out, "recovery.csv"), rec_rows)
    write_csv(os.path.join(args.out, "topology.csv"), topo_rows)
    report(args, ref_info, infos, sum_rows, rec_rows, topo_rows, train_ds)


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", path, len(rows), "rows")


def report(args, ref_info, infos, sum_rows, rec_rows, topo_rows, train_ds):
    L = [f"# Bias injection evaluation ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Reference: `{ref_info['run']}` ({ref_info['name']}); checkpoint `{args.ckpt}`"
         + (f"; **smoke test, {args.limit} B-scans per dataset and set**" if args.limit else ""), "",
         "Audit sign: delta = reference - run in um (+ = the run's line lies higher). Dataset values are the mean",
         "over subjects of per-volume medians, [95% cluster bootstrap over subjects]. Main slots only in the",
         "tables below (secondary slots IB_OPR, OB_OPR_IB_RPE and all details: summary.csv).", ""]
    idx = {}
    for r in sum_rows:
        idx[(r["run"], r["set"], r["dataset"], r["slot"])] = r
    names = [i["name"] for i in infos]
    for which in args.sets:
        dss = sorted({r["dataset"] for r in sum_rows if r["set"] == which},
                     key=lambda d: (d not in train_ds, train_ds.index(d) if d in train_ds else 0, d))
        L += [f"## Set `{which}`", "", "### Delta per dataset (mean over the dataset's annotated main slots; beta = training shift)", ""]
        L += ["| run | " + " | ".join(dss) + " |", "|---|" + "---|" * len(dss)]
        for n in names:
            cells = []
            for ds in dss:
                rs = [idx[(n, which, ds, g)] for g in frame.IOWA_MAIN if (n, which, ds, g) in idx and idx[(n, which, ds, g)]["annotated"]]
                if not rs:
                    cells.append("–")
                    continue
                d = np.nanmean([r["delta_um"] for r in rs])
                b = rs[0]["beta_um"]
                above = sum(bool(r.get("above_noise")) for r in rs)
                cells.append(f"{fmt(d)} (β {fmt(b, 1) if np.isfinite(b) else 'vol'}; {above}/{len(rs)} > noise)")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L += ["", "### Recovery: per-volume delta on per-volume beta (pooled training datasets)", "",
              "| run | n | slope | intercept (um) | R² | SD of per-volume delta (um) |", "|---|---|---|---|---|---|"]
        for r in rec_rows:
            if r["set"] == which and r["dataset"] == "pooled" and r["n"] > 0:
                L.append(f"| {r['run']} | {r['n']} | {fmt(r['slope'], 2, False)} | {fmt(r['intercept'])} | "
                         f"{fmt(r['r2'], 2, False)} | {fmt(r['sd_vol_delta_um'], 1, False)} |")
        L += ["", "### Spread S (um, median over A-scans; mean over the dataset's annotated main slots)", "",
              "| run | " + " | ".join(dss) + " |", "|---|" + "---|" * len(dss)]
        ref_cells = []
        for ds in dss:
            rs = [idx[(names[0], which, ds, g)] for g in frame.IOWA_MAIN if (names[0], which, ds, g) in idx and idx[(names[0], which, ds, g)]["annotated"]]
            ref_cells.append(fmt(np.nanmean([r["spread_ref_um"] for r in rs]), 2, False) if rs else "–")
        L.append(f"| {ref_info['name']} (ref) | " + " | ".join(ref_cells) + " |")
        for n in names:
            cells = []
            for ds in dss:
                rs = [idx[(n, which, ds, g)] for g in frame.IOWA_MAIN if (n, which, ds, g) in idx and idx[(n, which, ds, g)]["annotated"]]
                if not rs:
                    cells.append("–")
                    continue
                c = fmt(np.nanmean([r["spread_um"] for r in rs]), 2, False)
                if "spread_expected_S2_um" in rs[0]:
                    c += f" (exp. {fmt(np.nanmean([r['spread_expected_S2_um'] for r in rs]), 2, False)})"
                cells.append(c)
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L += ["", "### Error against the native labels: bias (label - pred) / MAD, um (annotated main slots)", "",
              "| run | " + " | ".join(dss) + " |", "|---|" + "---|" * len(dss)]
        for n in names:
            cells = []
            for ds in dss:
                rs = [idx[(n, which, ds, g)] for g in frame.IOWA_MAIN if (n, which, ds, g) in idx and idx[(n, which, ds, g)]["annotated"]]
                cells.append(f"{fmt(np.nanmean([r['bias_native_um'] for r in rs]))} / "
                             f"{fmt(np.nanmean([r['mad_native_um'] for r in rs]), 1, False)}" if rs else "–")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        fl_ds = [ds for ds in dss if any("delta_fluid_um" in r for r in sum_rows if r["set"] == which and r["dataset"] == ds)]
        if fl_ds:
            L += ["", "### Delta in FLUID columns (excluded above), mean over the annotated main slots", "",
                  "| run | " + " | ".join(fl_ds) + " |", "|---|" + "---|" * len(fl_ds)]
            for n in names:
                cells = []
                for ds in fl_ds:
                    rs = [idx[(n, which, ds, g)] for g in frame.IOWA_MAIN if (n, which, ds, g) in idx and idx[(n, which, ds, g)]["annotated"]]
                    cells.append(fmt(np.nanmean([r.get("delta_fluid_um", math.nan) for r in rs])) +
                                 f" ({sum(r.get('n_cols_fluid', 0) for r in rs) // max(len(rs), 1)} A-scans)" if rs else "–")
                L.append(f"| {n} | " + " | ".join(cells) + " |")
        L += ["", "### Topology: share of A-scans with crossing raw positions (max over the dataset's consecutive annotated lines)", "",
              "| run | " + " | ".join(dss) + " |", "|---|" + "---|" * len(dss)]
        for n in [ref_info["name"]] + names:
            cells = []
            for ds in dss:
                v = [t["cross_share"] for t in topo_rows if t["run"] == n and t["set"] == which and t["dataset"] == ds
                     and t["own_consecutive"]]
                cells.append(f"{100 * np.nanmax(v):.2f}%" if v else "–")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append("")
    path = os.path.join(args.out, "report.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="reference run (S0 seed 0)")
    ap.add_argument("--runs", nargs="+", required=True, help="runs to compare (include the S0 seed-1 run: noise floor)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"],
                    help="last (default) = best.ckpt in these runs: pytorch-lightning 2.6.5 rewrites last.ckpt only when a new "
                         "best val_mad_um is saved (see train.py), so both are model selection on "
                         "validation MAD against each run's own (injected) labels")
    ap.add_argument("--data_root", default=None, help="default: the reference run's data_root, for every run")
    ap.add_argument("--n_per_volume", type=int, default=0,
                    help="B-scans per volume in the train / valid sets; 0 = all")
    ap.add_argument("--ood_splits", default=OOD_SPLITS, help="split file of the labelled OOD sets (set 'ood')")
    ap.add_argument("--ood2_splits", default=OOD2_SPLITS, help="split file of the bias-free evaluation sets (set 'ood2')")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: at most this many B-scans per dataset and set")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--skip_predict", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="recompute cached predictions")
    args = ap.parse_args()
    args.runs = [r for r in args.runs if os.path.normpath(r) != os.path.normpath(args.ref)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.skip_predict:
        run_predictions([args.ref] + args.runs, args, device)
    analyse(args.ref, args.runs, args)


if __name__ == "__main__":
    main()
