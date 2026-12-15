"""Evaluation of a style-prompt experiment that is NOT part of the paper.

It stays in this repository because evaluate_s3b_s1v2.py (dataset ID as input) uses its data helpers: FRAME,
MAIN_IDX, records, loader and retina_mask. SP / SP-0 below are style-prompt runs (configs not included).

Two stages; predictions are cached per run (<run>/eval_sp/pred_<set>_<ckpt>.npz), so the analysis can
be rerun on a CPU node.

1. predict (GPU). Every run sees identical inputs: native labels, the deterministic validation crop,
   the same records and seed (checksums compared). The evaluation crop never moves with a style. The
   labels under any style are derived analytically from the native labels on the common grid (below),
   because the retina-aware crop can move with the labels (check_style_pipeline.py). Sets:
     valid  valid split of the 6 training datasets, --n_per_volume evenly spaced B-scans per volume;
     test   test split of the training datasets + HEG + AROI lines (test-only sets of the split file),
            --n_per_volume per volume as well.
     ood    DukeDME (both graders), ood2: OCTAVE, Isfahan manual / semi-automatic (held-out
            sets, T1 / T5 / lateral only, secondary). The fluid flag per column is cached.
   Prompts per run (raw soft-argmax positions of the 7 main slots, uint16 in 0.01 crop px):
     SP     zero; common c in {+-5, +-10, +-15} (T1) and {+-20, +-25} (T5); each slot alone +-5 um;
            lateral +-11 um; every anchor of data/style_anchors.json except the edge (T2b, T3, T4);
            `drawn` (valid only): a style drawn per B-scan with the run's sampler (seeded per record);
     SP-0   zero prompt (its only input);
     S3b    one-hot of every training dataset (id_<dataset>);
     S0     (seeds 0 and 1) unconditioned.
   Spread S = sum_z F(1 - F) of the column distribution is stored for SP zero / drawn, SP-0 and S0.
   OCT5k test B-scans also carry graders 2 and 3 (boundaries_r2 / _r3.npy, read through the same
   pipeline; a B-scan whose crop differs is left out of T4).

2. analyse (CPU). Units: um on the common grid (um_per_px of each B-scan), bias sign (+ = up).
   Per volume: median over the A-scans where the retina is present (the dataset's first and last native
   line annotated). Per dataset: mean over subjects, 95% cluster bootstrap over subjects (DOCTR: both
   eyes together). Main slots only. Pass criteria are judged on the (dataset, slot) pairs the dataset
   annotates (where a style is defined); unannotated pairs are reported.
     Labels of dataset j under style s (grid px, rows down):
       y_s(x) = native_j(x - (l_s - l_j) / 11) + (a_j[k] - a_s[k]) / um_per_px
     with a_j, l_j the anchor of j (its stored lines relative to the edge reference); s = a_j gives the
     native labels back.
   T1  dose-response (SP; valid, test): per (set, dataset, slot), OLS of the per-volume
       Delta = y(zero) - y(prompt) on the prompted offset over {zero, common +-5..15, slot alone +-5}:
       slope, R2, cluster-bootstrap CI of the slope. Crosstalk: slope of slot k on slot k' alone
       (x in {-5, 0, 5}), max |slope| over k' != k. PASS (training datasets): slope in [0.9, 1.1],
       R2 >= 0.95, crosstalk <= 0.1. Lateral: per B-scan and slot the shift dx aligning y(+11) with
       y(-11) on columns with |slope of y(zero)| >= 0.1 px/column (>= 20 columns), expected +2 columns =
       22 um; PASS within +-20%.
   T2a S3b (test): Delta_jk = y(id_j) - y(id_k) on images of j, regressed on a_k - a_j over the slots
       both annotate, pooled over j != k; bypass confirmed if slope < 0.25 and its 95% CI excludes 1.
   T2b SP (test): the same with the anchor prompts; PASS slope in [0.9, 1.1].
   T2c spread (valid): SP under the drawn prompt <= 1.5 x S0, per dataset (mean over annotated main
       slots). SP-0 is reported with the spread expected for the style mixture (sampler offsets around a
       Gaussian with S0's S, Monte Carlo).
   T2d error (valid): MAD of SP (drawn prompt) against the drawn-style labels <= 1.25 x S0's MAD against
       its native labels, per dataset. SP-0 is reported against the drawn-style labels.
   T3  round trip (test): SP with dataset j's anchor vs j's native labels, per (dataset, slot):
       |bias_SP - bias_S0| <= 1 um and MAD_SP <= 1.25 MAD_S0 (training datasets; HEG secondary).
       Noise floor: S0 seed 1 - seed 0 bias. Cross-dataset counterfactuals: descriptive figure only.
   T4  graders (OCT5k test, descriptive): SP with each grader's anchor vs that grader's labels, S0 vs
       each grader, and the graders against each other; bias and MAD per slot.
   T5  extrapolation (descriptive): Delta / c for c in {+-20, +-25} um.

Usage (from the repo root):
  python evaluate_style_prompt.py \\
      --sp outputs/sp/sp_style_seed0/<ts> --sp0 outputs/sp/sp_zero_seed0/<ts> --s3b outputs/inj/inj_S3b_seed0/<ts> \\
      --s0 outputs/inj/inj_S0_seed0/<ts> --s0b outputs/inj/inj_S0_seed1/<ts> --out outputs/sp_eval/v1
Analysis only (cached predictions): --skip_predict (CPU). Smoke test: --limit 16 --out <scratch>.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import evaluate  # noqa: E402  (load_model, find_ckpt)
import evaluate_injection as ei  # noqa: E402  (records, EvalDataset, cluster_mean, ols, write_csv; numpy alias)
from simple_sdnet import data, frame, style  # noqa: E402

FRAME = "iowa"
SLOTS = frame.slots(FRAME)
MAIN = list(style.MAIN_SLOTS)
MAIN_IDX = [SLOTS.index(s) for s in MAIN]
SETS = ("valid", "test")
HELD_OUT_SETS = ("ood", "ood2")  # DukeDME (ood); OCTAVE, Isfahan (ood2); T1/T5 only
OOD2_KEEP = ("octave", "isfahan_manual", "isfahan_semiauto")   # ood2 without DOCTR SELFF-OCT (out of the paper) and
                                                               # the HEG / OCT5k label sets of test images
COMMON_T1 = (-15, -10, -5, 5, 10, 15)
COMMON_T5 = (-25, -20, 20, 25)
SINGLE = 5.0
LATERAL = 11.0
LAT_UM_PER_COL = 11.0            # common grid
QUANT = 100.0                    # stored positions: uint16 of crop px x 100
N_BOOT = 1000
SPREAD_PROMPTS = {"sp": ("zero", "drawn"), "sp0": ("zero",), "s0": ("none",), "s0b": ("none",)}


# ---------------------------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------------------------
def style_of(axial, lateral=0.0):
    return dict(axial_um=np.asarray(axial, np.float32), lateral_um=float(lateral), anchor="")


def sp_prompts(anchors, which):
    """{name: style} of the SP run (drawn styles are per record, added separately)."""
    P = {"zero": style.zero_style()}
    for c in COMMON_T1 + COMMON_T5:
        P[f"c{c:+d}"] = style_of([c] * len(MAIN))
    for k, s in enumerate(MAIN):
        for sgn in (-1, 1):
            a = np.zeros(len(MAIN), np.float32)
            a[k] = sgn * SINGLE
            P[f"slot_{s}_{sgn * SINGLE:+.0f}"] = style_of(a)
    P[f"lat{LATERAL:+.0f}"] = style_of(np.zeros(len(MAIN)), LATERAL)
    P[f"lat{-LATERAL:+.0f}"] = style_of(np.zeros(len(MAIN)), -LATERAL)
    for n, a in anchors["styles"].items():
        if n != "edge":
            P[f"anchor_{n}"] = style_of([a["axial_um"][s] for s in MAIN], a["lateral_um"])
    return P


def drawn_styles(cfg, n, seed=0):
    """(n, 7) axial and (n,) lateral um: one style per record, the run's sampler, rng seeded per record."""
    s = cfg["style"]
    anchors = style.load_anchors(s["anchors"]) if s.get("anchors") and float(s.get("p_anchor", 0)) > 0 else None
    smp = style.StyleSampler(s["common_um"], s["slot_um"], s["lateral_um"], s.get("p_anchor", 0.0), anchors)
    ax, lat = np.zeros((n, len(MAIN)), np.float32), np.zeros(n, np.float32)
    for i in range(n):
        st = smp(random.Random(1_000_003 * (seed + 1) + i))
        ax[i], lat[i] = st["axial_um"], st["lateral_um"]
    return ax, lat


# ---------------------------------------------------------------------------------------------
# stage 1: predictions
# ---------------------------------------------------------------------------------------------
def records(cfg, which, data_root, n_per_volume, limit):
    spec = json.load(open(os.path.join(REPO, cfg["splits_json"])))
    recs, _ = ei.set_records(cfg, spec, which, data_root, n_per_volume, 0)
    if which == "ood2":
        recs = [r for r in recs if r["dataset"] in OOD2_KEEP]
    recs = ei.per_volume_subsample(recs, n_per_volume)
    if limit:
        by = {}
        for r in recs:
            by.setdefault(r["dataset"], []).append(r)
        recs = [r for d in by for r in data.subsample_evenly(by[d], limit)]
    return recs


def retina_mask(gt, datasets, H):
    """(N, W): the dataset's first and last native line annotated (crop px > 0 and < H); gt in frame slots."""
    out = np.zeros((gt.shape[0], gt.shape[-1]), bool)
    for ds in np.unique(datasets):
        own = [g for g in frame.FRAMES[FRAME]["lines"][ds] if g is not None]
        b = datasets == ds
        f, l = gt[b, SLOTS.index(own[0])], gt[b, SLOTS.index(own[-1])]
        out[b] = (f > 0) & (f < H) & (l > 0) & (l < H)
    return out


def loader(recs, cfg, batch_size, num_workers):
    size = (cfg["image_height"], cfg["image_width"])
    pipe = data.build_pipeline(False, data.load_label_ops("native"), size, target_spacing_um=cfg.get("target_spacing_um"),
                               frame_name=FRAME, eval_crop="image")           # image-placed crop
    return DataLoader(ei.EvalDataset(recs, pipe, seed=0, eval_seed="bscan"), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers)


@torch.no_grad()
def predict_run(kind, model, cfg, recs, prompts, drawn, args, device):
    """prompts {name: (cond_dim,) vector or None}; drawn (N, cond_dim) per-record vectors or None."""
    H = cfg["image_height"]
    names = list(prompts) + (["drawn"] if drawn is not None else [])
    pos = {n: [] for n in names}
    spr = {n: [] for n in SPREAD_PROMPTS.get(kind, ()) if n in names}
    common = {k: [] for k in ("gt", "um_per_px", "checksum", "fluid")}
    ds_all = np.array([r["dataset"] for r in recs])
    fig_idx = {int(np.nonzero(ds_all == d)[0][(ds_all == d).sum() // 2]) for d in np.unique(ds_all)}   # figure B-scans
    fig_img = {}
    i0 = 0
    for b in loader(recs, cfg, args.batch_size, args.num_workers):
        img = b["img"].to(device)
        B = img.shape[0]
        for j in range(B):
            if i0 + j in fig_idx:
                fig_img[i0 + j] = b["img"][j, 0].numpy().astype(np.float16)
        common["gt"].append(b["gt_surface"].numpy())
        common["um_per_px"].append((b["axial_um"] / b["scale_h"]).numpy())
        common["checksum"].append(img.double().flatten(1).sum(1).cpu().numpy())
        common["fluid"].append(b["fluid"].numpy().astype(bool))
        assert not b["flipped"].any()
        for n in names:
            v = drawn[i0:i0 + B] if n == "drawn" else prompts[n]
            cond = None
            if v is not None:
                arr = v if n == "drawn" else np.broadcast_to(v, (B, len(v)))
                cond = torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32, device=device)
            o = model(img, cond)
            p = o["raw_positions"][:, MAIN_IDX].float().clamp(0, H - 1)
            pos[n].append((p * QUANT).round().to(torch.int32).cpu().numpy().astype(np.uint16))
            if n in spr:
                q = o["bnd_probs"][:, MAIN_IDX].float()
                F = q.cumsum(2).clamp(0, 1)
                spr[n].append((F * (1 - F)).sum(2).cpu().numpy().astype(np.float16))
        i0 += B
    out = {f"pos__{n}": np.concatenate(v) for n, v in pos.items()}
    out.update({f"spread__{n}": np.concatenate(v) for n, v in spr.items()})
    gt = np.concatenate(common["gt"])                       # (N, G, W) frame slots
    ds = np.array([r["dataset"] for r in recs])
    out.update(fig_index=np.array(sorted(fig_img)), fig_img=np.stack([fig_img[i] for i in sorted(fig_img)]))
    out.update(gt=gt[:, MAIN_IDX].astype(np.float32), retina=retina_mask(gt, ds, H),
               um_per_px=np.concatenate(common["um_per_px"]).astype(np.float32),
               checksum=np.concatenate(common["checksum"]), fluid=np.concatenate(common["fluid"]), dataset=ds,
               volume=np.array([r["volume"] for r in recs]), slice_index=np.array([r["slice_index"] for r in recs]),
               H=np.int64(H), prompts=np.array(names))
    return out


@torch.no_grad()
def grader_labels(cfg, recs, checksum, args):
    """OCT5k graders 2 and 3 on the same crops: (N, 7, W) each, NaN outside OCT5k or where the crop differs."""
    out = {}
    W = cfg["image_width"]
    idx = [i for i, r in enumerate(recs) if r["dataset"] == "oct5k"]
    for g in ("r2", "r3"):
        lab = np.full((len(recs), len(MAIN), W), np.nan, np.float32)
        recs2 = [dict(r) for r in recs]                 # same list and indices: the crop is seeded per index
        for i in idx:
            recs2[i]["gt_surface"] = os.path.join(os.path.dirname(recs[i]["gt_surface"]), f"boundaries_{g}.npy")
            assert os.path.exists(recs2[i]["gt_surface"]), recs2[i]["gt_surface"]
        dl = loader(recs2, cfg, args.batch_size, args.num_workers)
        dl = DataLoader(torch.utils.data.Subset(dl.dataset, idx), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
        k = 0
        for b in dl:
            cs = b["img"].double().flatten(1).sum(1).numpy()
            for j in range(len(cs)):
                i = idx[k]
                if np.isclose(cs[j], checksum[i], rtol=1e-9):
                    lab[i] = b["gt_surface"][j, MAIN_IDX].numpy()
                k += 1
        out[f"gt_{g}"] = lab
        print(f"[predict] OCT5k grader {g}: {int(np.isfinite(lab[idx, 0, 0]).sum())}/{len(idx)} B-scans with the same crop",
              flush=True)
    return out


def cache_path(run, which, tag):
    return os.path.join(run, "eval_sp", f"pred_{which}_{tag}.npz")


def run_predictions(runs, args, device):
    from omegaconf import OmegaConf
    sp_cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(runs["sp"], "config_resolved.yaml")), resolve=True)
    root = args.data_root or OmegaConf.load(os.path.join(runs["s0"], "config_resolved.yaml"))["data_root"]
    anchors = json.load(open(os.path.join(runs["sp"], "style_anchors.json")))
    tag = ei.ckpt_tag(args.ckpt, args.limit)
    for kind, run in runs.items():
        todo = [s for s in args.sets if args.overwrite or not os.path.exists(cache_path(run, s, tag))]
        if not todo:
            print(f"[predict] {kind} {run}: cached", flush=True)
            continue
        model, cfg = evaluate.load_model(run, evaluate.find_ckpt(run, args.ckpt), device)
        assert cfg.get("frame") == FRAME
        for which in todo:
            t0 = time.time()
            recs = records(cfg, which, root, args.n_per_volume, args.limit)
            drawn = None
            if kind == "sp":
                P = {n: style.prompt_vector(s) for n, s in sp_prompts(anchors, which).items()}
                if which == "valid":
                    ax, lat = drawn_styles(sp_cfg, len(recs))
                    drawn = np.stack([style.prompt_vector(style_of(a, l)) for a, l in zip(ax, lat)])
                    extra = dict(drawn_axial_um=ax, drawn_lateral_um=lat)
            elif kind == "sp0":
                P = {"zero": np.zeros(style.PROMPT_DIM, np.float32)}
            elif kind == "s3b":
                tds = list(cfg["train_datasets"])
                P = {f"id_{d}": np.eye(len(tds), dtype=np.float32)[tds.index(d)] for d in tds}
            else:
                P = {"none": None}
            res = predict_run(kind, model, cfg, recs, P, drawn, args, device)
            if drawn is not None:
                res.update(extra)
            if kind == "s0" and which == "test":
                res.update(grader_labels(cfg, recs, res["checksum"], args))
            res["ckpt"] = np.array(args.ckpt)
            path = cache_path(run, which, tag)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **res)
            os.replace(tmp, path)
            print(f"[predict] {kind} {which}: {len(recs)} B-scans x {len(res['prompts'])} prompts, "
                  f"{time.time() - t0:.0f} s -> {path}", flush=True)
        del model
        if device != "cpu":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------
# stage 2: analysis helpers
# ---------------------------------------------------------------------------------------------
def load(run, which, tag):
    z = np.load(cache_path(run, which, tag), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in list(d):
        if k.startswith("pos__"):
            d[k] = d[k].astype(np.float32) / QUANT
    return d


def gt_ok(gt, H):
    return np.isfinite(gt) & (gt > 0) & (gt < H)


def annotated(ds):
    return [s for s in MAIN if s in frame.FRAMES[FRAME]["lines"][ds]]


def subj_key(ds, vol):
    return f"{ds}:{ei.subject_of_volume(ds, vol)}"


def vol_median(val, mask, P, b):
    """{volume: median of val over mask} over the records b of one dataset."""
    out = {}
    for v in np.unique(P["volume"][b]):
        bb = b[P["volume"][b] == v]
        m = mask[bb]
        out[v] = float(np.median(val[bb][m])) if m.any() else math.nan
    return out


def vol_mean(val, mask, P, b):
    out = {}
    for v in np.unique(P["volume"][b]):
        bb = b[P["volume"][b] == v]
        m = mask[bb]
        out[v] = float(np.mean(val[bb][m])) if m.any() else math.nan
    return out


def cmean(vals, P, rng):
    subj = {v: subj_key(d, v) for d, v in zip(P["dataset"], P["volume"])}
    return ei.cluster_mean(vals, subj, rng, N_BOOT)


def boot_slope(points, rng, n_boot=N_BOOT):
    """points: list of (subject, x, y). OLS slope with a cluster bootstrap CI over subjects."""
    if not points:
        return dict(n=0, slope=math.nan, intercept=math.nan, r2=math.nan, slope_lo=math.nan, slope_hi=math.nan)
    s = np.array([p[0] for p in points])
    x = np.array([p[1] for p in points], float)
    y = np.array([p[2] for p in points], float)
    fit = ei.ols(x, y)
    us = np.unique(s)
    groups = [np.nonzero(s == u)[0] for u in us]
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(us), len(us))])
        bs.append(ei.ols(x[idx], y[idx])["slope"])
    bs = np.array(bs, float)
    fit.update(slope_lo=float(np.nanpercentile(bs, 2.5)), slope_hi=float(np.nanpercentile(bs, 97.5)), n_subjects=len(us))
    return fit


def style_labels(gt_native, ds, ax_um, lat_um, anchors, um_per_px):
    """Labels (N, 7, W) of dataset ds under the styles (N, 7) axial / (N,) lateral um (see module doc)."""
    a = anchors["styles"][ds]
    aj = np.array([a["axial_um"][s] for s in MAIN], np.float32)
    out = np.full_like(gt_native, np.nan)
    for i in range(gt_native.shape[0]):
        dx = (float(lat_um[i]) - float(a["lateral_um"])) / LAT_UM_PER_COL
        for k in range(len(MAIN)):
            line = np.where(np.isfinite(gt_native[i, k]) & (gt_native[i, k] > 0), gt_native[i, k], data.MISSING)
            sh = data.shift_x(line.astype(np.float32), dx)
            out[i, k] = np.where(sh > 0, sh + (aj[k] - ax_um[i, k]) / um_per_px[i], np.nan)
    return out


def best_lateral_shift(y_plus, y_minus, y_zero, retina, grid=np.arange(-4, 4.001, 0.05), min_cols=20):
    """Per row: the shift s (columns) minimising mean |y_minus(x - s) - y_plus(x)| over sloped columns."""
    N, K, W = y_plus.shape
    slope = np.zeros_like(y_zero)
    slope[..., 1:-1] = np.abs(y_zero[..., 2:] - y_zero[..., :-2]) / 2
    use = (slope >= 0.1) & retina[:, None, :]
    use[..., :2] = use[..., -2:] = False
    best, err_best = np.full((N, K), np.nan), np.full((N, K), np.inf)
    x = np.arange(W)
    for s in grid:
        src = x - s
        i0 = np.floor(src).astype(int)
        f = src - i0
        ok = (i0 >= 0) & (i0 + 1 < W)
        i0c, i1c = np.clip(i0, 0, W - 1), np.clip(i0 + 1, 0, W - 1)
        interp = (1 - f) * y_minus[..., i0c] + f * y_minus[..., i1c]
        m = use & ok
        n = m.sum(-1)
        e = np.where(n >= min_cols, (np.abs(interp - y_plus) * m).sum(-1) / np.maximum(n, 1), np.inf)
        better = e < err_best
        best[better], err_best[better] = s, e[better]
    best[~np.isfinite(err_best)] = np.nan
    return best


def expected_mixture_spread(cfg, s0_spread_um, slot_k, n=4000, seed=0):
    """0.5 E|X - X'| with X = style offset of slot k (the run's sampler) + N(0, sigma^2), sigma = S0 * sqrt(pi)."""
    ax, _ = drawn_styles(cfg, n, seed=99)
    rng = np.random.default_rng(seed)
    sigma = s0_spread_um * math.sqrt(math.pi)
    X = ax[:, slot_k] + rng.normal(0, sigma, n)
    Y = ax[rng.permutation(n), slot_k] + rng.normal(0, sigma, n)
    return float(0.5 * np.mean(np.abs(X - Y)))


# ---------------------------------------------------------------------------------------------
# stage 2: the tests
# ---------------------------------------------------------------------------------------------
def t1(SP, which, rng, train_ds):
    rows, xrows = [], []
    z = SP["pos__zero"]
    um = SP["um_per_px"][:, None]
    for ds in np.unique(SP["dataset"]):
        b = np.nonzero(SP["dataset"] == ds)[0]
        ann = annotated(ds)
        deltas = {}
        for n in SP["prompts"]:
            if n.startswith("c") or n.startswith("slot_") or n == "zero":
                deltas[n] = {k: vol_median((z[:, k] - SP[f"pos__{n}"][:, k]) * um, SP["retina"], SP, b)
                             for k in range(len(MAIN))}
        for k, s in enumerate(MAIN):
            pts, ext = [], {}
            for n, d in deltas.items():
                if n == "zero":
                    x = 0.0
                elif n.startswith("c"):
                    c = float(n[1:])
                    if c in COMMON_T5:
                        ext[c] = cmean(d[k], SP, rng)[0]
                        continue
                    x = c
                elif n.startswith(f"slot_{s}_"):
                    x = float(n.rsplit("_", 1)[1])
                else:
                    continue
                pts += [(subj_key(ds, v), x, y) for v, y in d[k].items() if np.isfinite(y)]
            fit = boot_slope(pts, rng)
            # crosstalk: slot k's response to slot k' alone
            xt = {}
            for k2, s2 in enumerate(MAIN):
                if k2 == k:
                    continue
                p2 = [(subj_key(ds, v), 0.0, y) for v, y in deltas["zero"][k].items()]
                for sgn in (-SINGLE, SINGLE):
                    p2 += [(subj_key(ds, v), sgn, y) for v, y in deltas[f"slot_{s2}_{sgn:+.0f}"][k].items()]
                xt[s2] = ei.ols([p[1] for p in p2], [p[2] for p in p2])["slope"]
            ann_xt = [abs(v) for s2, v in xt.items() if s2 in ann and np.isfinite(v)]
            row = dict(test="T1", set=which, dataset=ds, slot=s, annotated=s in ann, training=ds in train_ds,
                       **fit, crosstalk_max=max(ann_xt) if ann_xt else math.nan,
                       crosstalk_max_all=max(abs(v) for v in xt.values()),
                       **{f"t5_ratio_c{c:+.0f}": (ext[c] / c if c in ext else math.nan) for c in COMMON_T5})
            row["pass"] = (bool(0.9 <= fit["slope"] <= 1.1 and fit["r2"] >= 0.95 and
                                (not np.isfinite(row["crosstalk_max"]) or row["crosstalk_max"] <= 0.1))
                           if row["annotated"] and np.isfinite(fit["slope"]) else None)
            rows.append(row)
        # lateral
        yp, ym = SP[f"pos__lat{LATERAL:+.0f}"], SP[f"pos__lat{-LATERAL:+.0f}"]
        s_best = best_lateral_shift(yp[b], ym[b], z[b], SP["retina"][b])
        ann_k = [MAIN.index(s) for s in ann]
        per_vol = {}
        for v in np.unique(SP["volume"][b]):
            m = SP["volume"][b] == v
            vals = s_best[m][:, ann_k].ravel()
            vals = vals[np.isfinite(vals)]
            per_vol[v] = float(np.median(vals)) * LAT_UM_PER_COL if len(vals) else math.nan
        est, lo, hi, n_s = cmean(per_vol, SP, rng)
        xrows.append(dict(test="T1_lateral", set=which, dataset=ds, training=ds in train_ds, dx_um=est, dx_lo=lo,
                          dx_hi=hi, expected_um=2 * LATERAL, n_subjects=n_s,
                          n_bscan_slots=int(np.isfinite(s_best[:, ann_k]).sum()),
                          **{f"dx_um_{MAIN[k]}": float(np.nanmedian(s_best[:, k])) * LAT_UM_PER_COL for k in ann_k},
                          **{"pass": bool(abs(est - 2 * LATERAL) <= 0.2 * 2 * LATERAL) if np.isfinite(est) else None}))
    return rows, xrows


def t2_pairs(P, prompt_of, anchors, train_ds, rng, test_name):
    """Delta_jk = y(prompt j) - y(prompt k) on images of j (bias sign) vs a_k - a_j, slots both annotate."""
    pts, per_j = [], {}
    um = P["um_per_px"][:, None]
    for j in train_ds:
        b = np.nonzero(P["dataset"] == j)[0]
        if not len(b):
            continue
        aj = anchors["styles"][j]["axial_um"]
        for k in train_ds:
            if k == j:
                continue
            ak = anchors["styles"][k]["axial_um"]
            for s in set(annotated(j)) & set(annotated(k)):
                ki = MAIN.index(s)
                d = vol_median((P[f"pos__{prompt_of(j)}"][:, ki] - P[f"pos__{prompt_of(k)}"][:, ki]) * um, P["retina"], P, b)
                p = [(subj_key(j, v), ak[s] - aj[s], y) for v, y in d.items() if np.isfinite(y)]
                pts += p
                per_j.setdefault(j, []).extend(p)
    rows = [dict(test=test_name, set="test", dataset="pooled", **boot_slope(pts, rng))]
    for j, p in per_j.items():
        rows.append(dict(test=test_name, set="test", dataset=j, **boot_slope(p, rng)))
    return rows


def error_rows(test, which, P, pred, labels, rng, label_name, train_ds, only=None):
    """Per (dataset, slot) annotated: bias (label - pred, bias sign) and MAD in um over label columns.
    pred, labels: (N, 7, W) aligned with P; only: restrict to these datasets."""
    rows = []
    um = P["um_per_px"][:, None]
    H = int(P["H"])
    for ds in np.unique(P["dataset"]):
        if only is not None and ds not in only:
            continue
        b = np.nonzero(P["dataset"] == ds)[0]
        for s in annotated(ds):
            k = MAIN.index(s)
            lab = labels[:, k]
            ok = gt_ok(lab, H) & P["retina"] & np.isfinite(pred[:, k])
            e = (lab - pred[:, k]) * um
            if not ok[b].any():
                continue
            bias = cmean(vol_mean(e, ok, P, b), P, rng)
            mad = cmean(vol_mean(np.abs(e), ok, P, b), P, rng)
            rows.append(dict(test=test, set=which, dataset=ds, slot=s, training=ds in train_ds, labels=label_name,
                             bias_um=bias[0], bias_lo=bias[1], bias_hi=bias[2], mad_um=mad[0], n_subjects=bias[3]))
    return rows


def spread_rows(test, which, P, key, rng, name):
    rows = []
    um = P["um_per_px"][:, None]
    for ds in np.unique(P["dataset"]):
        b = np.nonzero(P["dataset"] == ds)[0]
        for s in annotated(ds):
            k = MAIN.index(s)
            v = cmean(vol_median(P[key][:, k].astype(np.float32) * um, P["retina"], P, b), P, rng)
            rows.append(dict(test=test, set=which, dataset=ds, slot=s, run=name, spread_um=v[0], spread_lo=v[1],
                             spread_hi=v[2]))
    return rows


def mean_over_slots(rows, key, **match):
    v = [r[key] for r in rows if all(r.get(a) == b for a, b in match.items()) and np.isfinite(r.get(key, math.nan))]
    return float(np.mean(v)) if v else math.nan


def analyse(runs, args):
    from omegaconf import OmegaConf
    rng = np.random.default_rng(0)
    tag = ei.ckpt_tag(args.ckpt, args.limit)
    sp_cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(runs["sp"], "config_resolved.yaml")), resolve=True)
    anchors = json.load(open(os.path.join(runs["sp"], "style_anchors.json")))
    train_ds = list(sp_cfg["train_datasets"])
    os.makedirs(args.out, exist_ok=True)
    res = {k: [] for k in ("t1", "t1_lateral", "t2", "t2cd", "t3", "t4")}
    for which in args.sets:
        L = {k: load(r, which, tag) for k, r in runs.items()}
        for k, P in L.items():
            assert np.array_equal(P["volume"], L["s0"]["volume"]) and np.allclose(P["checksum"], L["s0"]["checksum"], rtol=1e-9), \
                f"{k} {which}: inputs differ from S0"
        SP, S0 = L["sp"], L["s0"]
        H = int(S0["H"])
        # T1 (+ T5 ratios)
        r1, rl = t1(SP, which, rng, train_ds)
        res["t1"] += r1
        res["t1_lateral"] += rl
        if which == "test":
            # T2a / T2b
            res["t2"] += t2_pairs(L["s3b"], lambda d: f"id_{d}", anchors, train_ds, rng, "T2a_S3b")
            res["t2"] += t2_pairs(SP, lambda d: f"anchor_{d}", anchors, train_ds, rng, "T2b_SP")
            # T3 round trip: SP with j's anchor and S0 against native labels; noise floor S0b
            for ds in np.unique(SP["dataset"]):
                if ds not in anchors["styles"]:            # AROI: no anchor
                    continue
                for name, pr in (("SP_anchor", SP[f"pos__anchor_{ds}"]), ("S0", S0["pos__none"]),
                                 ("S0_seed1", L["s0b"]["pos__none"]), ("SP_zero", SP["pos__zero"])):
                    res["t3"] += [dict(run=name, **r) for r in
                                  error_rows("T3", which, SP, pr, S0["gt"], rng, "native", train_ds, only=[ds])]
            # T4 graders (OCT5k), on the B-scans where graders 2 and 3 have the same crop
            if "gt_r2" in S0:
                labs = {"r1": S0["gt"], "r2": S0["gt_r2"], "r3": S0["gt_r3"]}
                common = np.isfinite(labs["r2"]) & np.isfinite(labs["r3"])
                labs = {g: np.where(common, l, np.nan) for g, l in labs.items()}
                for g, an in (("r1", "oct5k"), ("r2", "oct5k_r2"), ("r3", "oct5k_r3")):
                    res["t4"] += [dict(run=f"SP_anchor_{an}", **r) for r in
                                  error_rows("T4", which, SP, SP[f"pos__anchor_{an}"], labs[g], rng, g, train_ds, ["oct5k"])]
                    res["t4"] += [dict(run="S0", **r) for r in
                                  error_rows("T4", which, SP, S0["pos__none"], labs[g], rng, g, train_ds, ["oct5k"])]
                for g1, g2 in (("r1", "r2"), ("r1", "r3"), ("r2", "r3")):
                    res["t4"] += [dict(run=f"grader_{g2}", **r) for r in
                                  error_rows("T4", which, SP, labs[g2], labs[g1], rng, g1, train_ds, ["oct5k"])]
        if which == "valid":
            # T2c spread, T2d error against the drawn-style labels
            lab = np.full_like(SP["gt"], np.nan)
            for ds in np.unique(SP["dataset"]):
                b = SP["dataset"] == ds
                lab[b] = style_labels(SP["gt"][b], ds, SP["drawn_axial_um"][b], SP["drawn_lateral_um"][b], anchors,
                                      SP["um_per_px"][b])
            sp_rows = spread_rows("T2c", which, SP, "spread__drawn", rng, "SP_drawn")
            s0_rows = spread_rows("T2c", which, S0, "spread__none", rng, "S0")
            sp0_rows = spread_rows("T2c", which, L["sp0"], "spread__zero", rng, "SP0")
            for r in sp0_rows:
                s0v = [x["spread_um"] for x in s0_rows if x["dataset"] == r["dataset"] and x["slot"] == r["slot"]][0]
                r["spread_expected_um"] = expected_mixture_spread(sp_cfg, s0v, MAIN.index(r["slot"]))
            res["t2cd"] += sp_rows + s0_rows + sp0_rows
            res["t2cd"] += [dict(run="SP_drawn", **r) for r in error_rows("T2d", which, SP, SP["pos__drawn"], lab, rng,
                                                                           "drawn", train_ds)]
            res["t2cd"] += [dict(run="SP0", **r) for r in error_rows("T2d", which, SP, L["sp0"]["pos__zero"], lab, rng,
                                                                      "drawn", train_ds)]
            res["t2cd"] += [dict(run="S0", **r) for r in error_rows("T2d", which, SP, S0["pos__none"], S0["gt"], rng,
                                                                     "native", train_ds)]
        print(f"[analyse] {which} done", flush=True)
    for k, rows in res.items():
        if rows:
            ei.write_csv(os.path.join(args.out, f"{k}.csv"), rows)
    report(args, runs, res, train_ds)
    if "test" in args.sets:
        figure(runs, args, tag, anchors, train_ds)


# ---------------------------------------------------------------------------------------------
# report and figure
# ---------------------------------------------------------------------------------------------
def report(args, runs, res, train_ds):
    f = lambda x, nd=2: "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"   # noqa: E731
    pf = lambda p: "–" if p is None else ("PASS" if p else "FAIL")                    # noqa: E731
    L = [f"# Style-prompt evaluation ({time.strftime('%Y-%m-%d %H:%M')})", "",
         "Runs:", ""]
    L += [f"- {k}: `{v}`" for k, v in runs.items()]
    L += ["", f"Checkpoint `{args.ckpt}`; evaluation {ei.EVAL_VERSION} (image-placed crop); "
          + (f"{args.n_per_volume} B-scans per volume" if args.n_per_volume else "all B-scans of every set")
          + (f"; **smoke test, {args.limit} B-scans per dataset and set**" if args.limit else ""), ""]
    # T1
    for which in args.sets:
        rows = [r for r in res["t1"] if r["set"] == which]
        L += [f"## T1 dose-response, set `{which}` (slope [95% CI] / R² / max crosstalk; annotated slots)", "",
              "| dataset | " + " | ".join(MAIN) + " | verdict |", "|---|" + "---|" * (len(MAIN) + 1)]
        for ds in sorted({r["dataset"] for r in rows}, key=lambda d: (d not in train_ds, d)):
            cells, verdicts = [], []
            for s in MAIN:
                r = [x for x in rows if x["dataset"] == ds and x["slot"] == s]
                if not r or not r[0]["annotated"]:
                    cells.append("–")
                    continue
                r = r[0]
                cells.append(f"{f(r['slope'])} [{f(r['slope_lo'])}, {f(r['slope_hi'])}] / {f(r['r2'])} / {f(r['crosstalk_max'])}")
                verdicts.append(r["pass"])
            v = "PASS" if verdicts and all(verdicts) else "FAIL" if verdicts else "–"
            L.append(f"| {ds}{'' if ds in train_ds else ' (secondary)'} | " + " | ".join(cells) + f" | {v} |")
        lat = [r for r in res["t1_lateral"] if r["set"] == which]
        L += ["", f"Lateral ±{LATERAL:.0f} um (expected dx = {2 * LATERAL:.0f} um, pass ±20%):", "",
              "| dataset | dx um [95% CI] | B-scan x slot fits | verdict |", "|---|---|---|---|"]
        for r in lat:
            L.append(f"| {r['dataset']}{'' if r['training'] else ' (secondary)'} | {f(r['dx_um'], 1)} "
                     f"[{f(r['dx_lo'], 1)}, {f(r['dx_hi'], 1)}] | {r['n_bscan_slots']} | {pf(r['pass'])} |")
        L += ["", f"T5 extrapolation (Delta / c, mean over annotated slots), set `{which}`:", "",
              "| dataset | " + " | ".join(f"c={c:+d}" for c in COMMON_T5) + " |", "|---|" + "---|" * len(COMMON_T5)]
        for ds in sorted({r["dataset"] for r in rows}):
            L.append(f"| {ds} | " + " | ".join(f(mean_over_slots(rows, f't5_ratio_c{c:+.0f}', dataset=ds, annotated=True))
                                             for c in COMMON_T5) + " |")
        L.append("")
    # T2
    if res["t2"]:
        L += ["## T2a/b bypass (test): slope of Delta_jk on a_k - a_j, pooled over j != k and shared annotated slots", "",
              "| test | dataset j | n points | subjects | slope [95% CI] | R² | verdict |", "|---|---|---|---|---|---|---|"]
        for r in res["t2"]:
            if r["test"] == "T2a_S3b":
                v = (r["slope"] < 0.25 and r["slope_hi"] < 1) if r["dataset"] == "pooled" else None
                v = None if v is None else ("bypass confirmed" if v else "bypass NOT confirmed")
            else:
                v = pf(bool(0.9 <= r["slope"] <= 1.1)) if r["dataset"] == "pooled" else "–"
            L.append(f"| {r['test']} | {r['dataset']} | {r['n']} | {r.get('n_subjects', '–')} | {f(r['slope'])} "
                     f"[{f(r['slope_lo'])}, {f(r['slope_hi'])}] | {f(r['r2'])} | {v or '–'} |")
        L.append("")
    if res["t2cd"]:
        rows = res["t2cd"]
        dss = sorted({r["dataset"] for r in rows})
        L += ["## T2c spread / T2d error (valid; mean over the dataset's annotated main slots, um)", "",
              "| dataset | S0 spread | SP spread (drawn prompt) | SP / S0 | SP-0 spread (expected mixture) | T2c | "
              "S0 MAD (native) | SP MAD (drawn labels) | SP / S0 | SP-0 MAD (drawn labels) | T2d |", "|---" * 11 + "|"]
        for ds in dss:
            s0 = mean_over_slots(rows, "spread_um", test="T2c", run="S0", dataset=ds)
            sp = mean_over_slots(rows, "spread_um", test="T2c", run="SP_drawn", dataset=ds)
            sp0 = mean_over_slots(rows, "spread_um", test="T2c", run="SP0", dataset=ds)
            exp = mean_over_slots(rows, "spread_expected_um", test="T2c", run="SP0", dataset=ds)
            m0 = mean_over_slots(rows, "mad_um", test="T2d", run="S0", dataset=ds)
            m1 = mean_over_slots(rows, "mad_um", test="T2d", run="SP_drawn", dataset=ds)
            m2 = mean_over_slots(rows, "mad_um", test="T2d", run="SP0", dataset=ds)
            L.append(f"| {ds} | {f(s0)} | {f(sp)} | {f(sp / s0)} | {f(sp0)} ({f(exp)}) | {pf(bool(sp <= 1.5 * s0))} | "
                     f"{f(m0)} | {f(m1)} | {f(m1 / m0)} | {f(m2)} | {pf(bool(m1 <= 1.25 * m0))} |")
        L.append("")
    if res["t3"]:
        rows = res["t3"]
        L += ["## T3 round trip (test): SP with the dataset's own anchor vs its native labels, against S0", "",
              "| dataset | slot | bias SP | bias S0 | |diff| | noise (S0 seed 1 - 0) | MAD SP | MAD S0 | MAD ratio | verdict |",
              "|---" * 10 + "|"]
        for ds in sorted({r["dataset"] for r in rows}, key=lambda d: (d not in train_ds, d)):
            for s in MAIN:
                g = {r["run"]: r for r in rows if r["dataset"] == ds and r["slot"] == s}
                if "SP_anchor" not in g:
                    continue
                a, b0, b1 = g["SP_anchor"], g["S0"], g.get("S0_seed1")
                d = abs(a["bias_um"] - b0["bias_um"])
                ok = bool(d <= 1.0 and a["mad_um"] <= 1.25 * b0["mad_um"])
                L.append(f"| {ds}{'' if ds in train_ds else ' (secondary)'} | {s} | {f(a['bias_um'])} | {f(b0['bias_um'])} | "
                         f"{f(d)} | {f(abs(b1['bias_um'] - b0['bias_um'])) if b1 else '–'} | {f(a['mad_um'])} | "
                         f"{f(b0['mad_um'])} | {f(a['mad_um'] / b0['mad_um'])} | {pf(ok)} |")
        L.append("")
    if res["t4"]:
        L += ["## T4 OCT5k graders (test, descriptive): bias (label - pred) / MAD, um", "",
              "| prediction | labels | " + " | ".join(annotated("oct5k")) + " |", "|---|---|" + "---|" * len(annotated("oct5k"))]
        for run, lab in sorted({(r["run"], r["labels"]) for r in res["t4"]}):
            cells = []
            for s in annotated("oct5k"):
                r = [x for x in res["t4"] if x["run"] == run and x["labels"] == lab and x["slot"] == s]
                cells.append(f"{f(r[0]['bias_um'])} / {f(r[0]['mad_um'])}" if r else "–")
            L.append(f"| {run} | {lab} | " + " | ".join(cells) + " |")
        L.append("")
    path = os.path.join(args.out, "report.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("wrote", path)


def figure(runs, args, tag, anchors, train_ds):
    """Descriptive counterfactual figure: one test B-scan per dataset (the middle record), SP under the edge
    prompt (white dashed) and under every training dataset's anchor, over the image; 64-column window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SP = load(runs["sp"], "test", tag)
    dss = [d for d in train_ds + ["heg", "aroi_lines"] if d in set(SP["dataset"])]
    names = ["zero"] + [f"anchor_{d}" for d in train_ds]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, axes = plt.subplots(len(dss), 1, figsize=(9, 2.6 * len(dss)))
    for ax, ds in zip(np.atleast_1d(axes), dss):
        b = np.nonzero(SP["dataset"] == ds)[0]
        i = b[len(b) // 2]
        W = SP["pos__zero"].shape[-1]
        x = np.arange(W // 2 - 32, W // 2 + 32)
        if "fig_index" in SP and i in set(SP["fig_index"].tolist()):
            img = SP["fig_img"][list(SP["fig_index"]).index(i)].astype(np.float32)
            ax.imshow(img, cmap="gray", aspect="auto", interpolation="nearest")
        for c, n in zip(colors[1:], names[1:]):
            for k in range(len(MAIN)):
                ax.plot(x, SP[f"pos__{n}"][i, k, x], color=c, lw=0.9, label=(n.replace("anchor_", "") if k == 0 else None))
        for k in range(len(MAIN)):
            ax.plot(x, SP["pos__zero"][i, k, x], color="w", lw=0.9, ls="--", label=("edge (zero)" if k == 0 else None))
        z = SP["pos__zero"][i][:, x]
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(z.max() + 15, z.min() - 15)
        ax.set_title(f"{ds}: {SP['volume'][i]} B-scan {SP['slice_index'][i]} (crop px; 1 px = {SP['um_per_px'][i]:.2f} um)",
                     fontsize=8)
        ax.set_ylabel("row")
    np.atleast_1d(axes)[0].legend(fontsize=6, ncol=4, loc="upper right")
    fig.tight_layout()
    path = os.path.join(args.out, "counterfactual_lines.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, h in (("sp", "SP run (prompted)"), ("sp0", "SP-0 run (zero prompt)"), ("s3b", "S3b run (dataset one-hot)"),
                 ("s0", "S0 seed 0 (reference, native)"), ("s0b", "S0 seed 1 (noise floor)")):
        ap.add_argument(f"--{k}", required=True, help=h)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS + HELD_OUT_SETS)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--data_root", default=None, help="default: the S0 run's data_root, for every run")
    ap.add_argument("--n_per_volume", type=int, default=0, help="0 = all")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: at most this many B-scans per dataset and set")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--skip_predict", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    runs = {k: getattr(args, k) for k in ("s0", "s0b", "sp", "sp0", "s3b")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.skip_predict:
        run_predictions(runs, args, device)
    analyse(runs, args)


if __name__ == "__main__":
    main()
