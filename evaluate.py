"""Model loading for the evaluation scripts (load_model, find_ckpt), and a test-split evaluation with
ground-truth optimisation that the paper does not use (the paper's evaluation: evaluate_injection.py and
ranking_metrics.py).

For every run, test dataset and boundary slot, the STORED ground truth is moved until it best
matches the model's prediction:
    gt'(x) = gt(x - dx) + dy        (dx in source columns, dy in source px, + = deeper / to the right)
(dx, dy) is found by an exhaustive grid search over DX_GRID x DY_GRID (-2..2 source columns in
0.25 steps x -10..10 source px in 0.05 steps) minimising the mean absolute error (MAE). The MAE of
every dy is computed exactly from the sorted residuals and their prefix sums,
    MAE(dy) = (dy*k - S_k + (S_n - S_k) - dy*(n - k)) / n,   k = #residuals < dy,
so the full surface costs one sort per dx. The surface is saved per run (<run>/eval/gt_opt_surface_*.npz).
As a check, the continuous optimum at the grid's dx (the median residual) is reported too; it agrees
with the grid dy to within half a grid step. Optima on the grid border are flagged.
Reported per (dataset, slot):

    mad_raw        MAE against the stored GT, no shift           (source px and um)
    bias_raw       mean(pred - gt), no shift
    dy, dx         the optimal shift (dy with a 95% cluster-bootstrap CI over volumes at the optimal dx)
    mad_opt        MAE after the optimal shift: the error that no constant offset explains
    dy_vol_iqr     spread of the per-volume optimal dy (at the optimal dx): is the offset constant?
    arm_shift      the row / column shift that this run's training labels had applied (reference:
                   a model that reproduces its training labels has dy ~ arm row shift, dx ~ arm col shift)

and per dataset a common dx (minimising the summed MAE over its slots, each slot with its own dy).

All runs see identical inputs: the test B-scans are read with the stored labels (`native` label
operations) and the deterministic validation crop, whatever the run's arm. Predictions are cached
per run in <run>/eval/pred_test_<ckpt>.npz.

Usage (GPU):
    python evaluate.py --runs outputs/<run>/<ts> ... [--ckpt best|last]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from simple_sdnet import data, frame
from simple_sdnet.lit import SimpleSDNetModule

DX_GRID = np.round(np.arange(-2.0, 2.0001, 0.25), 2)
DY_GRID = np.round(np.arange(-10.0, 10.0001, 0.05), 2)
N_BOOT = 1000
DS_NAMES = sorted(frame.DATASETS)


# ---------------------------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------------------------
def find_ckpt(run, which):
    if which == "last":
        return os.path.join(run, "checkpoints", "last.ckpt")
    c = sorted(glob.glob(os.path.join(run, "checkpoints", "best-*.ckpt")))
    if not c:
        raise FileNotFoundError(f"no best-*.ckpt in {run}/checkpoints")
    return c[-1]


def load_model(run, ckpt, device):
    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run, "config_resolved.yaml")), resolve=True)
    cfg["model"]["encoder_weights"] = None            # weights come from the checkpoint
    m = SimpleSDNetModule(cfg, cfg["val_datasets"])
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd)
    return m.to(device).eval(), cfg


@torch.no_grad()
def predict(model, cfg, datasets, data_root, max_bscans, batch_size, num_workers, device, seed=0, splits_json=None,
            split="test"):
    """split: 'test', or 'all' (train + valid + test: a held-out source in leave-one-out was never
    trained on, so every volume is a test volume)."""
    ops = data.load_label_ops("native")                # identical inputs and GT for every arm
    size = (cfg["image_height"], cfg["image_width"])
    out = {}
    for ds in datasets:
        cache_dir = None if splits_json else os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
        recs = []
        for sp in (("train", "valid", "test") if split == "all" else (split,)):
            recs += data.build_index(sp, [ds], data_root, splits_json=splits_json,
                                     min_valid_frac=cfg["min_valid_frac"], cache_dir=cache_dir)
        recs = data.subsample_evenly(recs, max_bscans)
        dset = data.BScanDataset(recs, data.build_pipeline(False, ops, size, target_spacing_um=cfg.get("target_spacing_um")), train=False, seed=seed)
        dl = DataLoader(dset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        P, G, SH, SW, UM, IDX = [], [], [], [], [], []
        for b in dl:
            pos = model(b["img"].to(device))["positions"].float().cpu()
            P.append(pos.numpy().astype(np.float32)); G.append(b["gt_surface"].numpy().astype(np.float32))
            SH.append(b["scale_h"].numpy()); SW.append(b["scale_w"].numpy()); UM.append(b["axial_um"].numpy())
            IDX.append(b["index"].numpy())
        idx = np.concatenate(IDX)
        out[ds] = dict(pred=np.concatenate(P), gt=np.concatenate(G), scale_h=np.concatenate(SH),
                       scale_w=np.concatenate(SW), axial_um=np.concatenate(UM),
                       volume=np.array([recs[i]["volume"] for i in idx]), slice_index=np.array([recs[i]["slice_index"] for i in idx]),
                       H=size[0])
        print(f"[predict] {ds}: {len(idx)} B-scans", flush=True)
    return out


# ---------------------------------------------------------------------------------------------
# ground-truth optimisation
# ---------------------------------------------------------------------------------------------
def shift_cols(gt, s):
    """gt (N, W) crop-frame rows; new(x) = gt(x - s) for per-row shifts s (N,), linear interpolation.
    Invalid (<= 0) entries and anything interpolated from them stay invalid (NaN)."""
    N, W = gt.shape
    g = np.where(gt > 0, gt, np.nan)
    x = np.arange(W)[None, :] - s[:, None]
    x0 = np.floor(x).astype(int)
    f = x - x0
    def take(xi):
        ok = (xi >= 0) & (xi < W)
        v = np.take_along_axis(g, np.clip(xi, 0, W - 1), axis=1)
        return np.where(ok, v, np.nan)
    return (1 - f) * take(x0) + f * take(x0 + 1)


def residuals(d, slot, dx):
    """pred - gt(x - dx) in SOURCE px, valid entries only; plus the volume of each entry and um/px."""
    pred, gt = d["pred"][:, slot], d["gt"][:, slot]
    g = shift_cols(gt, dx * d["scale_w"]) if dx != 0 else np.where(gt > 0, gt, np.nan)
    ok = np.isfinite(g) & (g < d["H"])
    r = (pred - g) / d["scale_h"][:, None]
    vol = np.broadcast_to(d["volume"][:, None], r.shape)
    um = np.broadcast_to(d["axial_um"][:, None], r.shape)
    return r[ok], vol[ok], um[ok]


def boot_dy(r, vol, rng, per_vol_max=2000):
    uv = np.unique(vol)
    groups = []
    for v in uv:
        x = r[vol == v]
        if len(x) > per_vol_max:
            x = rng.choice(x, per_vol_max, replace=False)
        groups.append(x)
    bs = [np.median(np.concatenate([groups[j] for j in rng.integers(0, len(uv), len(uv))])) for _ in range(N_BOOT)]
    per_vol = np.array([np.median(gp) for gp in groups])
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], per_vol


def mae_over_dy(r, dy_grid=DY_GRID):
    """Exact MAE of (r - dy) for every dy in dy_grid, via sorting and prefix sums."""
    r = np.sort(r)
    n = len(r)
    S = np.concatenate([[0.0], np.cumsum(r, dtype=np.float64)])
    k = np.searchsorted(r, dy_grid)
    return (dy_grid * k - S[k] + (S[n] - S[k]) - dy_grid * (n - k)) / n


def optimise(preds, arm_ops, rng, surfaces=None):
    """surfaces: optional dict, filled with (dataset, slot) -> MAE surface (len(DX_GRID), len(DY_GRID))."""
    res = {}
    i0 = list(DX_GRID).index(0.0)
    for ds, d in preds.items():
        slots = frame.slot_index(ds)
        res[ds] = dict(slots={}, common_dx=None)
        tot = np.zeros(len(DX_GRID))
        for li, g in enumerate(slots):
            if g is None:
                continue
            slot = frame.GLOBAL[g]
            r0, vol0, um0 = residuals(d, g, 0.0)
            if len(r0) == 0:
                continue
            surf = np.stack([mae_over_dy(residuals(d, g, float(dx))[0]) for dx in DX_GRID])   # (n_dx, n_dy)
            tot += surf.min(axis=1)
            kx, ky = np.unravel_index(int(np.argmin(surf)), surf.shape)
            dx_opt, dy_opt, mad_opt = float(DX_GRID[kx]), float(DY_GRID[ky]), float(surf[kx, ky])
            if surfaces is not None:
                surfaces[f"{ds}/{slot}"] = surf.astype(np.float32)
            r, vol, um = residuals(d, g, dx_opt)
            dy_exact = float(np.median(r))
            ci, per_vol = boot_dy(r, vol, rng)   # CI of the median residual at dx_opt, <= 2000 residuals per volume
            u = float(np.median(um0))
            res[ds]["slots"][slot] = dict(
                n=int(len(r0)), n_vol=int(len(np.unique(vol0))), um_per_px=u,
                mad_raw_px=float(np.mean(np.abs(r0))), bias_raw_px=float(np.mean(r0)), median_raw_px=float(np.median(r0)),
                dy_px=dy_opt, dy_ci_px=ci, dx_cols=dx_opt, mad_opt_px=mad_opt,
                dy_exact_px=dy_exact, mad_exact_px=float(np.mean(np.abs(r - dy_exact))),
                on_grid_border=bool(kx in (0, len(DX_GRID) - 1) or ky in (0, len(DY_GRID) - 1)),
                dy_at_dx0_px=float(DY_GRID[int(np.argmin(surf[i0]))]), mad_at_dx0_px=float(surf[i0].min()),
                mad_raw_um=float(np.mean(np.abs(r0))) * u, mad_opt_um=mad_opt * u, dy_um=dy_opt * u,
                dy_vol_iqr_px=[float(np.percentile(per_vol, 25)), float(np.percentile(per_vol, 75))],
                mad_min_over_dy_per_dx_px=surf.min(axis=1).tolist(),
                # evaluation-only datasets have no label operations: their arm shift is 0
                arm_row_shift_px=float(arm_ops[ds]["row_shift_px"][li]) if ds in arm_ops else 0.0,
                arm_col_shift=float(arm_ops[ds]["col_shift"]) if ds in arm_ops else 0.0)
        if res[ds]["slots"]:
            res[ds]["common_dx"] = float(DX_GRID[int(np.argmin(tot))])
            res[ds]["common_dx_mad_sum_gain_px"] = float(tot[i0] - tot.min())
    return res


# ---------------------------------------------------------------------------------------------
def table(results):
    L = ["Test split. Stored GT moved to best match the prediction: gt'(x) = gt(x - dx) + dy.",
         "dy, mad in source px (um in brackets for mad); arm = the shift the run's training labels had.", ""]
    for ds in DS_NAMES:
        if not any(ds in r["eval"] for r in results.values()):
            continue
        L.append(f"## {ds}")
        L.append("slot | " + " | ".join(f"{a}: mad_raw -> mad_opt (um) ; dy [CI] (arm) ; dx (arm)" for a in results))
        for slot in frame.GLOBAL:
            cells, any_ = [], False
            for a, r in results.items():
                s = r["eval"].get(ds, {}).get("slots", {}).get(slot)
                if s is None:
                    cells.append("-")
                    continue
                any_ = True
                cells.append(f"{s['mad_raw_px']:.2f} -> {s['mad_opt_px']:.2f} ({s['mad_raw_um']:.1f} -> {s['mad_opt_um']:.1f}) ; "
                             f"{s['dy_px']:+.2f} [{s['dy_ci_px'][0]:+.2f},{s['dy_ci_px'][1]:+.2f}] ({s['arm_row_shift_px']:+.2f}) ; "
                             f"{s['dx_cols']:+.2f} ({s['arm_col_shift']:+.1f})")
            if any_:
                L.append(f"{slot} | " + " | ".join(cells))
        L.append("common dx per dataset: " + ", ".join(f"{a} {r['eval'][ds]['common_dx']:+.2f}" for a, r in results.items() if ds in r["eval"]))
        L.append("")
    # macro summary
    L.append("## macro over (dataset, slot): mean mad_raw / mad_opt (um)")
    for a, r in results.items():
        raw = [s["mad_raw_um"] for d in r["eval"].values() for s in d["slots"].values()]
        opt = [s["mad_opt_um"] for d in r["eval"].values() for s in d["slots"].values()]
        L.append(f"{a}: {np.mean(raw):.2f} / {np.mean(opt):.2f}  ({len(raw)} pairs)")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ckpt", choices=["best", "last"], default="best")
    ap.add_argument("--datasets", nargs="*", default=None, help="default: the run's val_datasets")
    ap.add_argument("--data_root", default=os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct")))
    ap.add_argument("--max_bscans", type=int, default=3000, help="per dataset, evenly spaced")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="comparison table path (default outputs/eval_<ckpt>_<arms>.txt)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for cached predictions / result files (e.g. smoke)")
    ap.add_argument("--splits_json", default=None, help="testing only: alternative splits file (no index cache)")
    ap.add_argument("--target_spacing_um", type=float, nargs=2, default=None, metavar=("AXIAL", "LATERAL"),
                    help="override the run's preprocessing: resample to this spacing (um/px); use a --tag")
    ap.add_argument("--image_size", type=int, nargs=2, default=None, metavar=("H", "W"), help="override the crop")
    ap.add_argument("--split", choices=["test", "all"], default="test",
                    help="all = train + valid + test (held-out source in leave-one-out)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for run in a.runs:
        run = run.rstrip("/")
        ckpt = find_ckpt(run, a.ckpt)
        os.makedirs(os.path.join(run, "eval"), exist_ok=True)
        sfx = f"{a.ckpt}{'_' + a.tag if a.tag else ''}"
        cache = os.path.join(run, "eval", f"pred_{a.split}_{sfx}.npz")
        cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run, "config_resolved.yaml")), resolve=True)
        datasets = a.datasets or cfg["val_datasets"]
        if os.path.exists(cache) and not a.recompute:
            z = np.load(cache, allow_pickle=True)
            preds = z["preds"].item()
        else:
            model, cfg = load_model(run, ckpt, device)
            if a.target_spacing_um is not None:
                cfg["target_spacing_um"] = list(a.target_spacing_um)
            if a.image_size is not None:
                cfg["image_height"], cfg["image_width"] = a.image_size
            print(f"[preprocessing] target_spacing_um={cfg.get('target_spacing_um')} "
                  f"crop {cfg['image_height']}x{cfg['image_width']}", flush=True)
            preds = predict(model, cfg, datasets, a.data_root, a.max_bscans, a.batch_size, a.num_workers, device,
                            splits_json=a.splits_json, split=a.split)
            np.savez_compressed(cache, preds=np.array(preds, dtype=object), ckpt=ckpt)
            del model
        arm_ops = json.load(open(os.path.join(run, "label_ops.json")))["datasets"]
        surfaces = {}
        ev = optimise(preds, arm_ops, np.random.default_rng(0), surfaces)
        np.savez_compressed(os.path.join(run, "eval", f"gt_opt_surface_{a.split}_{sfx}.npz"), dx_grid=DX_GRID, dy_grid=DY_GRID,
                            **{k.replace("/", "__"): v for k, v in surfaces.items()})
        with open(os.path.join(run, "eval", f"gt_opt_{a.split}_{sfx}.json"), "w") as f:
            json.dump(dict(run=run, ckpt=ckpt, dx_grid=DX_GRID.tolist(), dy_grid=[float(DY_GRID[0]), float(DY_GRID[-1]), 0.05],
                           eval=ev), f, indent=1)
        label = cfg.get("run_label") or cfg["arm"]
        results[label] = dict(run=run, ckpt=ckpt, eval=ev)
        print(f"[eval] {label}: {run} ({os.path.basename(ckpt)})", flush=True)
    txt = table(results)
    print(txt)
    sp = "" if a.split == "test" else f"_{a.split}"
    out = a.out or os.path.join("outputs", f"eval_{a.ckpt}{sp}{'_' + a.tag if a.tag else ''}_{'-'.join(results)}.txt")
    with open(out, "w") as f:
        f.write(txt + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
