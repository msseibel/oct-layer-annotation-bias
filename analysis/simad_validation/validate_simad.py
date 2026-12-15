"""Validation of siMAD and of its offset c^(m)_{o,b} against known ground truth (the paper's siMAD validation table).

Part A, injected bias (ground truth = the injected shift beta_j). Runs of configs/inj7.yaml on the test split of the
six training sets, all scored against the NATIVE labels: S0 seeds 0/1 (native labels), S1v2 P1-P3 (labels of set j
shifted by beta_j in {-15.5, 0, +15.5} um, bias sign: beta > 0 moves the lines UP), S2b (the same shifts drawn
at random per B-scan). Per run, set and line: MAD, siMAD and the offset c = argmin_c MAD(e - c)
(ranking_metrics.min_mad_shift, e = pred - label, + = prediction deeper). A model that reproduces beta_j has
e(S1) = e(S0) - beta_j, so the recovered bias is beta_hat = c(S0) - c(S1) (S0: mean of the two seeds), and
siMAD(S1) should equal siMAD(S0) up to the S0 seed difference.

Part B, same B-scans, two annotation sets (ground truth = the labels themselves). For each pair (A, B) and line,
the model-free offset between the sets d_BA = argmin_d MAD(label_B - label_A - d) (same subject weighting as
siMAD; fluid columns excluded), compared with Delta c = c_A - c_B of every model (expected Delta c = d_BA), and
the change of MAD and siMAD between the two references. Pairs grouped by what differs: the annotation TOOL
(HEG (Tian) clicks + linear interpolation vs OCTAVE 3D Slicer region painting; Isfahan freehand vs live-wire)
or only the RATER (DukeDME raters 1 / 2, same tool; OCT5k raters 1 / 2 / 3, same tool).
--fluid: mode of ranking_metrics.volume_metrics for the model scores of part B (exclude = fluid A-scans left out;
offset_clean = c on fluid-free A-scans, MAD / siMAD on all A-scans; the paper uses offset_clean).
d_BA stays on the fluid-free A-scans of both raters in every mode (an offset; no offsets over fluid).
--parts A B (default both); only DukeDME has fluid flags, so part A does not depend on --fluid.

Inputs: the prediction caches (evaluate_injection.py) of the runs in RUNS_A / RUNS_B, given as run folders relative to
the repo root. The timestamps are those of the paper's runs: replace them with your own. Part B compares four
networks; the TCCT, nnU-Net and SD-LayerNet runs are not part of this repository, and a network whose run folders
do not exist is left out.

Usage (CPU, from the repo root):
  python analysis/simad_validation/validate_simad.py --out outputs/simad_validation --fluid offset_clean
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import evaluate_injection as ei  # noqa: E402
import ranking_metrics as rm  # noqa: E402
from simple_sdnet import frame  # noqa: E402

INJ = "outputs/inj7"
RUNS_A = {"S0_s0": f"{INJ}/inj_S0_seed0/2026-12-09_12-17-48", "S0_s1": f"{INJ}/inj_S0_seed1/2026-12-09_12-18-47",
          "S1_P1": f"{INJ}/inj_S1v2_P1_d15p5_seed0/2026-12-09_12-19-47",
          "S1_P2": f"{INJ}/inj_S1v2_P2_d15p5_seed0/2026-12-09_12-20-48",
          "S1_P3": f"{INJ}/inj_S1v2_P3_d15p5_seed0/2026-12-09_12-21-48",
          "S2b": f"{INJ}/inj_S2b_d15p5_seed0/2026-12-09_12-23-48"}
RUNS_B = {"U-Net_s0": RUNS_A["S0_s0"], "U-Net_s1": RUNS_A["S0_s1"],
          "TCCT_s0": "outputs/tcct7/tcct_S0_seed0/2026-12-10_00-47-42",
          "TCCT_s1": "outputs/tcct7/tcct_S0_seed1/2026-12-10_00-50-44",
          "nnU-Net_r0": "outputs/nnunet7/nnunet_S0_run0", "nnU-Net_r1": "outputs/nnunet7/nnunet_S0_run1",
          "SD-LayerNet_s0": "outputs/sdln7/sdln_S0_seed0/2026-12-11_00-28-43",
          "SD-LayerNet_s1": "outputs/sdln7/sdln_S0_seed1/2026-12-11_00-32-06"}
METHODS_B = [("U-Net", "unet"), ("TCCT", "tcct"), ("nnU-Net", "nnunet"), ("SD-LayerNet", "sdln")]
RUNS_B = {n: r for n, r in RUNS_B.items() if os.path.isdir(r)}           # networks without run folders are left out
METHODS_B = [(m, k) for m, k in METHODS_B if any(n.startswith(m + "_") for n in RUNS_B)]
PAIRS = [  # (set, A, B, what differs)
    ("ood2", "heg_obs", "heg_octave", "tool"),
    ("ood2", "isfahan_manual", "isfahan_semiauto", "tool"),
    ("ood", "chiu2015", "chiu2015_r2", "rater"),
    ("ood2", "oct5k_g1", "oct5k_g2", "rater"),
    ("ood2", "oct5k_g1", "oct5k_g3", "rater"),
]
MAIN = list(frame.IOWA_MAIN)
TAG = ei.ckpt_tag("last")


FLUID = "exclude"     # set from --fluid in main()


def dataset_values(P, subj):
    """{(ds, kind, line): value} (subject means, as ranking_metrics) and {(ds, line): offset}."""
    vm, offs = rm.volume_metrics(P, subj, FLUID)
    out = {}
    for ds, kind, name in sorted({k[:3] for k in vm}):
        if kind in ("mad", "simad", "bias"):
            out[(ds, kind, name)] = rm.subject_mean({k[3]: v for k, v in vm.items() if k[:3] == (ds, kind, name)}, subj)[0]
    return out, offs


def beta_of(run, ds):
    ops = json.load(open(os.path.join(run, "label_ops.json")))["datasets"].get(ds, {})
    assert not ops.get("volume_beta_um"), f"{run} {ds}: per-volume beta not handled"
    return float(ops.get("beta_um", 0.0))


def part_a(L, rows):
    preds = {n: ei.load_pred(r, "test", TAG) for n, r in RUNS_A.items()}
    P0 = preds["S0_s0"]
    for n, P in preds.items():
        assert np.array_equal(P["volume"], P0["volume"]) and np.allclose(P["checksum"], P0["checksum"], rtol=1e-9), n
    subj = {v: ei.subject_of_volume(d, v) for d, v in zip(P0["dataset"], P0["volume"])}
    vals, offs = {}, {}
    for n, P in preds.items():
        vals[n], offs[n] = dataset_values(P, subj)
    train = ["octa500_6mm", "octa500_3mm", "doctr_spectralis", "a2a", "hcms", "oct5k"]   # training sets of inj7
    L += ["## A. Injected bias: recovery of beta and invariance of siMAD (test split, native labels; µm)", "",
          "beta_hat = c(S0) − c(run), mean over the set's lines (S0 = mean of seeds). siMAD and MAD: mean over lines.",
          "", "| run | set | beta | beta_hat | MAD | siMAD | siMAD − siMAD(S0) |", "|---|---|---|---|---|---|---|"]
    s0_noise, rec = [], []
    for ds in train:
        lines = [g for g in MAIN if (ds, g) in offs["S0_s0"]]
        c0 = {g: np.mean([offs["S0_s0"][(ds, g)], offs["S0_s1"][(ds, g)]]) for g in lines}
        si0 = np.mean([np.mean([vals[s][(ds, "simad", g)] for g in lines]) for s in ("S0_s0", "S0_s1")])
        s0_noise.append(abs(np.mean([vals["S0_s0"][(ds, "simad", g)] for g in lines])
                            - np.mean([vals["S0_s1"][(ds, "simad", g)] for g in lines])))
        for n in RUNS_A:
            b = beta_of(RUNS_A[n], ds) if n.startswith("S1") else (math.nan if n == "S2b" else 0.0)
            bh = float(np.mean([c0[g] - offs[n][(ds, g)] for g in lines]))
            mad = float(np.mean([vals[n][(ds, "mad", g)] for g in lines]))
            si = float(np.mean([vals[n][(ds, "simad", g)] for g in lines]))
            rows.append(dict(part="A", run=n, set=ds, beta_um=b, beta_hat_um=bh, mad_um=mad, simad_um=si,
                             simad_minus_s0_um=si - si0))
            if n.startswith("S1"):
                rec.append((b, bh, si - si0, mad - np.mean([np.mean([vals[s][(ds, "mad", g)] for g in lines])
                                                            for s in ("S0_s0", "S0_s1")])))
            bs = "random" if n == "S2b" else f"{b:+.1f}"
            L.append(f"| {n} | {ds} | {bs} | {bh:+.2f} | {mad:.2f} | {si:.2f} | {si - si0:+.2f} |")
    rec = np.array(rec)
    slope, icpt = np.polyfit(rec[:, 0], rec[:, 1], 1)
    r2 = np.corrcoef(rec[:, 0], rec[:, 1])[0, 1] ** 2
    shifted = rec[rec[:, 0] != 0]
    L += ["", f"**Recovery (S1, 3 assignments × 6 sets = {len(rec)} cells):** beta_hat = {slope:.3f} · beta "
          f"{icpt:+.2f} µm, R² = {r2:.3f}; |beta_hat − beta| max {np.abs(rec[:, 1] - rec[:, 0]).max():.2f} µm, "
          f"median {np.median(np.abs(rec[:, 1] - rec[:, 0])):.2f} µm.",
          f"**Invariance:** on the shifted cells (|beta| = 15.5 µm, n = {len(shifted)}), MAD rises by "
          f"{np.median(shifted[:, 3]):.2f} µm (median; range {shifted[:, 3].min():.2f} to {shifted[:, 3].max():.2f}) "
          f"over S0, siMAD by {np.median(shifted[:, 2]):+.2f} µm (range {shifted[:, 2].min():+.2f} to "
          f"{shifted[:, 2].max():+.2f}); S0 seed difference of siMAD per set: median {np.median(s0_noise):.2f}, "
          f"max {max(s0_noise):.2f} µm.", ""]


def pair_rows(P, a, b):
    """Row indices of A and B matched by (volume, slice)."""
    key = lambda i: (P["volume"][i], int(P["slice_index"][i]))  # noqa: E731
    ia = {key(i): i for i in np.nonzero(P["dataset"] == a)[0]}
    ib = {key(i): i for i in np.nonzero(P["dataset"] == b)[0]}
    ks = sorted(set(ia) & set(ib))
    assert len(ks) == len(ia) == len(ib), f"{a}/{b}: B-scans differ"
    return np.array([ia[k] for k in ks]), np.array([ib[k] for k in ks])


def part_b(L, rows):
    slots = frame.slots(ei.FRAME)
    L += ["## B. Same B-scans, two annotation sets: model-free offset between the sets vs Delta c, MAD, siMAD (µm)",
          "", "d_BA = offset of label B relative to label A (argmin_d MAD(B − A − d), + = B deeper); Delta c = c_A − c_B "
          "per model (expected = d_BA); Δ = metric against A minus metric against B; models: mean of two runs.", "",
          "| pair | differs | line | d_BA | " + " | ".join(f"{q} " + " / ".join(m for m, _ in METHODS_B)
                                                    for q in ("Δc", "ΔMAD", "ΔsiMAD")) + " |",
          "|---|---|---|---|---|---|---|"]
    for which, a, b, what in PAIRS:
        preds = {n: ei.load_pred(r, which, TAG) for n, r in RUNS_B.items()}
        P0 = preds["U-Net_s0"]
        subj = {v: ei.subject_of_volume(d, v) for d, v in zip(P0["dataset"], P0["volume"])}
        vals, offs = {}, {}
        for n, P in preds.items():
            vals[n], offs[n] = dataset_values(P, subj)
        ra, rb = pair_rows(P0, a, b)
        H = int(P0["H"])
        fl = ei.fluid_of(P0)
        vols = np.unique(P0["volume"][ra])
        vcode = np.searchsorted(vols, P0["volume"][ra])
        _, scode = np.unique([subj[v] for v in vols], return_inverse=True)
        um = P0["um_per_px"][ra][:, None]
        lines_a = {g for g in frame.FRAMES[ei.FRAME]["lines"][a] if g in MAIN}
        lines_b = {g for g in frame.FRAMES[ei.FRAME]["lines"][b] if g in MAIN}
        for g in [g for g in MAIN if g in lines_a & lines_b]:
            k = slots.index(g)
            ga, gb = P0["gt"][ra, k], P0["gt"][rb, k]
            ok = (ga > 0) & (ga < H) & (gb > 0) & (gb < H) & ~fl[ra] & ~fl[rb]
            e = ((gb - ga) * um)[ok]
            d = rm.min_mad_shift(e, np.broadcast_to(vcode[:, None], ga.shape)[ok], scode)
            dc, dm, ds_, per_run = [], [], [], {}
            for m, mk in METHODS_B:
                rs = [n for n in RUNS_B if n.startswith(m + "_")]
                rdc = [offs[n][(a, g)] - offs[n][(b, g)] for n in rs]
                rdm = [vals[n][(a, "mad", g)] - vals[n][(b, "mad", g)] for n in rs]
                rds = [vals[n][(a, "simad", g)] - vals[n][(b, "simad", g)] for n in rs]
                dc.append(np.mean(rdc))
                dm.append(np.mean(rdm))
                ds_.append(np.mean(rds))
                # per-run values: run-to-run difference of Delta c as noise floor for the method range
                for i, (x, y, z) in enumerate(zip(rdc, rdm, rds)):
                    per_run[f"dc_{mk}_run{i}"], per_run[f"dmad_{mk}_run{i}"], per_run[f"dsimad_{mk}_run{i}"] = x, y, z
            rows.append(dict(part="B", pair=f"{a}|{b}", differs=what, line=g, d_BA_um=d,
                             **{f"dc_{m}": x for (_, m), x in zip(METHODS_B, dc)},
                             **{f"dmad_{m}": x for (_, m), x in zip(METHODS_B, dm)},
                             **{f"dsimad_{m}": x for (_, m), x in zip(METHODS_B, ds_)}, **per_run))
            f3 = lambda xs: " / ".join(f"{x:+.2f}" for x in xs)  # noqa: E731
            L.append(f"| {a} vs {b} | {what} | {g} | {d:+.2f} | {f3(dc)} | {f3(dm)} | {f3(ds_)} |")
    L.append("")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fluid", default="exclude", choices=("exclude", "offset_clean", "include"))
    ap.add_argument("--parts", nargs="+", default=["A", "B"], choices=("A", "B"))
    a = ap.parse_args()
    global FLUID
    FLUID = a.fluid
    os.makedirs(a.out, exist_ok=True)
    L = ["# siMAD validation against known ground truth", "",
         "Script: analysis/simad_validation/validate_simad.py. Evaluation v2 caches, all B-scans; "
         f"fluid A-scans (DukeDME model scores): `{a.fluid}`.", ""]
    rows = []
    if "A" in a.parts:
        part_a(L, rows)
    if "B" in a.parts:
        part_b(L, rows)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("part", "run", "pair", "set", "line"), k))
    with open(os.path.join(a.out, "validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
