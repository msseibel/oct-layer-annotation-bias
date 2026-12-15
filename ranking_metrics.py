"""MAD, siMAD (shift-invariant MAD), failure rate and Dice from the prediction caches of evaluate_injection.py
(identical B-scans for every run, checked by checksum).

Per evaluated set (test: ID test of the six training sources + HEG + AROI lines; ood: Chiu 2015 graders 1 / 2),
against the stored (native) labels, main slots of frame iowa that the dataset annotates, label columns only,
fluid columns excluded (as evaluate_injection.py). e = pred - label in um, per A-scan (vertical distance).

Offset (one per dataset and line, shared by every measure below): c = the shift that minimises the reported MAD
  of e - c over the whole dataset (mean over subjects of the mean over their volumes of the mean over the volume's
  A-scans; the subject is the independent observation), so simad = min_c mad(e - c) <= mad. Computed exactly as a
  weighted median of e, each A-scan weighted 1 / (n_subjects * n_volumes(subject) * n_ascans(volume))
  (min_mad_shift). Reported as metric `offset` (positive = prediction
  deeper). It is the set-level bias (model's own offset + bias mismatch) that the invariant measures remove; it is
  not scored.
Per volume:
  bias     line k: mean e (signed, um).
  mad      line k: mean |e| (um), mean absolute distance.
  simad    line k: mean |e - c| (um), shift-invariant MAD.
  simad_xf line k: as simad, but c = min_mad_shift on the other half of the dataset's subjects (cross-fit check of
           the optimism of fitting c on the scored data; halves = alternate subjects in sorted order).
  fail20   line k: share of A-scans with |e - c| > 20 um (invariant failure rate, tail measure).
  dice     layer between consecutive annotated main lines (u, l) of the dataset: per A-scan the label interval
           [g_u, g_l] and the predicted interval [p_u, p_l] (thickness max(0, p_l - p_u)); per volume
           Dice = 2 * sum(overlap) / sum(pred thickness + label thickness) over the A-scans where both labels
           exist, i.e. the area Dice of that layer in the volume's B-scans, from continuous lines (no
           rasterisation). Also the total retina (first to last annotated main line).
  dice_inv as dice, after shifting each predicted line by its own offset (p - c_u, p - c_l).
  cross_inv share of those A-scans whose shifted predicted thickness is negative (clipped to 0 in dice_inv).
Per dataset: mean over subjects of subject means of the per-volume values; dataset line measures = mean over its
lines, dataset Dice = mean over its layers (retina reported separately). dice - dice_inv = Dice lost to the bias.
Fluid columns (--fluid; only DukeDME = chiu2015 / chiu2015_r2 has fluid flags, each rater
its own fluids_<r> mask): exclude (default, as above) = fluid A-scans count neither for c nor for any score;
offset_clean = c on fluid-free A-scans only (no offset over fluid columns), every score on ALL A-scans;
include = all A-scans for c and scores. The paper uses offset_clean on DukeDME. Outside exclude, the line measures are also reported on the fluid A-scans
alone (mad_fluid, simad_fluid, with the same c; share_fluid = their share of the valid A-scans).
Usage (CPU):  python ranking_metrics.py --runs <run dir> ... --names <name> ... --out outputs/metrics \
    [--sets test ood ood2] [--ckpt last] [--fluid exclude|offset_clean|include]
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from simple_sdnet import frame  # noqa: E402
import evaluate_injection as ei  # noqa: E402

MAIN = list(frame.IOWA_MAIN)


FAIL_UM = 20.0      # failure threshold of fail20 (s3b mechanism report)


def _dice(gu, gl, pu, pl):
    """Area Dice of continuous per-A-scan intervals; also the share of A-scans with negative pred thickness."""
    tg = np.maximum(gl - gu, 0)
    tp = np.maximum(pl - pu, 0)
    ov = np.maximum(np.minimum(pl, gl) - np.maximum(pu, gu), 0) * (tp > 0)
    den = (tp + tg).sum()
    return (float(2 * ov.sum() / den) if den > 0 else math.nan), float((pl < pu).mean())


def min_mad_shift(e, vol, subj_of_vol):
    """The shift c minimising the reported MAD of e - c: mean over subjects of the mean over the subject's volumes
    of the mean |e - c| over the volume's A-scans. That objective is sum_i w_i |e_i - c| with
    w_i = 1 / (n_subjects * n_volumes(subject) * n_ascans(volume)), minimised by the weighted median of e.
    e: 1D errors (um) of the valid A-scans; vol: their integer volume codes; subj_of_vol: integer subject code
    per volume code. Volumes / subjects without valid A-scans do not count."""
    if e.size == 0:
        return math.nan
    n_a = np.bincount(vol, minlength=len(subj_of_vol))                  # valid A-scans per volume
    has = n_a > 0
    n_v = np.bincount(subj_of_vol[has], minlength=subj_of_vol.max() + 1)  # volumes with data per subject
    w = 1.0 / (np.count_nonzero(n_v) * n_v[subj_of_vol[vol]] * n_a[vol])
    o = np.argsort(e, kind="stable")
    cw = np.cumsum(w[o])
    return float(e[o][np.searchsorted(cw, 0.5 * cw[-1])])     # first A-scan with cumulative weight >= half


def halves(subjects):
    """Subject -> 0/1, alternating in sorted order (cross-fit split)."""
    return {s: i % 2 for i, s in enumerate(sorted(set(subjects)))}


def volume_metrics(P, subj, fluid="exclude"):
    """({(ds, kind, name, vol): value}, {(ds, line): offset um}); kinds and fluid modes see module docstring."""
    assert fluid in ("exclude", "offset_clean", "include"), fluid
    H = int(P["H"])
    slots = frame.slots(ei.FRAME)
    gt, pos = P["gt"], P["pos"]
    fl = np.broadcast_to(ei.fluid_of(P)[:, None, :], gt.shape)
    ok_clean = (gt > 0) & (gt < H) & ~fl                                  # fluid-free label A-scans
    ok = ok_clean if fluid == "exclude" else (gt > 0) & (gt < H)          # A-scans that are scored
    ok_c = ok_clean if fluid != "include" else ok                         # A-scans that fit the offset c
    um = np.broadcast_to(P["um_per_px"][:, None], gt.shape[::2])                  # (N, W)
    out, offsets = {}, {}
    for ds in np.unique(P["dataset"]):
        own = [g for g in frame.FRAMES[ei.FRAME]["lines"][ds] if g is not None and g in MAIN]
        own = sorted(own, key=MAIN.index)
        layers = [(own[i], own[i + 1], f"{own[i]}-{own[i + 1]}") for i in range(len(own) - 1)]
        layers.append((own[0], own[-1], f"retina:{own[0]}-{own[-1]}"))      # total retina (A2A: = its one layer)
        bd = np.nonzero(P["dataset"] == ds)[0]
        vols = np.unique(P["volume"][bd])
        half_of_subj = halves([subj[v] for v in vols])
        half = np.array([half_of_subj[subj[v]] for v in P["volume"][bd]])        # per B-scan of the dataset
        c, c_half = {}, {}
        vcode = np.searchsorted(vols, P["volume"][bd])                       # integer volume code per B-scan
        _, subj_code = np.unique([subj[v] for v in vols], return_inverse=True)  # integer subject code per volume
        vol_bd = np.broadcast_to(vcode[:, None], ok[bd, 0].shape)            # volume code per A-scan
        for g in own:                                                      # offsets: over the whole dataset
            k = slots.index(g)
            m = ok_c[bd, k] & np.isfinite(pos[bd, k])
            e = (pos[bd, k] - gt[bd, k]) * um[bd]
            c[g] = min_mad_shift(e[m], vol_bd[m], subj_code)
            c_half[g] = [min_mad_shift(e[mh], vol_bd[mh], subj_code) for mh in (m & (half[:, None] == h) for h in (0, 1))]
            offsets[(ds, g)] = c[g]
        for vol in vols:
            b = np.nonzero((P["dataset"] == ds) & (P["volume"] == vol))[0]
            other = 1 - half_of_subj[subj[vol]]
            for g in own:
                k = slots.index(g)
                m = ok[b, k] & np.isfinite(pos[b, k])
                if not m.any():
                    continue
                e = ((pos[b, k] - gt[b, k]) * um[b])[m]
                r = np.abs(e - c[g])
                out[(ds, "bias", g, vol)] = float(e.mean())
                out[(ds, "mad", g, vol)] = float(np.abs(e).mean())
                out[(ds, "simad", g, vol)] = float(r.mean())
                out[(ds, "simad_xf", g, vol)] = float(np.abs(e - c_half[g][other]).mean())
                out[(ds, "fail20", g, vol)] = float((r > FAIL_UM).mean())
                if fluid != "exclude":
                    f = fl[b, k][m]
                    out[(ds, "share_fluid", g, vol)] = float(f.mean())
                    if f.any():
                        out[(ds, "mad_fluid", g, vol)] = float(np.abs(e[f]).mean())
                        out[(ds, "simad_fluid", g, vol)] = float(r[f].mean())
            for u, l, name in layers:
                ku, kl = slots.index(u), slots.index(l)
                m = ok[b, ku] & ok[b, kl] & np.isfinite(pos[b, ku]) & np.isfinite(pos[b, kl])
                if not m.any():
                    continue
                gu, gl, pu, pl = gt[b, ku][m], gt[b, kl][m], pos[b, ku][m], pos[b, kl][m]
                upx = um[b][m]
                out[(ds, "dice", name, vol)] = _dice(gu, gl, pu, pl)[0]
                d_inv, cross = _dice(gu, gl, pu - c[u] / upx, pl - c[l] / upx)
                out[(ds, "dice_inv", name, vol)] = d_inv
                out[(ds, "cross_inv", name, vol)] = cross
    return out, offsets


def subject_mean(vals, subj):
    by = {}
    for v, x in vals.items():
        if np.isfinite(x):
            by.setdefault(subj[v], []).append(x)
    return float(np.mean([np.mean(x) for x in by.values()])) if by else math.nan, len(by)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=["test", "ood"])
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--fluid", default="exclude", choices=("exclude", "offset_clean", "include"),
                    help="fluid A-scans (DukeDME): exclude everywhere, offset_clean = c fluid-free but scores on all, include")
    ap.add_argument("--pos_key", default="pos", help="pos_ruleA: rule-A sensitivity row (runs without the key use pos)")
    a = ap.parse_args()
    assert len(a.runs) == len(a.names)
    os.makedirs(a.out, exist_ok=True)
    tag = ei.ckpt_tag(a.ckpt)
    rows = []
    L = ["# Ranking metrics: siMAD, MAD, bias, failure rate per line (um) and Dice per layer, against the native labels", "",
         f"Runs: " + ", ".join(f"{n} = `{r}`" for n, r in zip(a.names, a.runs)) + f"; checkpoint tag `{tag}`; positions `{a.pos_key}`; fluid A-scans `{a.fluid}`.",
         "Dataset value = mean over subjects; line measures = mean over the dataset's annotated main lines, Dice = mean over "
         "the layers between consecutive annotated main lines (retina = first to last line, separate column).", ""]
    for which in a.sets:
        preds = [ei.load_pred(r, which, tag) for r in a.runs]
        for P in preds:
            if a.pos_key != "pos" and a.pos_key in P:
                P["pos"] = P[a.pos_key]
        P0 = preds[0]
        for n, P in zip(a.names, preds):
            assert np.array_equal(P["volume"], P0["volume"]) and np.allclose(P["checksum"], P0["checksum"], rtol=1e-9), \
                f"{n} {which}: different B-scans / inputs than {a.names[0]}"
        ei.check_same_images(P0, which)
        subj = {v: ei.subject_of_volume(d, v) for d, v in zip(P0["dataset"], P0["volume"])}
        per_run = {}
        for n, P in zip(a.names, preds):
            vm, offs = volume_metrics(P, subj, a.fluid)
            for (ds, g), c in offs.items():
                rows.append(dict(run=n, set=which, dataset=ds, metric="offset", item=g, value=c, n_subjects=""))
                per_run.setdefault(n, {})[(ds, "offset", g)] = c
            keys = sorted({k[:3] for k in vm})
            for ds, kind, name in keys:
                val, ns = subject_mean({k[3]: v for k, v in vm.items() if k[:3] == (ds, kind, name)}, subj)
                rows.append(dict(run=n, set=which, dataset=ds, metric=kind, item=name, value=val, n_subjects=ns))
                per_run.setdefault(n, {})[(ds, kind, name)] = val
        dss = sorted({k[0] for d in per_run.values() for k in d}, key=lambda d: (d in ("heg", "aroi_lines"), d))

        def cell(d, ds, kind, retina=None):
            v = [x for (dd, kk, nm), x in d.items() if dd == ds and kk == kind
                 and (retina is None or nm.startswith("retina") == retina)]
            return np.nanmean(v) if v else math.nan

        tables = (("simad", None, "siMAD (um), shift-invariant MAD, mean over lines", "{:.2f}"),
                  ("mad", None, "MAD (um), mean over lines", "{:.2f}"),
                  ("bias", None, "signed bias mean(pred - label) (um), mean over lines", "{:+.2f}"),
                  ("simad_xf", None, "siMAD with cross-fitted offset (um), mean over lines", "{:.2f}"),
                  ("fail20", None, f"failure rate: share of A-scans with |e - c| > {FAIL_UM:g} um, mean over lines", "{:.4f}"),
                  ("dice", False, "Dice, mean over layers (excl. retina)", "{:.3f}"),
                  ("dice_inv", False, "invariant Dice (lines shifted by their offsets), mean over layers (excl. retina)", "{:.3f}"),
                  ("dice_loss", False, "Dice lost to the bias: dice_inv - dice, mean over layers (excl. retina)", "{:+.3f}"),
                  ("dice", True, "Dice of the total retina", "{:.3f}"),
                  ("dice_inv", True, "invariant Dice of the total retina", "{:.3f}"))
        for kind, retina, label, fmt in tables:
            L += [f"## Set `{which}`: {label}", "", "| run | " + " | ".join(dss) + " |", "|---|" + "---|" * len(dss)]
            for n in a.names:
                d = per_run[n]
                vals = [cell(d, ds, "dice_inv", retina) - cell(d, ds, "dice", retina) if kind == "dice_loss"
                        else cell(d, ds, kind, retina) for ds in dss]
                L.append(f"| {n} | " + " | ".join("–" if not np.isfinite(v) else fmt.format(v) for v in vals) + " |")
            L.append("")
        L += [f"## Set `{which}`: offsets c per line (um, shift minimising the MAD of pred - label, positive = prediction deeper)", ""]
        lines = [g for g in MAIN if any((ds, "offset", g) in per_run[n] for n in a.names for ds in dss)]
        L += ["| run | dataset | " + " | ".join(lines) + " |", "|---|---|" + "---|" * len(lines)]
        for n in a.names:
            for ds in dss:
                vals = [per_run[n].get((ds, "offset", g), math.nan) for g in lines]
                if any(np.isfinite(vals)):
                    L.append(f"| {n} | {ds} | " + " | ".join("–" if not np.isfinite(v) else f"{v:+.2f}" for v in vals) + " |")
        L.append("")
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
