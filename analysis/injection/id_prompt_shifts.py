"""Shift of the boundary when the dataset-ID model is prompted with each training ID (paper: "Dataset ID as input").

Model: f(X, d), trained on the NATIVE labels with a one-hot dataset ID (the ID model, run label inj7/inj_S3b_seed0;
the paper uses two runs of the same config). Predictions: the evaluation-v2
caches of evaluate_s3b_s1v2.py (every B-scan of the ID test splits, HEG (Tian), AROI, DukeDME, under all six IDs).

Per image set X, slot s and prompted ID k (k annotates s; only slots X annotates; fluid-free retina columns):
  h_k = mean_{j annotating s} y_j - y_k   (um, + = the line under ID k lies higher than the mean of the prompts)
  shift = weighted median of h_k (ranking_metrics.min_mad_shift: subject -> volume -> A-scan weights), the same
  offset as siMAD; 95% CI by a cluster bootstrap over subjects.
Comparison: the bias of the annotation set k in the paper's bias figure (edge - line, healthy volumes), centred over the same
IDs, in the same sign (+ = higher). That figure corrects the 1-based row index of A2A and HCMS (lines 1 px too deep as
stored); the model learned the labels as stored, so audit_stored_centred adds that pixel back (audit - 1 px).

Usage: python id_prompt_shifts.py <cache dir run 1> [<cache dir run 2> ...] --out id_prompt/shifts.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "analysis", "annotation_bias"))

MAIN = ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "OB_RPE"]
QUANT = 100.0
AUDIT_KEY = {"octa500_6mm": "OCTA500", "octa500_3mm": "OCTA500_3mm", "doctr_spectralis": "DOCTR_S4", "a2a": "A2A",
             "hcms": "HCMS", "oct5k": "OCT5k_1"}


def subject_of_volume(ds, vol):            # = evaluate_injection.subject_of_volume (no torch import)
    import re
    name = vol.split("/")
    if ds in ("doctr_spectralis", "doctr_selff"):
        return name[1]
    if ds == "aroi_lines":
        m = re.match(r"^DB_+([^_]+)_", name[-1])
        return m.group(1) if m else name[-1]
    return name[-1]


def min_mad_shift(e, vol, subj_of_vol):    # = ranking_metrics.min_mad_shift
    n_a = np.bincount(vol, minlength=len(subj_of_vol))
    has = n_a > 0
    n_v = np.bincount(subj_of_vol[has], minlength=subj_of_vol.max() + 1)
    w = 1.0 / (np.count_nonzero(n_v) * n_v[subj_of_vol[vol]] * n_a[vol])
    o = np.argsort(e, kind="stable")
    cw = np.cumsum(w[o])
    return float(e[o][np.searchsorted(cw, 0.5 * cw[-1])])


def audit_offsets(stored=False):
    """Median of the paper's bias figure (edge - line, um) per (training dataset, slot); stored=True: as stored, i.e. without the
    index correction of conventions_all.INDEX_SHIFT (A2A, HCMS: -1 native px, line deeper = lower)."""
    import paper_fig_audit as pfa
    import conventions_all as ca
    out = {}
    for d, key in AUDIT_KEY.items():
        for s in MAIN:
            o = pfa.offset(key, s.replace("_", "-") if s != "OB_RPE" else s)
            if o is not None:
                um = pfa.P["ILM"][key]["um_per_px"] if key in pfa.P["ILM"] else 0.0
                out[(d, s)] = o[0] + (ca.INDEX_SHIFT.get(key, 0) * um if stored else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "id_prompt", "shifts.csv"))
    ap.add_argument("--n_boot", type=int, default=0)
    a = ap.parse_args()
    from simple_sdnet import frame
    lines = frame.FRAMES["iowa"]["lines"]
    aud = audit_offsets()
    aud_st = audit_offsets(stored=True)
    rng = np.random.default_rng(0)
    rows = []
    for ri, cdir in enumerate(a.caches):
        for which in ("test", "ood"):
            z = np.load(os.path.join(cdir, f"pred_{which}_{'last_v3' if which == 'test' else 'last_v2'}.npz"))  # test: eval v3
            ds_all, vol_all = z["dataset"], z["volume"]
            tds = [str(t) for t in z["train_datasets"]]
            base = z["retina"] & ~z["fluid"]
            um = z["um_per_px"]
            for X in dict.fromkeys(ds_all):
                if X == "chiu2015_r2":
                    continue
                b = np.nonzero(ds_all == X)[0]
                vols, vcode = np.unique(vol_all[b], return_inverse=True)
                subs, s_of_v = np.unique([subject_of_volume(X, v) for v in vols], return_inverse=True)
                m = base[b]
                vcol = np.broadcast_to(vcode[:, None], m.shape)[m]
                for si, s in enumerate(MAIN):
                    if s not in lines[X]:
                        continue
                    ks = [k for k in tds if s in lines[k]]
                    Y = {k: (z[f"pos__id_{k}"][b, si].astype(np.float32) / QUANT * um[b, None])[m] for k in ks}
                    mean = np.mean([Y[k] for k in ks], axis=0)
                    full = all((k, s) in aud for k in ks)
                    a_mean = np.mean([aud[(k, s)] for k in ks]) if full else np.nan
                    a_mean_st = np.mean([aud_st[(k, s)] for k in ks]) if full else np.nan
                    for k in ks:
                        h = mean - Y[k]
                        c = min_mad_shift(h, vcol, s_of_v)
                        bs = []
                        for _ in range(a.n_boot):
                            pick = rng.integers(0, len(subs), len(subs))
                            # rebuild codes: each drawn subject is a new cluster
                            parts, vv, ss = [], [], []
                            for newsub, p in enumerate(pick):
                                for v in np.nonzero(s_of_v == p)[0]:
                                    sel = vcol == v
                                    parts.append(h[sel]); vv.append(np.full(sel.sum(), len(ss))); ss.append(newsub)
                            bs.append(min_mad_shift(np.concatenate(parts), np.concatenate(vv), np.array(ss)))
                        lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
                        rows.append(dict(run=ri, set=X, slot=s, prompt=k, shift=c, lo=lo, hi=hi,
                                         audit_centred=(aud[(k, s)] - a_mean) if (k, s) in aud else np.nan,
                                         audit_stored_centred=(aud_st[(k, s)] - a_mean_st) if (k, s) in aud else np.nan,
                                         n_subjects=len(subs), n_ascans=int(m.sum())))
                    print(ri, X, s, " ".join(f"{r['prompt'][:6]}={r['shift']:+.2f}" for r in rows[-len(ks):]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", a.out)


if __name__ == "__main__":
    main()
