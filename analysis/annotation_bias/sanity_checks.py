"""Storage and geometry sanity checks of the boundary labels, run BEFORE attributing offsets to
annotation bias. Each check targets one deterministic error and its signature:

  storage   dtype, fraction of integer / half-integer / other values (rounding, averaging,
            interpolation), missing-value codes (NaN, 0, negatives, >= H), constant runs at the
            ends of a line (padding / flat extrapolation of ungraded columns)          [rows 7, 8]
  order     fraction of columns where surface k lies deeper than surface k+1 (by > 0.5 px)
            and where they touch: naming / ordering errors, tool artefacts           [rows 3, 11]
  slope     edge - line offset as a function of the signed local surface slope (px per column).
            A lateral (x) index error of s columns gives offset = s * slope (odd in slope);
            slope-dependent blur or convention gives an even term. Fit
            offset = a + s * slope + c * |slope| over slope bins                       [row 4]
  depth     edge - line offset as a function of the row of the line (flat columns only,
            |slope| < 0.25). A resampling / scale error gives a linear trend: b px per 100 rows
                                                                                       [row 6]
  shift     model-free alignment scan: the sharpness (max |gradient| of the edge in the mean
            aligned profile) of the label shifted laterally by s columns (-3..+3, 0.5 steps),
            mirrored left-right, and taken from the neighbouring B-scan (dz = -2..+2). The correct
            alignment gives the sharpest edge.                                     [rows 4, 5]

Interfaces and their edge type follow the report (§1b): rise = dark-to-bright with depth.
Offsets are landmark minus line (+ = edge deeper than the line), px.

Run on a CPU node: python3 sanity_checks.py [--index_correction]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conventions import zscore  # noqa: E402
from conventions_all import DATASETS, GROUPS, INDEX_SHIFT, D, WIN, landmarks  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
# interfaces with an unambiguous edge (inner RPE line, ELM, IS_OS, choroid/sclera left out)
EDGE = {"ILM": "rise", "RNFL/GCL": "fall", "GCL/IPL": "rise", "IPL/INL": "fall", "INL/OPL": "rise",
        "OPL/ONL (OPL_HFL)": "fall", "EZ onset (BMEIS, ISM/ISE, IS/OS)": "rise", "Isfahan ONL-ISOS": "rise",
        "top of an RPE region label (OCTAVE, AROI)": "rise", "BM / outer RPE": "fall"}
SHORT = {g: g.split(" (")[0] for g in EDGE}
SLOPE_EDGES = np.array([-np.inf, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, np.inf])
ROW_BIN = 25
XSHIFTS = np.round(np.arange(-3, 3.01, 0.5), 2)
ZSHIFTS = [-2, -1, 1, 2]
MIN_COLS = 200                     # columns per bin for a landmark
SLOPE_SIGMA = 3.0                  # smoothing (columns) before the slope: labels are often integer
STEEP = 0.25                       # |slope| above which columns enter the lateral shift scan
NROWBIN = 2048 // 25
NBOOT = 300                        # bootstrap over volumes for s and b
HALF = 3                           # per-bin edge search: +-HALF px around the interface's overall edge
C0 = int(np.searchsorted(D, 0))


def prof_sum(img, line, mask=None):
    """Sum and count of intensities at rint(line)+D over valid (and masked) columns."""
    H, W = img.shape
    valid = np.isfinite(line) & (line > 0) & (line < H)
    if mask is not None:
        valid &= mask
    n = int(valid.sum())
    if n == 0:
        return np.zeros(len(D)), 0
    rows = np.rint(line[valid]).astype(int)[None, :] + D[:, None]
    cols = np.nonzero(valid)[0][None, :].repeat(len(D), 0)
    ok = (rows >= 0) & (rows < H)
    vals = np.where(ok, img[np.clip(rows, 0, H - 1), cols], 0.0)
    return vals.sum(1), n            # out-of-image samples count as 0 (z-scored mean ~ 0)


def smooth_slope(line):
    ok = np.isfinite(line)
    if ok.sum() < 5:
        return np.full_like(line, np.nan)
    x = np.arange(len(line))
    filled = np.interp(x, x[ok], line[ok])
    sl = np.gradient(gaussian_filter1d(filled, SLOPE_SIGMA))
    sl[~ok] = np.nan
    return sl


def edge_pos(p, edge, center):
    """Steepest rise / fall of profile p within +-HALF px of `center` (px), sub-px parabola.
    Keeps the per-bin landmark on the same edge as the overall one (no jumps to a neighbour edge)."""
    ps = gaussian_filter1d(p, 0.7)
    g = np.gradient(ps) * (1 if edge == "rise" else -1)
    c = int(np.searchsorted(D, int(round(center))))
    lo, hi = max(1, c - HALF), min(len(D) - 2, c + HALF)
    j = lo + int(np.argmax(g[lo:hi + 1]))
    den = g[j - 1] - 2 * g[j] + g[j + 1]
    off = 0.5 * (g[j - 1] - g[j + 1]) / den if den != 0 else 0.0
    return float(D[j] + np.clip(off, -0.5, 0.5))


def sharpness(p, edge):
    g = np.gradient(p)[C0 - WIN:C0 + WIN + 1]
    return float(g.max() if edge == "rise" else -g.min())


def shift_x(line, s):
    x = np.arange(len(line), dtype=np.float64)
    ok = np.isfinite(line)
    if ok.sum() < 2:
        return np.full_like(line, np.nan)
    out = np.interp(x - s, x[ok], line[ok], left=np.nan, right=np.nan)
    # keep gaps: a shifted column is valid only if its source neighbourhood was valid
    src = np.clip(np.rint(x - s).astype(int), 0, len(line) - 1)
    out[~ok[src]] = np.nan
    return out


def storage_stats(Braw, H):
    v = Braw.astype(np.float64)
    fin = np.isfinite(v)
    valid = fin & (v > 0) & (v < H)
    vv = v[valid]
    frac = vv - np.floor(vv)
    neg = np.unique(v[fin & (v < 0)])
    # constant runs at the line ends (flat padding / extrapolation), per (surface, bscan)
    pad_cols = tot_cols = 0
    for line in v.reshape(-1, v.shape[-1]):
        ok = np.isfinite(line) & (line > 0) & (line < H)
        idx = np.nonzero(ok)[0]
        if len(idx) < 20:
            continue
        seg = line[idx[0]:idx[-1] + 1]
        tot_cols += len(seg)
        for arr in (seg, seg[::-1]):
            r = int(np.argmax(arr != arr[0])) if (arr != arr[0]).any() else len(arr)
            if r >= 10:
                pad_cols += r
    return dict(dtype=str(Braw.dtype), n=int(v.size), nan=int((~fin).sum()), zero=int((v == 0).sum()),
                neg=int((fin & (v < 0)).sum()), neg_values=[float(x) for x in neg[:5]],
                ge_H=int((fin & (v >= H)).sum()), valid=int(valid.sum()),
                frac_int=float(np.mean(frac == 0)) if len(vv) else np.nan,
                frac_half=float(np.mean(frac == 0.5)) if len(vv) else np.nan,
                frac_hist=np.histogram(frac, bins=4, range=(0, 1))[0].tolist(),
                pad_cols=pad_cols, line_cols=tot_cols)


def order_stats(B, H):
    out = []
    for k in range(B.shape[0] - 1):
        a, b = B[k], B[k + 1]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & (a < H) & (b < H)
        n = int(ok.sum())
        out.append(dict(pair=[k, k + 1], n=n, cross=int((a[ok] > b[ok] + 0.5).sum()),
                        touch=int((np.abs(a[ok] - b[ok]) <= 0.5).sum())))
    return out


def slope_fit(S, N, SS, edge, L0):
    ok = N >= MIN_COLS
    if ok.sum() < 4:
        return {}
    xs = SS[ok] / N[ok]
    ys = np.array([edge_pos(p / n, edge, L0) for p, n in zip(S[ok], N[ok])])
    c = fit(xs, ys, N[ok], [np.ones_like(xs), xs, np.abs(xs)])
    return dict(bins=xs.round(3).tolist(), offset=ys.round(2).tolist(), n=N[ok].astype(int).tolist(),
                a=float(c[0]), s_cols=float(c[1]), c_abs=float(c[2]))


def depth_fit(R, N, RS, edge, L0):
    ok = N >= MIN_COLS
    if ok.sum() < 3:
        return {}
    xr = RS[ok] / N[ok]
    yr = np.array([edge_pos(p / n, edge, L0) for p, n in zip(R[ok], N[ok])])
    c = fit(xr, yr, N[ok], [np.ones_like(xr), xr])
    return dict(rows=xr.round(1).tolist(), offset=yr.round(2).tolist(), n=N[ok].astype(int).tolist(),
                b_per100=float(c[1] * 100), row_range=[float(xr.min()), float(xr.max())])


def fit(x, y, w, cols):
    X = np.column_stack(cols)
    W = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)
    return coef


def run(index_correction, n_bscans=10, seed=0):
    rng = np.random.default_rng(seed)
    results = {}
    for key, spec in DATASETS.items():
        bfile = spec.get("bfile", "boundaries.npy")
        dirs = [p.rsplit("/", 1)[0] for p in sorted(glob.glob(spec["pat"] + bfile))]
        if not dirs:
            continue
        dirs = [dirs[i] for i in rng.choice(len(dirs), size=min(spec["nmax"], len(dirs)), replace=False)]
        grps = [g for g in EDGE if key in GROUPS[g]]
        st_all, ord_all = [], None
        nsb = len(SLOPE_EDGES) - 1
        # slope / row accumulators per volume (for the bootstrap), the rest pooled
        acc = {g: dict(slope=[], slope_n=[], slope_s=[], row=[], row_n=[], row_s=[],
                       x=np.zeros((len(XSHIFTS), len(D))), x_n=np.zeros(len(XSHIFTS)),
                       mirror=np.zeros(len(D)), mirror_n=0,
                       z={dz: [np.zeros(len(D)), 0] for dz in [0] + ZSHIFTS}) for g in grps}
        for d in dirs:
            try:
                import SimpleITK as sitk
                vol = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(d, "data.nii.gz"))).astype(np.float32)
                Braw = np.load(os.path.join(d, bfile))
            except Exception as e:  # noqa
                print("skip", d, e, flush=True)
                continue
            nb, H, W = vol.shape
            if Braw.shape[1:] != (nb, W):
                print("skip", d, "shape", Braw.shape, vol.shape, flush=True)
                continue
            st_all.append(storage_stats(Braw, H))
            B = Braw.astype(np.float64)
            B = np.where(np.isfinite(B) & (B > 0), B, np.nan) + (INDEX_SHIFT.get(key, 0) if index_correction else 0)
            o = order_stats(B, H)
            ord_all = o if ord_all is None else [dict(a, n=a["n"] + b["n"], cross=a["cross"] + b["cross"],
                                                      touch=a["touch"] + b["touch"]) for a, b in zip(ord_all, o)]
            good = np.nonzero(np.isfinite(B).mean(axis=2).max(axis=0) > 0.6)[0]
            if len(good) == 0:
                continue
            for g in grps:
                a = acc[g]
                a["slope"].append(np.zeros((nsb, len(D))))
                a["slope_n"].append(np.zeros(nsb))
                a["slope_s"].append(np.zeros(nsb))
                a["row"].append(np.zeros((NROWBIN, len(D))))
                a["row_n"].append(np.zeros(NROWBIN))
                a["row_s"].append(np.zeros(NROWBIN))
            for i in rng.choice(good, size=min(n_bscans, len(good)), replace=False):
                img = zscore(vol[i])
                for g in grps:
                    k = GROUPS[g][key]
                    if k >= B.shape[0]:
                        continue
                    line = B[k, i]
                    if np.isfinite(line).mean() < 0.5:
                        continue
                    a = acc[g]
                    slope = smooth_slope(line)
                    sb = np.digitize(slope, SLOPE_EDGES) - 1
                    for b in range(len(SLOPE_EDGES) - 1):
                        m = (sb == b) & np.isfinite(slope)
                        s, n = prof_sum(img, line, m)
                        a["slope"][-1][b] += s
                        a["slope_n"][-1][b] += n
                        a["slope_s"][-1][b] += np.nansum(slope[m & np.isfinite(line)])
                    flat = np.isfinite(slope) & (np.abs(slope) < STEEP)
                    rb = np.where(np.isfinite(line), line // ROW_BIN, -1).astype(int)
                    for rr in np.unique(rb[flat & (rb >= 0)]):
                        m = flat & (rb == rr)
                        s, n = prof_sum(img, line, m)
                        a["row"][-1][rr] += s
                        a["row_n"][-1][rr] += n
                        a["row_s"][-1][rr] += float(np.nansum(line[m]))
                    steep = np.isfinite(slope) & (np.abs(slope) >= STEEP)
                    for j, sx in enumerate(XSHIFTS):
                        s, n = prof_sum(img, shift_x(line, sx), steep)
                        a["x"][j] += s
                        a["x_n"][j] += n
                    s, n = prof_sum(img, line[::-1])
                    a["mirror"] += s
                    a["mirror_n"] += n
                    if nb >= 5:
                        for dz in [0] + ZSHIFTS:
                            if 0 <= i + dz < nb:
                                s, n = prof_sum(img, B[k, i + dz])
                                a["z"][dz][0] += s
                                a["z"][dz][1] += n
        if not st_all:
            continue
        r = dict(volumes=len(st_all))
        st = dict(dtype=sorted({s["dtype"] for s in st_all}),
                  **{f: int(sum(s[f] for s in st_all)) for f in ("n", "nan", "zero", "neg", "ge_H", "valid",
                                                                 "pad_cols", "line_cols")})
        st["neg_values"] = sorted({x for s in st_all for x in s["neg_values"]})[:5]
        hv = np.sum([s["frac_hist"] for s in st_all], 0)
        st["frac_hist"] = (hv / max(hv.sum(), 1)).round(3).tolist()
        wts = np.array([s["valid"] for s in st_all], float)
        st["frac_int"] = float(np.average([s["frac_int"] for s in st_all], weights=wts)) if wts.sum() else np.nan
        st["frac_half"] = float(np.average([s["frac_half"] for s in st_all], weights=wts)) if wts.sum() else np.nan
        r["storage"] = st
        r["order"] = ord_all
        r["interfaces"] = {}
        for g in grps:
            a, edge = acc[g], EDGE[g]
            out = {}
            if not a["slope"]:
                continue
            S, SN, SS = (np.array(a[f]) for f in ("slope", "slope_n", "slope_s"))
            R, RN, RS = (np.array(a[f]) for f in ("row", "row_n", "row_s"))
            if SN.sum() == 0:
                continue
            all_prof = S.sum((0, 1)) / SN.sum()
            L0 = landmarks(all_prof)[edge]
            out["edge_all"] = L0
            sf = slope_fit(S.sum(0), SN.sum(0), SS.sum(0), edge, L0)
            df = depth_fit(R.sum(0), RN.sum(0), RS.sum(0), edge, L0)
            nv = len(S)
            boot_s, boot_b = [], []
            brng = np.random.default_rng(1)
            for _ in range(NBOOT if nv >= 5 else 0):
                ix = brng.integers(0, nv, nv)
                if sf:
                    boot_s.append(slope_fit(S[ix].sum(0), SN[ix].sum(0), SS[ix].sum(0), edge, L0).get("s_cols", np.nan))
                if df:
                    boot_b.append(depth_fit(R[ix].sum(0), RN[ix].sum(0), RS[ix].sum(0), edge, L0).get("b_per100", np.nan))
            ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if len(v) else [np.nan, np.nan]  # noqa
            if sf:
                out["slope"] = dict(sf, s_ci=ci(boot_s))
            if df:
                out["depth"] = dict(df, b_ci=ci(boot_b))
            if a["x_n"].min() > 0:
                sh = np.array([sharpness(a["x"][j] / a["x_n"][j], edge) for j in range(len(XSHIFTS))])
                j = int(sh.argmax())
                best = float(XSHIFTS[j])
                if 0 < j < len(sh) - 1:                         # parabolic refinement
                    den = sh[j - 1] - 2 * sh[j] + sh[j + 1]
                    if den != 0:
                        best += 0.5 * (sh[j - 1] - sh[j + 1]) / den * (XSHIFTS[1] - XSHIFTS[0])
                s0 = sh[XSHIFTS.tolist().index(0.0)]
                out["xshift"] = dict(shifts=XSHIFTS.tolist(), sharp=sh.round(4).tolist(), best=best,
                                     gain_pct=float((sh.max() / s0 - 1) * 100))
            if a["mirror_n"]:
                out["mirror_ratio"] = float(sharpness(a["mirror"] / a["mirror_n"], edge) / sharpness(all_prof, edge))
            if a["z"][0][1] and all(a["z"][dz][1] for dz in ZSHIFTS):
                zs = {dz: sharpness(a["z"][dz][0] / a["z"][dz][1], edge) / sharpness(a["z"][0][0] / a["z"][0][1], edge)
                      for dz in ZSHIFTS}
                out["zshift_ratio"] = {str(k): float(v) for k, v in zs.items()}
            r["interfaces"][g] = out
        results[key] = r
        print(key, "done", r["volumes"], "volumes", flush=True)
    return results


def table(results, tag):
    L = [f"Storage and geometry sanity checks{' (index-corrected)' if 'index' in tag else ''}. "
         "Offsets: edge - line, px (+ = edge deeper).", ""]
    L.append("## Storage / missing values (rows 7, 8)")
    L.append("dataset | vols | dtype | int% | .5% | frac hist [0-.25,.25-.5,.5-.75,.75-1] | NaN% | 0% | neg% (values) | >=H% | flat-end cols%")
    for k, r in results.items():
        s = r["storage"]
        p = lambda x: 100 * x / max(s["n"], 1)  # noqa
        L.append(f"{DATASETS[k]['label']} | {r['volumes']} | {','.join(s['dtype'])} | {100 * s['frac_int']:.1f} | "
                 f"{100 * s['frac_half']:.1f} | {s['frac_hist']} | {p(s['nan']):.1f} | {p(s['zero']):.1f} | "
                 f"{p(s['neg']):.1f} {s['neg_values']} | {p(s['ge_H']):.2f} | "
                 f"{100 * s['pad_cols'] / max(s['line_cols'], 1):.1f}")
    L += ["", "## Surface order (rows 3, 11): pairs with crossings > 0.1% or touching > 5% of columns"]
    for k, r in results.items():
        bad = [f"{o['pair'][0]}>{o['pair'][1]}: cross {100 * o['cross'] / o['n']:.2f}% touch {100 * o['touch'] / o['n']:.1f}%"
               for o in r["order"] or [] if o["n"] and (o["cross"] / o["n"] > 0.001 or o["touch"] / o["n"] > 0.05)]
        L.append(f"{DATASETS[k]['label']} | " + ("; ".join(bad) if bad else "ok"))
    L += ["", "## Slope (row 4): offset = a + s*slope + c*|slope|; s = lateral index error in columns",
          "## Depth (row 6): flat columns, b = trend in px per 100 rows",
          "## Shift scan (rows 4, 5): best lateral shift by edge sharpness on steep columns (gain vs 0); mirror and dz = +-1 sharpness / unshifted",
          "dataset | interface | edge | a | s (cols) [95% CI] | c | b /100 rows [95% CI] (row range) | best x-shift (gain%) | mirror | dz-1 / dz+1"]
    for k, r in results.items():
        for g, o in r["interfaces"].items():
            sl, dp, xs = o.get("slope", {}), o.get("depth", {}), o.get("xshift", {})
            z = o.get("zshift_ratio", {})
            L.append(f"{DATASETS[k]['label']} | {SHORT[g]} | {o.get('edge_all', np.nan):+.2f} | {sl.get('a', np.nan):+.2f} | {sl.get('s_cols', np.nan):+.2f} [{', '.join(f'{x:+.2f}' for x in sl.get('s_ci', []))}] | "
                     f"{sl.get('c_abs', np.nan):+.2f} | {dp.get('b_per100', np.nan):+.2f} [{', '.join(f'{x:+.2f}' for x in dp.get('b_ci', []))}] "
                     f"({', '.join(f'{x:.0f}' for x in dp.get('row_range', []))}) | "
                     f"{xs.get('best', np.nan):+.2f} ({xs.get('gain_pct', np.nan):.1f}) | {o.get('mirror_ratio', np.nan):.2f} | "
                     f"{z.get('-1', np.nan):.2f} / {z.get('1', np.nan):.2f}")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_correction", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="dataset keys (default: all)")
    args = ap.parse_args()
    if args.only:
        for k in list(DATASETS):
            if k not in args.only:
                DATASETS.pop(k)
    tag = "_indexcorrected" if args.index_correction else ""
    res = run(args.index_correction)
    txt = table(res, tag)
    print(txt)
    with open(os.path.join(OUT, f"sanity_checks{tag}.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, f"sanity_checks{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
