"""Morphometry of the annotated boundary lines: how smooth they are, and which tool fingerprint they carry.

The bias measurement (conventions_all.py) gives WHERE a line sits (up/down: edge - line; left/right: lateral shift).
This script measures the SHAPE of the line along the B-scan, which depends on how it was made:
  * clicked points + interpolation (HEGTian linear, HCMS cubic B-spline, Chiu piecewise cubic, OCT5k polyline);
  * graph search / graph cut with a smoothness constraint, corrected by hand (OCTA500, DOCTR: Iowa
    OCTExplorer; A2A: DOCTRAP), or not corrected at all (algorithm references below);
  * freehand (Isfahan manual, AROI GIMP drawings), live-wire (Isfahan semi-auto), region painting
    (OCTAVE, AROI masks, GOALS masks), device software (KIEL).

Per line (one surface in one B-scan; longest run of valid columns >= MIN_COLS) the script measures:
  steps      first differences dy. Two frames, because the voxels are anisotropic and differ per device:
             tool grid (px per column; what a graph-search constraint or a click tool acts on):
               share of zero steps, share |dy| >= 2 px, 99.9th pct |dy|;
             physical (um per um = dy * dz / dx; anatomy): 99.9th pct |slope|, share |slope| >= STEEP.
             A graph-search smoothness constraint caps |dy|; freehand and painting do not.
  rough_um   RMS of the line minus its smoothed self (cubic Savitzky-Golay over SG_UM laterally), um axially.
             rough_floor_um = the same for the smoothed line re-quantized to the set's storage quantum,
             i.e. what rounding alone would give. excess = sqrt(rough^2 - floor^2).
  rev_mm     reversals per mm: sign changes between successive non-zero steps after quantizing every
             line to a common Q_UM (monotone re-quantization cannot add reversals). Lines that follow
             speckle zig-zag; drawn or interpolated curves reverse only at true extrema.
  poly       float-stored lines only: concentration of the k-th difference (k = 2, 3, 4), the share of
             sum |d^k y| in the top 10 % of columns. Linear interpolation between clicks -> k=2 near 1;
             cubic (B-)spline -> k=4 near 1 (if above float32 noise). Spikes of d2 give clicks per mm.
  edge       per-column image edge (steepest rise/fall within +-EW px of the smoothed line, shifted by
             the line's own mean edge offset); window, offset range and image smoothing are set in um so
             that devices with different voxel sizes are treated alike. Fine detail = signal - its Savitzky-Golay smooth.
             edge_r = corr(line detail, edge detail); edge_gain = regression slope of line detail on
             edge detail (1 = follows every edge wiggle, 0 = ignores them; attenuated by edge noise).
  sharp      edge strength of the aligned mean gradient profile with the line, divided by the same with
             its smoothed version: > 1 = the line's fine detail is image-driven, < 1 = it is noise.
  psd        power spectral density of the detrended line (um^2 mm) on a log frequency grid (cycles/mm),
             plus that of the rounding residual (floor).

Extra sets loaded from the raw sources (the *_sitk copies lose precision):
  HEG_O1/HEG_O2  HEGTian Observer1/2, float (HEGTian_sitk/boundaries.npy = round((Obs1+Obs2)/2)!)
  HEG_AUTO       OCTRIMA3D automatic segmentation shipped with HEGTian (graph based, no correction)
  CHIU_AUTO      Chiu2015 automaticLayersDME (DOCTRAP graph search, no correction), same B-scans as grader 1

Run on a CPU node: python3 line_morphometry.py   -> line_morphometry.{json,txt}, line_morphometry_*.png
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conventions import TMP, zscore  # noqa: E402
from conventions_all import DATASETS as _DS, GROUPS  # noqa: E402
from sanity_checks import EDGE, SHORT  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
# OCTA500 3mm and 6mm are separate annotation sets (the 3mm lines sit ~3 px closer to the edges,
# octa500_fov_check.txt); the bias measurement lists 6mm only, so 3mm is added here.
DATASETS = {}
for _k, _v in _DS.items():
    DATASETS[_k] = dict(_v, label="OCTA500 6mm (RTVue)") if _k == "OCTA500" else _v
    if _k == "OCTA500":
        DATASETS["OCTA500_3mm"] = dict(pat=TMP + "/OCTA500_sitk/3mm/*/", nmax=30, label="OCTA500 3mm (RTVue)")
LIKE = {"OCTA500_3mm": "OCTA500"}            # surface indices as in GROUPS
N_BSCANS = 6
MIN_COLS = 100
SIG_UM = 30.0                 # lateral scale separating "fine detail" from shape (sets the edge cut)
SG_UM = 4 * SIG_UM            # Savitzky-Golay window (cubic) that defines the smooth line
Q_UM = 3.87                   # common axial quantum for the reversal count
KNOT_TOL = 1e-3               # px, minimum |d2 y| of a knot (float32 storage noise is ~1e-4)
EW_UM = 12.0                  # per-column edge search half-window (um axial; 3 px on Spectralis)
D_UM = 31.0                   # range for the line's own edge offset (um axial; 8 px on Spectralis)
SMOOTH_UM = (3.9, 8.0)        # image smoothing before the gradient, (axial, lateral) um
STEEP = 1.0                   # physical slope (um/um, 45 deg) above which a step counts as a jump
N_BOOT = 1000
FB = np.logspace(np.log10(0.3), np.log10(90), 36)       # PSD frequency bin edges, cycles/mm
FC = np.sqrt(FB[1:] * FB[:-1])

# lateral um/px where the header is missing or wrong
LATERAL_OVERRIDE = {"HEG": 11.0, "OCTAVE_T": 11.0, "GOALS": 6000.0 / 1100}   # GOALS: assumed, not known
RAW_SETS = {
    "HEG_O1":   dict(label="HEGTian obs. 1 (raw float)", src="heg", var="Observer1", like="HEG"),
    "HEG_O2":   dict(label="HEGTian obs. 2 (raw float)", src="heg", var="Observer2", like="HEG"),
    "HEG_AUTO": dict(label="HEGTian OCTRIMA3D (auto)", src="heg", var="OCTRIMA3D", like="HEG"),
    "CHIU_AUTO": dict(label="Chiu2015 DOCTRAP auto", src="chiu", var="automaticLayersDME", like="Chiu1"),
}
SKIP = {"DOCTR_S4", "AROI"}             # duplicates of DOCTR_S / of AROI_L-derived masks
FAMILY = {  # tool family (artifact table "How each dataset was annotated")
    "graph search, corrected": ["OCTA500", "OCTA500_3mm", "DOCTR_S", "DOCTR_H", "A2A"],
    "graph search, uncorrected": ["HEG_AUTO", "CHIU_AUTO"],
    "clicks + interpolation": ["HEG_O1", "HEG_O2", "HEG", "Chiu1", "Chiu2", "HCMS", "OCT5k_1", "OCT5k_2", "OCT5k_3"],
    "freehand": ["ISF_M", "AROI_L"],
    "live-wire": ["ISF_S"],
    "region painting / masks": ["OCTAVE", "OCTAVE_T", "AROI_gt", "AROI_inter", "AROI_intra", "GOALS"],
    "device software": ["KIEL"],
}
FAM_OF = {k: f for f, ks in FAMILY.items() for k in ks}
FAM_COLOR = {"graph search, corrected": "#2b5fae", "graph search, uncorrected": "#13305e",
             "clicks + interpolation": "#c2410c", "freehand": "#7c3aed", "live-wire": "#0f766e",
             "region painting / masks": "#a16207", "device software": "#6b7280"}


def um(x):
    return x * 1000 if x < 0.1 else x


# ---------------------------------------------------------------------------------------------- loading
def iter_sitk(key, rng):
    import SimpleITK as sitk
    cfg = DATASETS[key]
    dirs = sorted(glob.glob(cfg["pat"]))
    dirs = [dirs[i] for i in sorted(rng.choice(len(dirs), size=min(cfg["nmax"], len(dirs)), replace=False))]
    for d in dirs:
        try:
            im = sitk.ReadImage(os.path.join(d, "data.nii.gz"))
            vol = sitk.GetArrayFromImage(im).astype(np.float32)
            B = np.load(os.path.join(d, cfg.get("bfile", "boundaries.npy"))).astype(np.float64)
        except Exception as e:  # noqa
            print("skip", d, e, flush=True)
            continue
        sp = im.GetSpacing()
        dz = cfg.get("axial_um") or um(sp[1])
        dx = LATERAL_OVERRIDE.get(key) or um(sp[0])
        if B.shape[1:] != (vol.shape[0], vol.shape[2]):
            print("skip", d, "shape", B.shape, vol.shape, flush=True)
            continue
        yield d, vol, B, dz, dx


def iter_raw(key, rng):
    import scipy.io as sio
    cfg = RAW_SETS[key]
    if cfg["src"] == "heg":
        files = sorted(glob.glob(TMP + "/HEGTian2015PlosOne/Subject*.mat"))
        for f in files:
            m = sio.loadmat(f)
            vol = np.transpose(m["volumedata"], (2, 0, 1)).astype(np.float32)      # (nb, H, W)
            B = np.transpose(m[cfg["var"]], (2, 1, 0)).astype(np.float64)          # (8, nb, W)
            yield f, vol, B, 3.87, 11.0
    else:
        files = sorted(glob.glob(TMP + "/2015_BOE_Chiu/Subject_*.mat"))
        for f in files:
            m = sio.loadmat(f)
            vol = np.transpose(m["images"], (2, 0, 1)).astype(np.float32)
            B = np.transpose(m[cfg["var"]], (0, 2, 1)).astype(np.float64)          # (8, 768, 61) -> (8, 61, 768)
            man = np.transpose(m["manualLayers1"], (0, 2, 1)).astype(np.float64)
            B = np.where(np.isfinite(man), B, np.nan)                               # graded B-scans/columns only
            yield f, vol, B, 3.87, 11.07


# ---------------------------------------------------------------------------------------------- per line
def quantize(y, q):
    return np.round(y / q) * q if q > 0 else y


def longest_run(ok):
    best, start, s = (0, 0), None, 0
    for i, v in enumerate(np.r_[ok, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def smooth(y, dx):
    """Cubic Savitzky-Golay over SG_UM laterally: removes fine detail but, unlike a Gaussian, keeps
    curvature (a Gaussian pulls a curved line toward its chord, which would count anatomy as roughness)."""
    w = max(7, int(round(SG_UM / dx)) | 1)
    return savgol_filter(y, w, 3, mode="interp")


def rough(y, dx, cut):
    r = y - smooth(y, dx)
    return float(np.sqrt(np.mean(r[cut:len(r) - cut] ** 2)))


def psd(y_um, dx_mm):
    n = len(y_um)
    x = np.arange(n)
    y = y_um - np.polyval(np.polyfit(x, y_um, 1), x)
    w = np.hanning(n)
    P = np.abs(np.fft.rfft(w * y)) ** 2 * dx_mm / np.sum(w ** 2)
    f = np.fft.rfftfreq(n, d=dx_mm)
    out = np.full(len(FC), np.nan)
    b = np.digitize(f, FB) - 1
    for j in range(len(FC)):
        m = b == j
        if m.any() and f[m].min() > 1.5 / (n * dx_mm):       # skip the lowest, window-dominated bins
            out[j] = P[m].mean()
    return out


def poly_fingerprint(y, dx):
    """Concentration of the k-th difference: share of sum |d^k y| carried by the top 10 % of columns.
    A piecewise polynomial of degree k-1 has d^k y = 0 between its knots, so its mass sits in a few
    spikes (-> ~1); a smooth curve or a noisy line spreads it (~0.1-0.4). Knots per mm = spikes of the
    k = 2 difference (> 5x its median and > KNOT_TOL), reported where the concentration is >= 0.8."""
    share, knots_mm = {}, np.nan
    for k in (2, 3, 4):
        a = np.abs(np.diff(y, k))
        tot = a.sum()
        if tot <= 0:
            share[k] = np.nan
            continue
        top = np.sort(a)[::-1][:max(1, int(np.ceil(0.1 * len(a))))]
        share[k] = float(top.sum() / tot)
    a2 = np.abs(np.diff(y, 2))
    if share.get(2, 0) >= 0.8:
        spk = a2 > max(5 * np.median(a2), KNOT_TOL)
        starts = np.nonzero(spk & ~np.r_[False, spk[:-1]])[0]
        knots_mm = len(starts) / ((len(y) - 1) * dx / 1000)
    return share, None, knots_mm


def edge_measures(sG, y, ysm, dx, cut, dz):
    """sG: signed vertical gradient of the smoothed B-scan (edge type positive), y: line rows (run), cols."""
    H = sG.shape[0]
    cols = np.arange(len(y))
    dr = int(round(D_UM / dz))
    D = np.arange(-dr, dr + 1)
    EW = max(2, int(round(EW_UM / dz)))

    def strength(line):
        r = np.rint(line).astype(int)[None, :] + D[:, None]
        ok = (r >= 0) & (r < H)
        v = np.where(ok, sG[np.clip(r, 0, H - 1), cols[None, :].repeat(len(D), 0)], np.nan)
        return np.nanmean(v, axis=1)

    p = strength(y)
    off = int(D[np.nanargmax(p)])
    p0 = strength(ysm)
    sharp = float(np.nanmax(p) / np.nanmax(p0)) if np.nanmax(p0) > 0 else np.nan
    c0 = np.rint(ysm).astype(int) + off
    R = c0[None, :] + np.arange(-EW, EW + 1)[:, None]
    ok = (R >= 1) & (R < H - 1)
    v = np.where(ok, sG[np.clip(R, 0, H - 1), cols[None, :].repeat(2 * EW + 1, 0)], -np.inf)
    j = np.argmax(v, axis=0)
    e = (c0 + j - EW).astype(float)
    inner = (j > 0) & (j < 2 * EW)
    ci = cols[inner]
    y0, y1, y2 = sG[e[inner].astype(int) - 1, ci], sG[e[inner].astype(int), ci], sG[e[inner].astype(int) + 1, ci]
    den = y0 - 2 * y1 + y2
    e[inner] += np.clip(np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1), 0), -0.5, 0.5)
    e[~ok.all(0)] = np.nan
    if np.isnan(e).mean() > 0.2:
        return dict(sharp=sharp)
    e = np.interp(cols, cols[np.isfinite(e)], e[np.isfinite(e)])
    ed = (e - smooth(e, dx))[cut:len(e) - cut]
    yd = (y - ysm)[cut:len(y) - cut]
    ve = np.var(ed)
    r = float(np.corrcoef(yd, ed)[0, 1]) if np.std(yd) > 0 and ve > 0 else np.nan
    gain = float(np.cov(yd, ed)[0, 1] / ve) if ve > 0 else np.nan
    return dict(sharp=sharp, edge_r=r, edge_gain=gain, edge_off=off)


def measure_line(line, img_sG, dz, dx, q):
    ok = np.isfinite(line) & (line > 0) & (line < img_sG.shape[0])
    a, b = longest_run(ok)
    if b - a < MIN_COLS:
        return None
    y = line[a:b]
    sG = img_sG[:, a:b]
    sc = SIG_UM / dx
    cut = int(np.ceil(3 * sc))
    if len(y) - 2 * cut < 30:
        return None
    ysm = smooth(y, dx)
    dy = np.diff(y)
    len_mm = (len(y) - 1) * dx / 1000
    rgh = rough(y, dx, cut) * dz
    flo = rough(quantize(ysm, q), dx, cut) * dz if q > 0 else 0.0
    yq = quantize(y * dz, Q_UM)
    st = np.diff(yq)
    nz = np.sign(st[st != 0])
    rev = int(np.sum(nz[1:] != nz[:-1]))
    r = dict(n_cols=int(len(y)), len_mm=len_mm,
             zero_step=float(np.mean(np.abs(dy) < 1e-6)), jump2=float(np.mean(np.abs(dy) >= 2 - 1e-6)),
             p999_step=float(np.percentile(np.abs(dy), 99.9)), max_step=float(np.abs(dy).max()),
             p999_slope=float(np.percentile(np.abs(dy), 99.9) * dz / dx),
             steep=float(np.mean(np.abs(dy) * dz / dx >= STEEP)),
             rough_um=rgh, rough_floor_um=flo, rough_excess_um=float(np.sqrt(max(rgh ** 2 - flo ** 2, 0))),
             rev_mm=rev / len_mm)
    if q == 0:
        share, k, kn = poly_fingerprint(y, dx)
        r.update(poly2=share[2], poly3=share[3], poly4=share[4], knots_mm=kn)
    r.update(edge_measures(sG, y, ysm, dx, cut, dz))
    r["psd"] = psd(y * dz, dx / 1000)
    r["psd_floor"] = psd(quantize(ysm, q) * dz - ysm * dz, dx / 1000) if q > 0 else np.full(len(FC), np.nan)
    return r


def storage_quantum(B, key):
    v = B[np.isfinite(B) & (B > 0)]
    if key.startswith("OCT5k"):
        return 496 / 512                     # integer CSV rows rescaled 512 -> 496 by the converter
    return 1.0 if np.mean(v == np.round(v)) > 0.99 else 0.0


# ---------------------------------------------------------------------------------------------- driver
def run_set(key, rng):
    raw = key in RAW_SETS
    like = like_of(key)
    grps = [g for g in EDGE if like in GROUPS[g]]
    it = iter_raw(key, rng) if raw else iter_sitk(key, rng)
    rows, examples = [], {}
    q = None
    for vi, (d, vol, B, dz, dx) in enumerate(it):
        B = np.where(np.isfinite(B) & (B > 0), B, np.nan)
        if q is None:
            q = storage_quantum(B, key)
        good = np.nonzero(np.isfinite(B).mean(axis=2).max(axis=0) > 0.6)[0]
        if len(good) == 0:
            continue
        for i in rng.choice(good, size=min(N_BSCANS, len(good)), replace=False):
            img = gaussian_filter(zscore(vol[i]), (SMOOTH_UM[0] / dz, SMOOTH_UM[1] / dx))
            G = np.gradient(img, axis=0)
            for g in grps:
                k = GROUPS[g][like]
                if k >= B.shape[0]:
                    continue
                sG = G if EDGE[g] == "rise" else -G
                try:
                    r = measure_line(B[k, i], sG, dz, dx, q)
                except Exception as e:  # noqa
                    print("line fail", key, d, i, g, e, flush=True)
                    r = None
                if r is None:
                    continue
                r.update(grp=g, vol=vi, bscan=int(i), dz=dz, dx=dx)
                rows.append(r)
                if g == "ILM" and "ILM" not in examples:
                    examples["ILM"] = dict(img=zscore(vol[i]), line=B[k, i].copy(), dz=dz, dx=dx)
                if g == "BM / outer RPE" and "BM" not in examples:
                    examples["BM"] = dict(img=zscore(vol[i]), line=B[k, i].copy(), dz=dz, dx=dx)
    print(key, "lines", len(rows), "quantum", q, flush=True)
    return rows, q, examples


SCALARS = ["zero_step", "jump2", "p999_step", "p999_slope", "steep", "rough_um", "rough_floor_um", "rough_excess_um", "rev_mm",
           "poly2", "poly3", "poly4", "knots_mm", "edge_r", "edge_gain", "sharp"]


def summarize(rows, rng):
    out = {}
    for f in SCALARS:
        x = np.array([r.get(f, np.nan) for r in rows], float)
        vol = np.array([r["vol"] for r in rows])
        m = np.isfinite(x)
        if m.sum() < 3:
            continue
        x, vol = x[m], vol[m]
        uv, inv = np.unique(vol, return_inverse=True)
        groups = [x[inv == j] for j in range(len(uv))]
        meds = [np.median(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
                for _ in range(N_BOOT)]
        out[f] = dict(median=float(np.median(x)), ci=[float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
                      q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)), n=int(m.sum()), n_vol=len(uv))
    P = np.array([r["psd"] for r in rows])
    PF = np.array([r["psd_floor"] for r in rows])
    with np.errstate(all="ignore"):
        out["psd"] = np.exp(np.nanmean(np.log(P), 0)).tolist()
        out["psd_floor"] = np.exp(np.nanmean(np.log(PF), 0)).tolist() if np.isfinite(PF).any() else None
    return out


def like_of(key):
    return RAW_SETS[key]["like"] if key in RAW_SETS else LIKE.get(key, key)


def label(key):
    return RAW_SETS[key]["label"] if key in RAW_SETS else DATASETS[key]["label"]


def main():
    keys = [k for k in DATASETS if k not in SKIP] + list(RAW_SETS)
    res, ex_all = {}, {}
    for key in keys:
        rng = np.random.default_rng(0)
        rows, q, ex = run_set(key, rng)
        if not rows:
            continue
        ex_all[key] = ex
        brng = np.random.default_rng(1)
        r = dict(label=label(key), family=FAM_OF.get(key, "?"), quantum_px=q,
                 dz=rows[0]["dz"], dx=rows[0]["dx"], all=summarize(rows, brng), surfaces={})
        for g in EDGE:
            rg = [x for x in rows if x["grp"] == g]
            if len(rg) >= 5:
                r["surfaces"][SHORT[g]] = summarize(rg, brng)
        res[key] = r
    json.dump(dict(fc=FC.tolist(), sig_um=SIG_UM, q_um=Q_UM, data=res), open(os.path.join(OUT, "line_morphometry.json"), "w"))
    write_txt(res)
    plot_fingerprint(res)
    plot_psd(res)
    plot_closeups(ex_all, res)


def fmt(s, f, p=2):
    if f not in s:
        return "–"
    v = s[f]
    return f"{v['median']:.{p}f} [{v['ci'][0]:.{p}f}, {v['ci'][1]:.{p}f}]"


def write_txt(res):
    L = [f"Line morphometry (all surfaces with an edge, pooled). Median [95% CI, cluster bootstrap over volumes]. "
         f"Fine detail = line - cubic Savitzky-Golay ({SG_UM:.0f} um lateral window). Reversals after quantizing to {Q_UM} um.", ""]
    L.append("dataset | family | quantum px | dz/dx um | zero-step % | |dy|>=2 px % | p99.9 |dy| px | p99.9 slope um/um | "
             "slope>=1 % | rough um | floor um | "
             "excess um | reversals/mm | edge r | edge gain | sharpness ratio")
    for k, r in res.items():
        a = r["all"]
        g = lambda f, p=2, s=1: f"{a[f]['median'] * s:.{p}f}" if f in a else "–"  # noqa
        L.append(f"{r['label']} | {r['family']} | {r['quantum_px']:.2f} | {r['dz']:.2f}/{r['dx']:.1f} | {g('zero_step', 0, 100)} | "
                 f"{g('jump2', 1, 100)} | {g('p999_step', 1)} | {g('p999_slope', 2)} | {g('steep', 2, 100)} | {fmt(a, 'rough_um')} | {g('rough_floor_um')} | "
                 f"{fmt(a, 'rough_excess_um')} | {fmt(a, 'rev_mm', 1)} | {fmt(a, 'edge_r')} | {fmt(a, 'edge_gain')} | "
                 f"{fmt(a, 'sharp', 3)}")
    L += ["", "Interpolation fingerprint (float-stored lines only): share of sum |d^k y| in the top 10% of columns; knots/mm",
          "dataset | k=2 | k=3 | k=4 | knots per mm (where k=2 share >= 0.8)"]
    for k, r in res.items():
        a = r["all"]
        if "poly2" in a:
            L.append(f"{r['label']} | {a['poly2']['median']:.2f} | {a['poly3']['median']:.2f} | {a['poly4']['median']:.2f} | "
                     f"{fmt(a, 'knots_mm', 1)}")
    L += ["", "Per surface: rough excess um / reversals per mm / edge gain / sharpness ratio"]
    for k, r in res.items():
        parts = []
        for s, a in r["surfaces"].items():
            g = lambda f, p: f"{a[f]['median']:.{p}f}" if f in a else "–"  # noqa
            parts.append(f"{s}: {g('rough_excess_um', 2)}/{g('rev_mm', 1)}/{g('edge_gain', 2)}/{g('sharp', 3)}")
        L.append(f"{r['label']} | " + " ; ".join(parts))
    open(os.path.join(OUT, "line_morphometry.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def plot_fingerprint(res):
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, (xf, yf, xl, yl) in zip(axs, [("edge_gain", "rev_mm", "edge gain (line detail vs image edge detail)", "reversals per mm"),
                                          ("sharp", "rough_excess_um", "edge sharpness: line / its smoothed self",
                                           "fine roughness above rounding floor (um)")]):
        for k, r in res.items():
            a = r["all"]
            if xf not in a or yf not in a:
                continue
            c = FAM_COLOR.get(r["family"], "k")
            x, y = a[xf], a[yf]
            ax.errorbar(x["median"], y["median"], xerr=[[x["median"] - x["ci"][0]], [x["ci"][1] - x["median"]]],
                        yerr=[[y["median"] - y["ci"][0]], [y["ci"][1] - y["median"]]], fmt="o", color=c, ms=6, lw=1)
            ax.annotate(r["label"].replace(" (", "\n("), (x["median"], y["median"]), fontsize=6.5, color=c,
                        xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=.3)
    axs[1].axvline(1, color="k", lw=.8, ls=":")
    axs[0].set_yscale("log")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAM_COLOR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "line_morphometry_fingerprint.png"), dpi=130)
    plt.close(fig)


def plot_psd(res):
    surfs = ["ILM", "IPL/INL", "OPL/ONL", "BM / outer RPE"]
    fams = list(FAM_COLOR)
    fig, axs = plt.subplots(len(surfs), len(fams), figsize=(3.0 * len(fams), 2.6 * len(surfs)), sharex=True, sharey=True)
    styles = ["-", "--", ":", "-."]
    for i, s in enumerate(surfs):
        for j, f in enumerate(fams):
            ax = axs[i, j]
            n = 0
            for k, r in res.items():
                if r["family"] != f or s not in r["surfaces"]:
                    continue
                a = r["surfaces"][s]
                ax.loglog(FC, a["psd"], styles[n % 4], color=FAM_COLOR[f], lw=1.2, label=r["label"])
                if a.get("psd_floor") is not None:
                    ax.loglog(FC, a["psd_floor"], styles[n % 4], color="0.6", lw=.8)
                n += 1
            if i == 0:
                ax.set_title(f, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{s}\nPSD (um² mm)", fontsize=8)
            if i == len(surfs) - 1:
                ax.set_xlabel("cycles / mm", fontsize=8)
            if n:
                ax.legend(fontsize=5.5, frameon=False, loc="lower left")
            ax.grid(alpha=.3, which="both", lw=.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "line_morphometry_psd.png"), dpi=120)
    plt.close(fig)


def plot_closeups(ex_all, res, surf="ILM", width_um=900, half_um=45, exag=6):
    keys = [k for k in res if surf in ex_all.get(k, {})]
    nc = 4
    nr = int(np.ceil(len(keys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 1.9 * nr))
    for ax in axs.flat:
        ax.axis("off")
    for ax, k in zip(axs.flat, keys):
        e = ex_all[k][surf]
        img, line, dz, dx = e["img"], e["line"], e["dz"], e["dx"]
        ok = np.isfinite(line) & (line > 0)
        x = np.arange(len(line))
        sm = np.where(ok, gaussian_filter1d(np.interp(x, x[ok], line[ok]), 60 / dx), np.nan)
        slope = np.abs(np.gradient(sm))
        wc = int(width_um / dx)
        cand = np.nonzero(ok)[0]
        cand = cand[(cand > wc // 2) & (cand < len(line) - wc // 2)]
        c = int(cand[np.nanargmax(slope[cand])]) if len(cand) else len(line) // 2
        a, b = c - wc // 2, c + wc // 2
        hz = int(half_um / dz)
        top = max(int(np.nanmin(line[a:b])) - hz, 0)
        bot = min(int(np.nanmax(line[a:b])) + hz, img.shape[0])
        crop = img[top:bot, a:b]
        ax.imshow(crop, cmap="gray", interpolation="nearest", aspect=dz / dx * exag,
                  extent=(-0.5, b - a - 0.5, bot - top - 0.5, -0.5), vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
        ax.plot(np.arange(b - a), line[a:b] - top, color="#ff3b30", lw=0.9, drawstyle="steps-mid")
        ax.set_title(f"{res[k]['label']}  ({res[k]['family']})", fontsize=7, color=FAM_COLOR.get(res[k]["family"], "k"))
    fig.suptitle(f"{surf}, {width_um} um wide at the steepest part of the line; vertical x{exag} (1 cell = 1 px)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"line_morphometry_closeups_{surf.split()[0]}.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
