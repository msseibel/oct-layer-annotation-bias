"""Annotation conventions of EVERY annotated surface, across datasets.

For each (dataset, surface) the B-scan intensity is averaged along the annotated line, column by
column (z-scored per B-scan), giving one aligned profile per B-scan. Within +-WIN px of the line
the script locates, per B-scan:
    rise    steepest increase of intensity with depth   (dark above -> bright below)
    fall    steepest decrease                           (bright above -> dark below)
    peak    brightest point
    trough  darkest point
Offsets are landmark minus line (positive = the landmark is DEEPER than the annotated line); the
table reports the median over B-scans in px and um. A line drawn exactly on an edge has that edge
at 0; a line drawn on the onset of a rise has the rise at about +1..2 px; and so on.

Surfaces are grouped by anatomical interface so that datasets can be compared row by row. The
outer photoreceptor/RPE lines are named differently in every dataset, so they are grouped
by the names the datasets use (EZ onset, inner RPE line, BM) and listed with their own name.

Run on a CPU node: python3 conventions_all.py [--part datasets|replot] [--index_correction] [--subset healthy]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conventions import load_volume, zscore, TMP  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
WIN = 6                                   # landmark search window (px each side)
D = np.arange(-15, 16)                    # profile offsets for the figures / landmarks

# anatomical interface -> {dataset: surface index}
GROUPS = {
    "ILM":                 dict(OCT5k_1=0, OCT5k_2=0, OCT5k_3=0, OCTA500=0, DOCTR_S=0, DOCTR_H=0, A2A=0, KIEL=0, HCMS=0, Chiu1=0, Chiu2=0, HEG=0, GOALS=0,
                                ISF_M=0, ISF_S=0, OCTAVE=0, AROI_L=0, OCTAVE_T=0, AROI=0, AROI_gt=0, AROI_inter=0, AROI_intra=0),
    "RNFL/GCL":            dict(DOCTR_S=1, DOCTR_H=1, HCMS=1, Chiu1=1, Chiu2=1, HEG=1, GOALS=1, ISF_M=1, ISF_S=1),
    "GCL/IPL":             dict(ISF_M=2, ISF_S=2),
    "IPL/INL":             dict(OCTA500=1, DOCTR_S=2, DOCTR_H=2, HCMS=2, Chiu1=2, Chiu2=2, HEG=2, GOALS=2, ISF_M=3, ISF_S=3,
                                AROI_L=1, AROI=1, AROI_gt=1, AROI_inter=1, AROI_intra=1),
    # OCT5k's "OPL" line is the INL->OPL rise (relative depth 0.49, 165 um above BM; simple_sdnet/frame.py), so it
    # belongs to INL/OPL.
    "INL/OPL":             dict(OCT5k_1=1, OCT5k_2=1, OCT5k_3=1, DOCTR_S=3, DOCTR_H=3, HCMS=3, Chiu1=3, Chiu2=3, HEG=3, ISF_M=4, ISF_S=4),
    "OPL/ONL (OPL_HFL)":   dict(OCTA500=2, DOCTR_S=4, DOCTR_H=4, HCMS=4, Chiu1=4, Chiu2=4, HEG=4, ISF_M=5, ISF_S=5),
    "ELM":                 dict(HCMS=5),
    "EZ onset (BMEIS, ISM/ISE, IS/OS)": dict(OCT5k_1=2, OCT5k_2=2, OCT5k_3=2, OCTA500=3, DOCTR_S=5, DOCTR_H=5, HCMS=6, Chiu1=5, Chiu2=5, HEG=5),
    "Isfahan ONL-ISOS":    dict(ISF_M=6, ISF_S=6),
    "DOCTR IS_OS":         dict(DOCTR_S=6, DOCTR_H=6),
    "inner RPE line (IB_RPE, IB_OPR, OS/RPE, inner RPEDC)": dict(OCT5k_1=3, OCT5k_2=3, OCT5k_3=3, OCTA500=4, DOCTR_S=7, DOCTR_H=7, HCMS=7, Chiu1=6, Chiu2=6, HEG=6, A2A=1,
                                ISF_M=7, ISF_S=7, AROI_L=2),
    "top of an RPE region label (OCTAVE, AROI)": dict(OCTAVE=1, OCTAVE_T=1, AROI=2, AROI_gt=2, AROI_inter=2, AROI_intra=2),
    "BM / outer RPE":      dict(OCT5k_1=4, OCT5k_2=4, OCT5k_3=4, OCTA500=5, DOCTR_S=8, DOCTR_H=8, HCMS=8, Chiu1=7, Chiu2=7, HEG=7, A2A=2, KIEL=1, GOALS=3,
                                ISF_M=8, ISF_S=8, AROI_L=3, OCTAVE=2, OCTAVE_T=2, AROI=3, AROI_gt=3, AROI_inter=3, AROI_intra=3),
    "choroid/sclera":      dict(GOALS=4),
}
for _m in GROUPS.values():
    if "DOCTR_S" in _m:
        _m["DOCTR_S4"] = _m["DOCTR_S"]
# Index base of the SOURCE annotations. The *_sitk boundaries of these datasets were
# copied from MATLAB 1-based row coordinates without subtracting 1, so they lie 1 px too deep.
#   Chiu2015 manualLayers, A2A layerMaps: 1-based (Duke MATLAB; octlabels.load_duke_mat, one_based=True)
#   HCMS: JHU bds_org from MATLAB readControlPoints (1-based), saved unchanged by
#         HCMS_preprocess/Scripts/convert_to_numpy_nifti.py
#   HEGTian Observer1/2: MATLAB (OCTRIMA), sub-pixel floats -- 1-based LIKELY, not confirmed
#   OCTA500 Layer (.mat, initialised from Iowa OCTExplorer 3.8): UNKNOWN, treated as 0-based
#   DOCTR (OCTExplorer XML y), KIEL (Heidelberg via eyepy), GOALS (PNG masks): 0-based
# `--index_correction` applies `shift` to the loaded boundaries (analysis only; files unchanged).
INDEX_SHIFT = {"Chiu1": -1, "Chiu2": -1, "A2A": -1, "HCMS": -1, "HEG": -1}
DATASETS = {
    "OCTA500": dict(pat=TMP + "/OCTA500_sitk/6mm/*/", nmax=30, label="OCTA500 (RTVue)"),
    # DOCTR_S / DOCTR_H: an earlier DOCTR copy, not used in the paper (DOCTR_S4 below). Kept so that the random draw
    # (one generator over DATASETS in this order) gives the paper's B-scan selection; a missing dataset folder is
    # skipped without a draw, which changes the selection of the datasets after it.
    "DOCTR_S": dict(pat=TMP + "/OCT23_spectralis_original/Spectralis/*/*/", nmax=30, label="DOCTR Spectralis"),
    # DOCTR-RELEASEv4 SD-OCT part: the copy the networks train on (re-annotated 011 OS,
    # 035 OS, 012 OD; spacing stored in mm). Same lines as DOCTR_S otherwise.
    "DOCTR_S4": dict(pat=TMP + "/DOCTR-RELEASEv4/*/*/SD-OCT/", nmax=30, label="DOCTR Spectralis (RELEASEv4)"),
    "DOCTR_H": dict(pat=TMP + "/OCT23_spectralis_original/HomeOCT/*/*/", nmax=30, label="DOCTR HomeOCT"),
    "A2A":     dict(pat=TMP + "/A2AFarsiu_sitk/*/", nmax=40, label="A2A Farsiu (Bioptigen)"),
    "KIEL":    dict(pat=TMP + "/KIEL_sitk/*/*/", nmax=40, label="KIEL (Spectralis)"),
    "HCMS":    dict(pat=TMP + "/HCMSraw_sitk/*/", nmax=37, label="HCMS (Spectralis)"),
    "Chiu1":   dict(pat=TMP + "/Chiu2015_sitk/*/", nmax=10, bfile="boundaries_1.npy", label="Chiu2015 grader 1"),
    "Chiu2":   dict(pat=TMP + "/Chiu2015_sitk/*/", nmax=10, bfile="boundaries_2.npy", label="Chiu2015 grader 2"),
    "HEG":     dict(pat=TMP + "/HEGTian_sitk/*/", nmax=10, label="HEGTian (Spectralis)"),
    "GOALS":   dict(pat=TMP + "/GOALS_sitk/*/", nmax=70, axial_um=3.8, label="GOALS (~3.8 um/px est.)"),
    # OCT5k: boundaries from the authors' CSVs on 512x512 resized images, rescaled to 496 rows by
    # convert_oct5k_to_sitk.py; index base of the CSVs not yet checked.
    "OCT5k_1": dict(pat=TMP + "/OCT5k_sitk/*/", nmax=60, bfile="boundaries_r1.npy", axial_um=3.87, label="OCT5k grader 1"),
    "OCT5k_2": dict(pat=TMP + "/OCT5k_sitk/*/", nmax=60, bfile="boundaries_r2.npy", axial_um=3.87, label="OCT5k grader 2"),
    "OCT5k_3": dict(pat=TMP + "/OCT5k_sitk/*/", nmax=60, bfile="boundaries_r3.npy", axial_um=3.87, label="OCT5k grader 3"),
    # Isfahan DME (Spectralis, 4 B-scans/subject, MATLAB coordinates, index base not confirmed)
    "ISF_M":   dict(pat=TMP + "/IsfahanDME_sitk/*/", nmax=49, bfile="boundaries_manual.npy", label="Isfahan DME manual"),
    "ISF_S":   dict(pat=TMP + "/IsfahanDME_sitk/*/", nmax=49, bfile="boundaries_semiauto.npy", label="Isfahan DME semi-auto"),
    # OCTAVE region labels -> first row of the region below (as GOALS); Tian = OCTAVE's labels on
    # the HEGTian images (mirrored back), i.e. a second annotation set on the same B-scans as HEG
    "OCTAVE":  dict(pat=TMP + "/OCTAVE_sitk/*/", nmax=60, label="OCTAVE (Spectralis)"),
    "OCTAVE_T": dict(pat=TMP + "/OCTAVE_Tian_sitk/*/", nmax=10, label="OCTAVE labels on HEGTian"),
    # AROI (Cirrus, 1.96 um/px) region masks; raters = 75 B-scans with GT, 2nd rater, repeat
    # AROI original GIMP line drawings ("slojevi kompletno", convert_aroi_complete_to_sitk.py):
    # line row = mean row of the drawn 1-px curve per column, gaps linearly interpolated
    "AROI_L":  dict(pat=TMP + "/aroi_complete_sitk/*/", nmax=25, label="AROI drawn lines (Cirrus)"),
    "AROI":    dict(pat=TMP + "/AROI_sitk/*/", nmax=24, label="AROI (Cirrus)"),
    "AROI_gt": dict(pat=TMP + "/AROI_raters_sitk/*/", nmax=75, bfile="boundaries_gt.npy", label="AROI rater set: GT"),
    "AROI_inter": dict(pat=TMP + "/AROI_raters_sitk/*/", nmax=75, bfile="boundaries_inter.npy", label="AROI rater set: 2nd rater"),
    "AROI_intra": dict(pat=TMP + "/AROI_raters_sitk/*/", nmax=75, bfile="boundaries_intra.npy", label="AROI rater set: repeat"),
}


def profile_cols(img, line):
    """Mean intensity along `line` (W,) at offsets D, over columns where the line is valid."""
    H, W = img.shape
    valid = np.isfinite(line) & (line > 0) & (line < H)
    if valid.mean() < 0.5:
        return None
    rows = np.rint(line[valid]).astype(int)[None, :] + D[:, None]
    cols = np.nonzero(valid)[0][None, :].repeat(len(D), 0)
    ok = (rows >= 0) & (rows < H)
    vals = np.where(ok, img[np.clip(rows, 0, H - 1), cols], np.nan)
    return np.nanmean(vals, axis=1)


def landmarks(p):
    """rise / fall / peak / trough within +-WIN px of the line; positions in px (sub-px parabola)."""
    c = np.searchsorted(D, 0)
    sl = slice(c - WIN, c + WIN + 1)
    ps = gaussian_filter1d(p, 0.7)
    g = np.gradient(ps)

    def extremum(arr, fn):
        seg = arr[sl]
        i = int(fn(seg))
        j = sl.start + i
        if 0 < i < len(seg) - 1:                         # parabolic refinement
            y0, y1, y2 = arr[j - 1], arr[j], arr[j + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            return float(D[j] + np.clip(off, -0.5, 0.5))
        return float(D[j])
    return dict(rise=extremum(g, np.argmax), fall=extremum(g, np.argmin),
                peak=extremum(ps, np.argmax), trough=extremum(ps, np.argmin))


CORRECT = False
SUBSET = None                              # None | "healthy"

# Healthy (= normal = control) volumes, same rules as build_disease_index.py. DOCTR, HEGTian and
# OCTAVE-on-Tian are healthy cohorts; Chiu, KIEL, Isfahan and AROI have no healthy eyes; GOALS has no
# diagnosis labels in our copy.
_OCTA_LABELS = os.path.join(OUT, "..", "..", "data", "OCTA500", "Text_labels_6mm.csv")   # copy of OCTA500 6mm Text labels


def _octa500_normal():
    import csv
    with open(_OCTA_LABELS) as f:
        return {r["ID"] for r in csv.DictReader(f) if r["Disease"] == "NORMAL"}


def is_healthy(key, d):
    name = os.path.basename(d.rstrip("/"))
    if key == "OCTA500":
        return name in _octa500_normal()
    if key in ("DOCTR_S", "DOCTR_S4", "DOCTR_H", "HEG", "OCTAVE_T"):
        return True
    if key == "A2A":
        return name.startswith("Control")
    if key == "HCMS":
        return name.startswith("hc")
    if key.startswith("OCT5k"):
        return name.startswith("Normal")
    if key == "OCTAVE":
        return name.startswith("OCTAVE_NORMAL")
    return False


ONLY = None                                # None | list of DATASETS keys (--only); tags the output files


def out_tag():
    return (("_indexcorrected" if CORRECT else "") + (f"_{SUBSET}" if SUBSET else "")
            + (f"_only-{'-'.join(ONLY)}" if ONLY else ""))


# Same annotations measured twice; kept in the tables/JSON, left out of the figure.
#   AROI     region masks derived from the original drawn lines (AROI_L)
#   AROI_gt  the dataset GT again, on the 75-B-scan rater subset
FIGURE_EXCLUDE = {"AROI", "AROI_gt"}
# one colour per dataset; graders / label versions of the same images share it, differ in line style
FAMILY = dict(OCTA500=0, DOCTR_S=1, DOCTR_S4=1, DOCTR_H=2, A2A=3, KIEL=4, HCMS=5, Chiu1=6, Chiu2=6, HEG=7, GOALS=8,
              OCT5k_1=9, OCT5k_2=9, OCT5k_3=9, ISF_M=10, ISF_S=10, OCTAVE=11, OCTAVE_T=12,
              AROI_L=13, AROI=13, AROI_gt=13, AROI_inter=13, AROI_intra=13)
STYLE = dict(Chiu2="--", OCT5k_2="--", OCT5k_3=":", ISF_S="--", AROI_inter="--", AROI_intra=":")
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
          "#bcbd22", "#17becf", "#000000", "#aec7e8", "#98df8a", "#ff9896"]


def plot_profiles(res, tag):
    """One panel per interface: mean aligned profile per dataset (x in um)."""
    groups = [g for g in GROUPS if g in res]
    nc = 3
    nr = int(np.ceil(len(groups) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(6 * nc, 3.6 * nr), squeeze=False)
    for ax, grp in zip(axes.flat, groups):
        for key in DATASETS:
            r = res[grp].get(key)
            if r is None or key in FIGURE_EXCLUDE:
                continue
            mp = np.asarray(r["mean_profile"])
            ax.plot(D * r["um_per_px"], mp - mp.mean(), color=COLORS[FAMILY[key]],   # DC offset removed
                    ls=STYLE.get(key, "-"), lw=1.6, label=f"{DATASETS[key]['label']} (n={r['n']})")
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.set_title(grp, fontsize=9)
        ax.set_xlabel("offset from the annotated line (um, + = deeper)", fontsize=8)
        ax.set_ylabel("z-scored intensity, mean removed", fontsize=7)
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"all_surfaces_profiles{tag}.png"), dpi=120)


def part_datasets(n_bscans=6, seed=0):
    rng = np.random.default_rng(seed)
    acc = {}                                   # (group, dataset) -> list of profiles / landmarks
    spacing = {}
    for key, spec in DATASETS.items():
        if ONLY and key not in ONLY:
            continue
        bfile = spec.get("bfile", "boundaries.npy")
        dirs = [p.rsplit("/", 1)[0] for p in sorted(glob.glob(spec["pat"] + bfile))]
        if SUBSET == "healthy":
            dirs = [d for d in dirs if is_healthy(key, d)]
        if not dirs:
            continue
        dirs = [dirs[i] for i in rng.choice(len(dirs), size=min(spec["nmax"], len(dirs)), replace=False)]
        sp_all = []
        for d in dirs:
            try:
                vol, B, sp = load_volume(d, bfile, spec.get("axial_um"))
            except Exception as e:  # noqa
                print("skip", d, e, flush=True)
                continue
            sp_all.append(sp)
            nb, H, W = vol.shape
            B = np.where(B > 0, B, np.nan) + (INDEX_SHIFT.get(key, 0) if CORRECT else 0)
            # B-scans where at least one surface is mostly annotated (some sets annotate only a
            # subset of the surfaces); profile_cols() still requires >= 50% valid columns per line
            good = np.nonzero((np.isfinite(B).mean(axis=2).max(axis=0) > 0.6))[0]
            if len(good) == 0:
                continue
            for i in rng.choice(good, size=min(n_bscans, len(good)), replace=False):
                img = zscore(vol[i])
                for grp, m in GROUPS.items():
                    if key not in m or m[key] >= B.shape[0]:
                        continue
                    p = profile_cols(img, B[m[key], i])
                    if p is None or not np.isfinite(p).all():
                        continue
                    a = acc.setdefault((grp, key), dict(prof=[], lm=[], vol=[], bscan=[]))
                    a["prof"].append(p)
                    a["lm"].append(landmarks(p))
                    a["vol"].append(d)
                    a["bscan"].append(int(i))
        spacing[key] = float(np.median(sp_all)) if sp_all else np.nan
        print(key, "volumes", len(sp_all), "um/px", spacing[key], flush=True)

    res = {}
    lines = ["Median over B-scans of (landmark - annotated line), px / um; + = landmark deeper. "
             "Search window +-%d px." % WIN,
             "group | dataset | n | rise | fall | peak | trough"]
    for grp in GROUPS:
        for key in DATASETS:
            a = acc.get((grp, key))
            if not a:
                continue
            L = {k: np.array([l[k] for l in a["lm"]]) for k in ("rise", "fall", "peak", "trough")}
            u = spacing[key]
            med = {k: float(np.median(v)) for k, v in L.items()}
            iqr = {k: [float(np.percentile(v, 25)), float(np.percentile(v, 75))] for k, v in L.items()}
            res.setdefault(grp, {})[key] = dict(n=len(a["lm"]), um_per_px=u, median_px=med, iqr_px=iqr,
                                                mean_profile=np.mean(a["prof"], 0).tolist())
            lines.append(f"{grp} | {DATASETS[key]['label']} | {len(a['lm'])} | " + " | ".join(
                f"{med[k]:+.1f} / {med[k] * u:+.1f}" for k in ("rise", "fall", "peak", "trough")))
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    tag = out_tag()
    with open(os.path.join(OUT, f"all_surfaces_conventions{tag}.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, f"all_surfaces_conventions{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    # per-B-scan landmarks with their volume, for the cluster bootstrap (bootstrap_conventions.py)
    per = {}
    for (grp, key), a in acc.items():
        per.setdefault(grp, {})[key] = dict(um_per_px=spacing[key], vol=a["vol"], bscan=a["bscan"],
                                            **{k: [l[k] for l in a["lm"]] for k in ("rise", "fall", "peak", "trough")})
    with open(os.path.join(OUT, f"all_surfaces_landmarks{tag}.json"), "w") as f:
        json.dump(dict(win_px=WIN, data=per), f)

    plot_profiles(res, tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["datasets", "replot"], default="datasets")
    ap.add_argument("--index_correction", action="store_true",
                    help="shift 1-based sources to 0-based (INDEX_SHIFT) before measuring")
    ap.add_argument("--only", nargs="+", default=None, help="measure only these DATASETS keys (output files tagged)")
    ap.add_argument("--subset", choices=["healthy"], default=None,
                    help="restrict every dataset to healthy volumes before sampling")
    a = ap.parse_args()
    CORRECT = a.index_correction
    SUBSET = a.subset
    ONLY = a.only
    if a.part == "replot":                # redraw the figure from the saved JSON, no data needed
        tag = out_tag()
        with open(os.path.join(OUT, f"all_surfaces_conventions{tag}.json")) as f:
            plot_profiles(json.load(f), tag)
    else:
        part_datasets()
