"""Figures for line_morphometry.py.

--part psd        (from line_morphometry.json): spectra of ILM and BM, one column per tool family
--part closeups   (needs the data): one foveal B-scan per selected set; the ILM on its image over
                 600 um at the pit wall (vertical x4), and below it the line minus its cubic Savitzky-Golay
                 smooth (the fine texture, um). Clicked points of float polylines are marked.
--part paper_data (needs the data): the B-scan crops of the paper figure -> morphology_paper.npz
--part paper      (from morphology_paper.npz): Fig. label morphology of the paper (appendix)
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conventions import TMP  # noqa: E402
OUT = os.path.dirname(os.path.abspath(__file__))

# default categorical palette (dataviz skill, slots 1-7 in fixed order), one per tool family
FAMILIES = ["graph search, corrected", "graph search, uncorrected", "clicks + interpolation", "freehand",
            "live-wire", "region painting / masks", "device software"]
COL = dict(zip(FAMILIES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
INK, MUTED, GRID = "#1b2230", "#5b6475", "#e3e6ec"
STY = ["-", "--", ":", "-."]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, lw=.6, which="major")


def part_psd():
    d = json.load(open(os.path.join(OUT, "line_morphometry.json")))
    fc = np.array(d["fc"])
    res = d["data"]
    surfs = [("ILM", "ILM"), ("BM / outer RPE", "BM")]
    fams = [f for f in FAMILIES if any(r["family"] == f for r in res.values())]
    fig, axs = plt.subplots(len(surfs), len(fams), figsize=(2.55 * len(fams), 5.6), sharex=True, sharey=True)
    for i, (s, sn) in enumerate(surfs):
        for j, f in enumerate(fams):
            ax = axs[i, j]
            style(ax)
            n = 0
            for k, r in res.items():
                if r["family"] != f or s not in r["surfaces"]:
                    continue
                a = r["surfaces"][s]
                ax.loglog(fc, a["psd"], STY[n % 4], color=COL[f], lw=1.6 if n < 4 else 1.0,
                          label=r["label"].replace(" (raw float)", "").replace(" (Spectralis)", ""))
                if a.get("psd_floor") is not None:
                    ax.loglog(fc, a["psd_floor"], STY[n % 4], color="#a9afba", lw=.8)
                n += 1
            if i == 0:
                ax.set_title(f, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{sn}: PSD (µm² mm)", fontsize=8.5, color=INK)
            if i == len(surfs) - 1:
                ax.set_xlabel("cycles per mm", fontsize=8.5, color=INK)
            if n:
                ax.legend(fontsize=6, frameon=False, loc="lower left", labelcolor=INK, handlelength=2.2)
    axs[0, 0].set_ylim(1e-9, 1e4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "line_morphometry_psd.png"), dpi=140)
    plt.close(fig)


SEL = ["OCTA500", "OCTA500_3mm", "DOCTR_S", "HCMS", "HEG_O1", "HEG_O2", "AROI_L", "ISF_S"]  # DOCTR_H (SELFF-OCT), GOALS: not in the paper
NCOL = 4


def part_closeups(width_um=600.0, exag=4.0):
    import line_morphometry as lm
    from conventions import zscore
    fig = plt.figure(figsize=(19, 8.2))
    gs = fig.add_gridspec(4, NCOL, height_ratios=[3, 1.1, 3, 1.1], hspace=0.85, wspace=0.18)
    for n, key in enumerate(SEL):
        rng = np.random.default_rng(0)
        it = lm.iter_raw(key, rng) if key in lm.RAW_SETS else lm.iter_sitk(key, rng)
        like = lm.like_of(key)
        k = lm.GROUPS["ILM"][like]
        d, vol, B, dz, dx = next(it)
        B = np.where(np.isfinite(B) & (B > 0), B, np.nan)
        L = B[k]
        okb = np.isfinite(L).mean(1) > 0.8
        depth = np.where(okb, np.nanmax(L, 1) - np.nanmin(L, 1), -1)
        i = int(np.argmax(depth))                                   # the B-scan through the fovea
        line, img = L[i], zscore(vol[i])
        ok = np.isfinite(line)
        a0, b0 = lm.longest_run(ok)
        y = line[a0:b0]
        ysm = lm.smooth(y, dx)
        sl = np.abs(np.gradient(ysm))
        wc = int(width_um / dx)
        c = int(np.argmax(sl[wc:len(y) - wc])) + wc
        a, b = c - wc // 2, c + wc // 2
        seg, segs = y[a:b], ysm[a:b]
        top = max(int(np.floor(seg.min())) - int(25 / dz), 0)
        bot = min(int(np.ceil(seg.max())) + int(25 / dz), img.shape[0])
        r, cc = divmod(n, NCOL)
        ax = fig.add_subplot(gs[2 * r, cc])
        crop = img[top:bot, a0 + a:a0 + b]
        xs = np.arange(b - a) * dx
        ax.imshow(crop, cmap="gray", interpolation="nearest", aspect=exag,
                  extent=(-dx / 2, xs[-1] + dx / 2, (bot - top - 0.5) * dz, -0.5 * dz),
                  vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
        ax.plot(xs, (seg - top) * dz, color="#ff453a", lw=1.0, drawstyle="steps-mid" if lm.storage_quantum(B, key) else "default")
        fam = lm.FAM_OF[key]
        ax.set_title(f"{lm.label(key)}\n{fam}", fontsize=8.5, color=INK, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        rx = fig.add_subplot(gs[2 * r + 1, cc])
        style(rx)
        res = (seg - segs) * dz
        rx.axhline(0, color=MUTED, lw=.6)
        rx.plot(xs, res, color=COL[fam], lw=1.2, drawstyle="steps-mid" if lm.storage_quantum(B, key) else "default")
        if key in ("HEG_O1", "HEG_O2"):
            a2 = np.abs(np.diff(seg, 2))
            spk = a2 > max(5 * np.median(a2), lm.KNOT_TOL)
            st = np.nonzero(spk & ~np.r_[False, spk[:-1]])[0]               # one click = 1-2 adjacent spikes
            kn = np.array([j + 1 + (1 if j + 1 < len(spk) and spk[j + 1] and a2[j + 1] > a2[j] else 0) for j in st], int)
            rx.plot(xs[kn], res[kn], "o", ms=3.5, color=INK, label="clicked point")
            ax.plot(xs[kn], (seg[kn] - top) * dz, "o", ms=3, color="#ffd60a")
        rx.set_ylim(-3.5, 3.5)
        rx.set_xlim(-dx / 2, xs[-1] + dx / 2)
        if r == 1:
            rx.set_xlabel("µm along the B-scan", fontsize=7.5, color=MUTED)
        if cc == 0:
            rx.set_ylabel("line − smooth\n(µm)", fontsize=7.5, color=INK)
    fig.suptitle(f"ILM at the foveal pit wall, {width_um:.0f} µm wide, vertical ×{exag:.0f}. Red: annotated line. "
                 "Below: its fine texture (line minus a 120 µm cubic smooth); yellow/black dots: clicked points.",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, "line_morphometry_closeups.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- paper figure
# Fig. morphology of the paper: one row, only the sets whose morphology differs.
PAPER_SEL = ["OCTA500", "HCMS", "HEG_O1", "AROI_L"]
PAPER_NPZ = os.path.join(OUT, "morphology_paper.npz")


def _heg_knots(seg):
    import line_morphometry as lm
    a2 = np.abs(np.diff(seg, 2))
    spk = a2 > max(5 * np.median(a2), lm.KNOT_TOL)
    st = np.nonzero(spk & ~np.r_[False, spk[:-1]])[0]               # one click = 1-2 adjacent spikes
    return np.array([j + 1 + (1 if j + 1 < len(spk) and spk[j + 1] and a2[j + 1] > a2[j] else 0) for j in st], int)


# Clicked points. HCMS: the original control points of the JHU delineation files (control_pts[bscan, surface], (x, y)
# 1-based; surface 0 = ILM), read in part_paper_data. HEG (Tian) stores only the interpolated polyline, so its clicks are
# the kinks of the linear spline (as in part_closeups).
HCMS_DELINEATION = os.path.join(TMP, "HCMS35", "delineation")     # copy of the original HCMS35 release, delineation/*.mat


def part_paper_data():
    """Needs the data: the foveal B-scan of each PAPER_SEL set, as chosen in part_closeups, saved with
    its ILM so that the figure can be laid out locally (--part paper)."""
    import line_morphometry as lm
    from conventions import zscore
    out = {}
    for key in PAPER_SEL:
        rng = np.random.default_rng(0)
        it = lm.iter_raw(key, rng) if key in lm.RAW_SETS else lm.iter_sitk(key, rng)
        k = lm.GROUPS["ILM"][lm.like_of(key)]
        d, vol, B, dz, dx = next(it)
        B = np.where(np.isfinite(B) & (B > 0), B, np.nan)
        L = B[k]
        okb = np.isfinite(L).mean(1) > 0.8
        depth = np.where(okb, np.nanmax(L, 1) - np.nanmin(L, 1), -1)
        i = int(np.argmax(depth))
        a0, b0 = lm.longest_run(np.isfinite(L[i]))
        y = L[i][a0:b0]
        if key == "HCMS":
            import glob
            import scipy.io as sio
            subj = os.path.basename(os.path.normpath(d))                # e.g. hc01
            f, = glob.glob(os.path.join(HCMS_DELINEATION, f"{subj}_*.mat"))
            x1 = sio.loadmat(f)["control_pts"][i, 0][:, 0]               # ILM control points, 1-based columns
            out[f"{key}__clicks"] = np.rint(x1).astype(int) - 1 - a0      # 0-based, relative to the run start
        out.update({f"{key}__img": zscore(vol[i]).astype(np.float16), f"{key}__y": y, f"{key}__bscan": i,
                    f"{key}__ysm": lm.smooth(y, dx), f"{key}__a0": a0, f"{key}__dx": dx, f"{key}__dz": dz,
                    f"{key}__steps": float(lm.storage_quantum(B, key)), f"{key}__src": str(d)})
        print(key, d, "B-scan", i, "cols", a0, b0, "dx", dx, "dz", dz, flush=True)
    np.savez_compressed(PAPER_NPZ, **out)
    print("wrote", PAPER_NPZ)


def part_paper(widths=None, out=os.path.join(OUT, "..", "..", "figures", "label_morphology")):
    """Local: one row, ILM at the foveal pit wall; top the B-scan crop with the annotated boundary, below its fine
    texture (boundary minus a 120 um cubic smooth). Clicked points of HEG (Tian) marked."""
    import line_morphometry as lm
    z = np.load(PAPER_NPZ)
    widths = widths or {"OCTA500": 600.0, "HCMS": 600.0, "HEG_O1": 600.0, "AROI_L": 600.0}
    title = {"OCTA500": ("OCTA500 (6mm)", "Iowa Ref. Algorithms"), "HCMS": ("HCMS", "clicks + spline"),
             "HEG_O1": ("HEG (Tian) rater 1", "clicks + linear"), "AROI_L": ("AROI", "freehand")}
    fig = plt.figure(figsize=(6.3, 2.25))
    gs = fig.add_gridspec(2, len(PAPER_SEL), height_ratios=[2.2, 1.0], hspace=0.12, wspace=0.12,
                          left=0.085, right=0.99, top=0.84, bottom=0.16)
    for n, key in enumerate(PAPER_SEL):
        img = z[f"{key}__img"].astype(np.float32)
        y, ysm = z[f"{key}__y"], z[f"{key}__ysm"]
        a0, dx, dz = int(z[f"{key}__a0"]), float(z[f"{key}__dx"]), float(z[f"{key}__dz"])
        steps = float(z[f"{key}__steps"]) > 0
        sl = np.abs(np.gradient(ysm))
        wc = int(widths[key] / dx)
        c = int(np.argmax(sl[wc:len(y) - wc])) + wc                  # steepest part of the pit wall
        a, b = c - wc // 2, c + wc // 2
        seg, segs = y[a:b], ysm[a:b]
        top = max(int(np.floor(seg.min())) - int(25 / dz), 0)
        bot = min(int(np.ceil(seg.max())) + int(25 / dz), img.shape[0])
        xs = np.arange(b - a) * dx
        crop = img[top:bot, a0 + a:a0 + b]
        ds = "steps-mid" if steps else "default"
        ax = fig.add_subplot(gs[0, n])
        ax.imshow(crop, cmap="gray", interpolation="nearest", aspect="auto",
                  extent=(-dx / 2, xs[-1] + dx / 2, (bot - top - 0.5) * dz, -0.5 * dz),
                  vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
        ax.plot(xs, (seg - top) * dz, color="#ff453a", lw=0.9, drawstyle=ds)
        ax.set_title(f"{title[key][0]}\n{title[key][1]}", fontsize=8, pad=2, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-dx / 2, xs[-1] + dx / 2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        rx = fig.add_subplot(gs[1, n])
        res = (seg - segs) * dz
        rx.axhline(0, color="0.6", lw=0.5)
        rx.plot(xs, res, color="k", lw=0.8, drawstyle=ds)
        kn = None
        if f"{key}__clicks" in z:
            cl = z[f"{key}__clicks"]
            kn = cl[(cl >= a) & (cl < b)] - a
        elif key.startswith("HEG"):
            kn = _heg_knots(seg)
        if kn is not None and len(kn):
            rx.plot(xs[kn], res[kn], "o", ms=2.5, color="#0072B2")
            ax.plot(xs[kn], (seg[kn] - top) * dz, "o", ms=2.5, color="#ffd60a", mec="k", mew=0.3)
        rx.set_ylim(-3, 3)
        rx.set_yticks([-2, 0, 2])
        rx.set_xlim(-dx / 2, xs[-1] + dx / 2)
        rx.tick_params(labelsize=7.5, length=2, pad=1)
        if n:
            rx.set_yticklabels([])
        for sp in ("top", "right"):
            rx.spines[sp].set_visible(False)
    fig.axes[1].set_ylabel("fine\ntexture (µm)", fontsize=8)
    fig.text(0.535, 0.005, "µm along the B-scan", ha="center", fontsize=8)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    print("->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["psd", "closeups", "paper_data", "paper"], required=True)
    a = ap.parse_args()
    {"psd": part_psd, "closeups": part_closeups, "paper_data": part_paper_data, "paper": part_paper}[a.part]()
