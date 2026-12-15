"""Paper figure of the annotation bias in public datasets (Sec. 2) and the appendix table of all screened sets.

(a) Mean intensity profile around each set's own annotated line (healthy volumes, measurement sample), for ILM,
    OPL-HFL and OB_RPE; marker = the set's median edge offset. Profiles from
    all_surfaces_conventions_indexcorrected_healthy.json (conventions_all.py).
(b) Median edge - line per annotation set and interface, healthy volumes, 95% cluster bootstrap CI over
    volumes (bootstrap_conventions_indexcorrected_healthy.json; OCTA500 3mm from octa500_fov_check.json).
Boundaries named after the Iowa Reference Algorithms surfaces. Output: figures/audit_bias.pdf (+ .png preview).

Run anywhere (JSON only): python paper_fig_audit.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "..", "figures", "audit_bias")
B = json.load(open(os.path.join(HERE, "bootstrap_conventions_indexcorrected_healthy.json")))
F3 = json.load(open(os.path.join(HERE, "octa500_fov_check.json")))

GROUP = {"ILM": "ILM", "RNFL-GCL": "RNFL/GCL", "IPL-INL": "IPL/INL", "INL-OPL": "INL/OPL",
         "OPL-HFL": "OPL/ONL (OPL_HFL)", "BMEIS": "EZ onset (BMEIS, ISM/ISE, IS/OS)", "OB_RPE": "BM / outer RPE"}
F3KEY = {"ILM": "ILM", "IPL-INL": "IPL/INL", "OPL-HFL": "OPL/ONL", "BMEIS": "EZ onset", "OB_RPE": "BM"}
# entity -> (label, colour, marker, filled); colour = dataset family (Okabe-Ito), marker = family, open = 2nd set
SETS = [("OCTA500", "OCTA500 (6mm, RTVue)", "#D55E00", "o", True),
        ("OCTA500_3mm", "OCTA500 (3mm, RTVue)", "#D55E00", "o", False),
        ("DOCTR_S4", "DOCTR (Spectralis)", "#0072B2", "s", True),
        ("A2A", "DukeAMD (Bioptigen)", "#56B4E9", "D", True),
        ("HCMS", "HCMS (Spectralis)", "#009E73", "^", True),
        ("HEG", "HEG (Tian, Spectralis)", "#000000", "v", True),
        ("OCT5k_1", "OCT5k rater 1 (Spectralis)", "#E69F00", "P", True),
        ("OCT5k_2", "OCT5k rater 2", "#E69F00", "P", False),
        ("OCT5k_3", "OCT5k rater 3", "#E69F00", "X", False),
        ("OCTAVE", "OCTAVE (Spectralis)", "#CC79A7", "h", True),
        ("OCTAVE_T", "HEG (OCTAVE)", "#CC79A7", "h", False)]


def offset(key, slot):
    """median, (lo, hi) in um, or None."""
    if key == "OCTA500_3mm":
        s = F3["surfaces"].get(F3KEY.get(slot, ""), {}).get("3mm")
        if not s:
            return None
        sp = F3["meta"]["3mm"]["um_per_px"]
        return s["median_px"] * sp, (s["ci_px"][0] * sp, s["ci_px"][1] * sp)
    r = B[GROUP[slot]].get(key)
    return (r["median"], tuple(r["ci"])) if r else None


def panel_b(ax):
    slots = list(GROUP)
    n = len(SETS)
    for k, (key, lab, col, mk, filled) in enumerate(SETS):
        dx = (k - (n - 1) / 2) * 0.062
        for i, s in enumerate(slots):
            o = offset(key, s)
            if o is None:
                continue
            m, (lo, hi) = o
            ax.plot([i + dx, i + dx], [lo, hi], color=col, lw=1.0, zorder=2)
            ax.plot(i + dx, m, mk, ms=4.2, color=col, mfc=col if filled else "white", mew=1.0, zorder=3)
    ax.axhline(0, color="0.35", lw=0.8, ls="--", zorder=1)
    for i in range(len(slots) - 1):
        ax.axvline(i + 0.5, color="0.9", lw=0.6, zorder=0)
    ax.set_xticks(range(len(slots)))
    ax.set_xticklabels(slots, fontsize=7)
    ax.set_xlim(-0.5, len(slots) - 0.5)
    ax.set_ylabel("edge($X$) − boundary (µm)", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(-8, 15.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


P = json.load(open(os.path.join(HERE, "all_surfaces_conventions_indexcorrected_healthy.json")))
D = np.arange(-15, 16)                      # conventions_all.D (px)
PROFILE_SETS = ["OCTA500", "DOCTR_S4", "A2A", "HCMS", "HEG", "OCT5k_1", "OCTAVE"]


def panel_a(axs, slots=("ILM", "OPL-HFL", "OB_RPE")):
    """Mean intensity profile around each set's own line (x = depth from the line, + = deeper), rescaled
    to [0, 1]; marker = the set's median edge offset (edge - line), placed on its curve."""
    for ax, slot in zip(axs, slots):
        for key in PROFILE_SETS:
            r = P[GROUP[slot]].get(key)
            o = offset(key, slot)
            if r is None or o is None:
                continue
            lab, col, mk, filled = next((t[1], t[2], t[3], t[4]) for t in SETS if t[0] == key)
            x = D * r["um_per_px"]
            y = np.asarray(r["mean_profile"], float)
            keep = np.abs(x) <= 30
            x, y = x[keep], y[keep]
            y = (y - y.min()) / (y.max() - y.min())
            ax.plot(x, y, color=col, lw=1.1, zorder=2)
            ax.plot(o[0], np.interp(o[0], x, y), mk, ms=4.5, color=col, mfc=col if filled else "white",
                    mec="white" if filled else col, mew=0.6, zorder=3)
        ax.axvline(0, color="0.35", lw=0.8, ls="--", zorder=1)
        ax.set_title(slot, fontsize=7.5, pad=2)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-0.04, 1.08)
        ax.set_xticks([-20, 0, 20])
        ax.tick_params(labelsize=6.5)
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("intensity\n(rescaled)", fontsize=7)
    axs[1].set_xlabel("depth − boundary (µm)", fontsize=7)


# legend: one entry per dataset family, the markers of its sets side by side (filled = first set)
LEGEND = [(("OCTA500", "OCTA500_3mm"), "OCTA500 (RTVue) 6mm, 3mm"),
          (("DOCTR_S4",), "DOCTR (Spectralis)"),
          (("A2A",), "DukeAMD (Bioptigen)"),
          (("HCMS",), "HCMS (Spectralis)"),
          (("HEG",), "HEG (Tian, Spectralis)"),
          (("OCT5k_1", "OCT5k_2", "OCT5k_3"), "OCT5k (Spectralis) rater 1, 2, 3"),
          (("OCTAVE", "OCTAVE_T"), "OCTAVE (Spectralis) own, HEG")]


def legend(ax):
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    style = {t[0]: t[2:] for t in SETS}
    hs = [tuple(Line2D([], [], ls="none", marker=style[k][1], ms=4.2, color=style[k][0],
                       mfc=style[k][0] if style[k][2] else "white", mew=1.0) for k in keys)
          for keys, _ in LEGEND]
    ax.legend(hs, [lab for _, lab in LEGEND], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)},
              fontsize=6, ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              handlelength=2.7, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3, columnspacing=0.9)


def main():
    """One row, laid out like Fig. idprompt: (a) the three profiles stacked, (b) with the legend on top."""
    fig = plt.figure(figsize=(6.3, 2.5))
    ga = fig.add_gridspec(3, 1, hspace=0.7, left=0.045, right=0.265, top=0.88, bottom=0.17)
    gb = fig.add_gridspec(1, 1, left=0.375, right=0.995, top=0.75, bottom=0.11)
    axa = [fig.add_subplot(ga[k, 0]) for k in range(3)]
    panel_a(axa)
    for ax in axa[:-1]:
        ax.tick_params(labelbottom=False)
    axa[0].set_ylabel("")
    axa[1].set_ylabel("intensity (rescaled)", fontsize=7)
    axa[1].set_xlabel("")
    axa[2].set_xlabel("depth − boundary (µm)", fontsize=7)
    axb = fig.add_subplot(gb[0, 0])
    panel_b(axb)
    legend(axb)
    fig.text(0.005, 0.95, "(a)", fontsize=9, weight="bold")
    fig.text(0.285, 0.95, "(b)", fontsize=9, weight="bold")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------------------------------------
# Appendix table: all screened annotation sets, all volumes (bootstrap_conventions_indexcorrected.json)
ALL = json.load(open(os.path.join(HERE, "bootstrap_conventions_indexcorrected.json")))
# key -> (name, device, procedure); procedure: C = automatic pre-segmentation corrected by raters,
# M = manual, L = live-wire (semi-automatic), R = region painting / masks (KIEL removed: private, not in the paper)
ROWS = [("OCTA500", "OCTA500 (6mm)", "RTVue XR", "C (Iowa 3.8)"),
        ("OCTA500_3mm", "OCTA500 (3mm)$^\\dagger$", "RTVue XR", "C (Iowa 3.8)"),
        ("DOCTR_S4", "DOCTR", "Spectralis", "C (Iowa 5/3.8)"),
        ("A2A", "DukeAMD", "Bioptigen", "C (DOCTRAP)"),
        ("OCT5k_1", "OCT5k rater 1", "Spectralis", "C (polyline)"),
        ("OCT5k_2", "OCT5k rater 2", "Spectralis", "C (polyline)"),
        ("OCT5k_3", "OCT5k rater 3", "Spectralis", "C (polyline)"),
        ("HCMS", "HCMS", "Spectralis", "M (spline)"),
        ("HEG", "HEG (Tian, mean)", "Spectralis", "M (linear)"),
        ("Chiu1", "DukeDME rater 1$^*$", "Spectralis", "M (DOCTRAP)"),
        ("Chiu2", "DukeDME rater 2$^*$", "Spectralis", "M (DOCTRAP)"),
        ("ISF_M", "Isfahan manual$^*$", "Spectralis", "M (freehand)"),
        ("ISF_S", "Isfahan semi-auto$^*$", "Spectralis", "L (live-wire)"),
        ("OCTAVE", "OCTAVE", "Spectralis", "R (3D Slicer)"),
        ("OCTAVE_T", "HEG (OCTAVE)", "Spectralis", "R (3D Slicer)"),
        ("AROI_L", "AROI$^*$", "Cirrus", "M (drawing)"),
        ("AROI_inter", "AROI 2nd rater$^*$", "Cirrus", "M (drawing)"),
        ("AROI_intra", "AROI repeat$^*$", "Cirrus", "M (drawing)")]


def table(path):
    slots = list(GROUP)
    out = ["% generated by analysis/annotation_bias/paper_fig_audit.py -- do not edit by hand",
           "\\begin{tabular}{@{}lll" + "r" * len(slots) + "r@{}}", "\\toprule",
           "set & device & proc. & " + " & ".join(s.replace("_", "\\_") for s in slots) + " & vol.\\\\",
           "\\midrule"]
    for key, name, dev, proc in ROWS:
        cells, nv = [], ""
        for s in slots:
            if key == "OCTA500_3mm":
                o = offset(key, s)
                cells.append(f"${o[0]:+.1f}$" if o else "--")
                nv = str(F3["meta"]["3mm"]["n_vol"])
                continue
            r = ALL[GROUP[s]].get(key)
            cells.append(f"${r['median']:+.1f}$" if r else "--")
            nv = str(r["n_vol"]) if r else nv
        out.append(f"{name} & {dev} & {proc} & " + " & ".join(cells) + f" & {nv}\\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    table(os.path.join(HERE, "..", "..", "figures", "audit_table.tex"))
