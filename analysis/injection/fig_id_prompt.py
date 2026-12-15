"""Paper figure for "Dataset ID as input": the ID model f(X, d), trained on the
native labels, prompted with each training dataset's ID on held-out images.

(a) One held-out B-scan (HEG (Tian)), two close-ups: the line under each prompted ID.
(b) Per surface: height of the line under each ID relative to the mean of the prompts (id_prompt_shifts.py), on the
    held-out sets HEG (Tian), AROI and DukeDME; marker = mean over sets and the two runs, bar = their range; black
    tick = the bias of that annotation set in the paper's bias figure (b), centred over the same IDs.
Inputs: id_prompt/shifts.csv (id_prompt_shifts.py), id_prompt/crops.npz (id_prompt_crops.py) and the prediction
cache of the ID model run whose rows crops.npz indexes (lines of panel a; --cache, pred_test_last_v2.npz).
Output: figures/id_prompt.pdf (+ .png).
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "figures", "id_prompt")
MAIN = ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "OB_RPE"]
DISP = {"ILM": "ILM", "RNFL_GCL": "RNFL-GCL", "IPL_INL": "IPL-INL", "INL_OPL": "INL-OPL", "OPL_HFL": "OPL-HFL",
        "BMEIS": "BMEIS", "OB_RPE": "OB_RPE"}
# prompted ID -> (label, colour, marker, filled); colours and markers as in the bias figure (paper_fig_audit.py)
IDS = [("octa500_6mm", "OCTA500 (6mm)", "#D55E00", "o", True),
       ("octa500_3mm", "OCTA500 (3mm)", "#D55E00", "o", False),
       ("doctr_spectralis", "DOCTR (Spectralis)", "#0072B2", "s", True),
       ("a2a", "DukeAMD", "#56B4E9", "D", True),
       ("hcms", "HCMS", "#009E73", "^", True),
       ("oct5k", "OCT5k", "#E69F00", "P", True)]
HELD_OUT = ["heg", "aroi_lines", "chiu2015"]
HALF = 9        # close-up half height (px)
FIG_H = 2.0     # figure height (in)


def panel_b(ax, d):
    d = d[d.set.isin(HELD_OUT)]
    n = len(IDS)
    for k, (key, lab, col, mk, filled) in enumerate(IDS):
        dx = (k - (n - 1) / 2) * 0.11
        for i, s in enumerate(MAIN):
            r = d[(d.prompt == key) & (d.slot == s)]
            if r.empty:
                continue
            per_set = r.groupby("set")["shift"].mean()
            v = r["shift"]
            ax.plot([i + dx] * 2, [v.min(), v.max()], color=col, lw=1.0, zorder=2)
            ax.plot(i + dx, per_set.mean(), mk, ms=4.2, color=col, mfc=col if filled else "white", mew=1.0,
                    zorder=3, label=lab if s == "ILM" else None)
            a = r["audit_stored_centred"].iloc[0]
            if np.isfinite(a):
                ax.plot([i + dx - 0.06, i + dx + 0.06], [a, a], color="k", lw=1.1, zorder=4,
                        label="expected" if (s == "ILM" and k == 0) else None)
    ax.axhline(0, color="0.35", lw=0.8, ls="--", zorder=1)
    for i in range(len(MAIN) - 1):
        ax.axvline(i + 0.5, color="0.9", lw=0.6, zorder=0)
    ax.set_xticks(range(len(MAIN)))
    ax.set_xticklabels([DISP[s] for s in MAIN], fontsize=7)
    ax.set_xlim(-0.5, len(MAIN) - 0.5)
    ax.set_ylabel("height above the mean\nover the IDs (µm)", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    j = [i for i, t in enumerate(l) if t == "expected"]
    order = [i for i in range(len(l)) if i not in j] + j
    h, l = [h[i] for i in order], [l[i] for i in order]
    ax.legend(h, l, fontsize=6, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handletextpad=0.3, borderaxespad=0.2, labelspacing=0.35, columnspacing=0.8)


def panel_a(axs, crops, cache, pick):
    z = np.load(cache)
    img = crops[f"img_{pick}"]
    row = int(crops[f"row_{pick}"])
    if "mini_rows" in z.files:                       # id_prompt_mini_cache.py output: rows sliced
        row = int(np.nonzero(z["mini_rows"] == row)[0][0])
    um = float(z["um_per_px"][row])
    H, W = img.shape
    lines = {key: z[f"pos__id_{key}"][row].astype(np.float32) / 100.0 for key, *_ in IDS}
    ok = z["retina"][row] & ~z["fluid"][row]
    for ax, s, half in zip(axs, ("ILM", "OB_RPE"), (HALF, HALF)):
        si = MAIN.index(s)
        c0, c1 = 40, W - 40
        cols = np.arange(c0, c1)
        mid = np.median(np.mean([lines[k][si, cols] for k, *_ in IDS], axis=0))
        y0, y1 = mid - half, mid + half
        ax.imshow(img, cmap="gray", aspect="auto", interpolation="nearest",
                  extent=(-0.5, W - 0.5, H - 0.5, -0.5))
        for key, lab, col, mk, filled in IDS:
            y = np.where(ok[cols], lines[key][si, cols], np.nan)
            ax.plot(cols, y, color=col, lw=1.0, ls="-" if filled else (0, (2, 1)))
        ax.set_xlim(c0, c1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{DISP[s]}", fontsize=7.5, pad=4)
        # scale bar: 10 um axial
        ax.plot([c1 - 8, c1 - 8], [y1 - 2, y1 - 2 - 10 / um], color="w", lw=1.5)
        ax.text(c1 - 10, y1 - 2 - 5 / um, "10 µm", color="w", fontsize=6, ha="right", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", default=os.path.join(HERE, "id_prompt", "shifts.csv"))
    ap.add_argument("--crops", default=os.path.join(HERE, "id_prompt", "crops.npz"))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pick", type=int, default=1)   # HEG Subject04, B-scan 2
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    d = pd.read_csv(a.shifts)
    fig = plt.figure(figsize=(6.3, FIG_H))
    ga = fig.add_gridspec(2, 1, hspace=0.34, left=0.02, right=0.26, top=0.86, bottom=0.11)
    gb = fig.add_gridspec(1, 1, left=0.37, right=0.995, top=0.8, bottom=0.11)
    axa = [fig.add_subplot(ga[0, 0]), fig.add_subplot(ga[1, 0])]
    panel_a(axa, np.load(a.crops), a.cache, a.pick)
    axb = fig.add_subplot(gb[0, 0])
    panel_b(axb, d)
    fig.text(0.005, 0.95, "(a)", fontsize=9, weight="bold")
    fig.text(0.285, 0.95, "(b)", fontsize=9, weight="bold")
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=200)
    print("->", a.out)


if __name__ == "__main__":
    main()
