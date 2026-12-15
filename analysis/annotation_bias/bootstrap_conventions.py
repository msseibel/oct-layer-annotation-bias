"""Intra-dataset spread of the annotation conventions, with a cluster bootstrap over volumes.

Input: all_surfaces_landmarks{tag}.json written by conventions_all.py (one landmark set per
B-scan: rise / fall / peak / trough relative to the annotated line, px, searched within +-WIN px).

Per (surface, annotation set) the "edge" is the steepest rise or fall that defines the interface
(same choice as the summary table). B-scans of one volume are correlated, so the bootstrap
resamples whole volumes with replacement.

Outputs (tag = _indexcorrected unless --raw):
  bootstrap_conventions{tag}.txt / .json   median, 95% CI of the median, IQR, SD between volumes,
                                           SD within volumes, fraction of B-scans at the window edge
  bootstrap_density{tag}.png               per surface: density of per-B-scan offsets (rows =
                                           annotation sets), median and its 95% CI overlaid
  bootstrap_summary{tag}.png               annotation set x surface: median [CI] and IQR

Numpy / matplotlib only, runs locally:  python bootstrap_conventions.py [--raw]
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from conventions_all import DATASETS, FIGURE_EXCLUDE, OUT  # noqa: E402

# interface -> landmark that defines its edge
EDGE = {
    "ILM": "rise",
    "RNFL/GCL": "fall",
    "IPL/INL": "fall",
    "INL/OPL": "rise",
    "OPL/ONL (OPL_HFL)": "fall",
    "EZ onset (BMEIS, ISM/ISE, IS/OS)": "rise",
    "BM / outer RPE": "fall",
}
SHORT = {"ILM": "ILM", "RNFL/GCL": "RNFL/GCL", "IPL/INL": "IPL/INL", "INL/OPL": "INL/OPL",
         "OPL/ONL (OPL_HFL)": "OPL/ONL", "EZ onset (BMEIS, ISM/ISE, IS/OS)": "EZ onset",
         "BM / outer RPE": "BM"}
# Lines left out of the bootstrap (none; OCT5k's "OPL" line is measured as INL/OPL, see conventions_all.GROUPS).
SKIP = set()
N_BOOT = 2000
GRID = np.arange(-26, 26.01, 0.25)        # um
BW = 1.2                                  # KDE bandwidth, um

INK, MUTED = "#1b2230", "#5b6475"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#c9d9f2", "#6f9be0", "#2b5fae", "#13305e"])
DIV = LinearSegmentedColormap.from_list("div", ["#2b5fae", "#9db6dd", "#e6e6e6", "#f0b48a", "#c2410c"])


def cluster_bootstrap(x, vol, rng):
    uv, inv = np.unique(vol, return_inverse=True)
    groups = [x[inv == j] for j in range(len(uv))]
    meds = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        meds[b] = np.median(np.concatenate([groups[j] for j in pick]))
    vmeans = np.array([g.mean() for g in groups])
    multi = [g for g in groups if len(g) > 1]           # sets with one B-scan per volume have no within-SD
    if multi:
        within = np.concatenate([g - g.mean() for g in multi])
        sd_within = float(np.sqrt(np.sum(within ** 2) / max(len(within) - len(multi), 1)))
    else:
        sd_within = float("nan")
    return dict(ci=[float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
                sd_between=float(vmeans.std(ddof=1)) if len(groups) > 1 else float("nan"),
                sd_within=sd_within,
                n_vol=len(groups))


def compute(tag):
    d = json.load(open(os.path.join(OUT, f"all_surfaces_landmarks{tag}.json")))
    win, data = d["win_px"], d["data"]
    rng = np.random.default_rng(0)
    res = {}
    for grp, e in EDGE.items():
        for key in DATASETS:
            r = data.get(grp, {}).get(key)
            if r is None or key in FIGURE_EXCLUDE or (grp, key) in SKIP:
                continue
            px = np.asarray(r[e], float)
            u = r["um_per_px"]
            x = px * u
            vol = np.asarray(r["vol"])
            bs = cluster_bootstrap(x, vol, rng)
            q1, q3 = np.percentile(x, [25, 75])
            res.setdefault(grp, {})[key] = dict(
                n=len(x), um_per_px=u, median=float(np.median(x)), iqr=float(q3 - q1), q1=float(q1),
                q3=float(q3), at_window_edge=float(np.mean(np.abs(px) >= win - 1e-6)), win_um=win * u,
                values=x.tolist(), vol=vol.tolist(), **bs)
    return res, win


def main(tag):
    res, win = compute(tag)
    lines = ["Edge - annotated line per B-scan, um (+ = edge deeper). Cluster bootstrap over volumes, "
             f"{N_BOOT} resamples. at_edge = share of B-scans whose landmark hit the +-{win} px search limit.",
             "surface | annotation set | vols | B-scans | median [95% CI] | IQR | SD between vols | "
             "SD within vol | at_edge"]
    for grp in EDGE:
        for key, r in res.get(grp, {}).items():
            lines.append(f"{SHORT[grp]} | {DATASETS[key]['label']} | {r['n_vol']} | {r['n']} | "
                         f"{r['median']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {r['iqr']:.1f} | "
                         f"{r['sd_between']:.1f} | {r['sd_within']:.1f} | {100 * r['at_window_edge']:.0f}%")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, f"bootstrap_conventions{tag}.txt"), "w").write(txt + "\n")
    json.dump({g: {k: {kk: vv for kk, vv in v.items() if kk not in ("values", "vol")} for k, v in rs.items()}
               for g, rs in res.items()},
              open(os.path.join(OUT, f"bootstrap_conventions{tag}.json"), "w"), indent=1)
    plot_density(res, tag)
    plot_summary(res, tag)


def plot_density(res, tag):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    groups = [g for g in EDGE if g in res]
    nrow = [len(res[g]) for g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, 0.26 * sum(nrow) + 1.0 * len(groups)),
                             gridspec_kw=dict(height_ratios=nrow), squeeze=False)
    for ax, grp in zip(axes[:, 0], groups):
        keys = list(res[grp])
        Z = np.zeros((len(keys), len(GRID)))
        for i, k in enumerate(keys):
            x = np.asarray(res[grp][k]["values"])
            kde = np.exp(-0.5 * ((GRID[None, :] - x[:, None]) / BW) ** 2).sum(0)
            Z[i] = kde / kde.max()
        ax.imshow(Z, aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest",
                  extent=[GRID[0], GRID[-1], len(keys) - 0.5, -0.5])
        for i, k in enumerate(keys):
            r = res[grp][k]
            w = r["win_um"]
            ax.plot([-w, -w], [i - 0.45, i + 0.45], color=MUTED, lw=0.8, ls=":")
            ax.plot([w, w], [i - 0.45, i + 0.45], color=MUTED, lw=0.8, ls=":")
            ax.plot(r["ci"], [i, i], color="#c2410c", lw=2.2, solid_capstyle="round")
            ax.plot([r["median"]], [i], "o", ms=4.5, mfc="#c2410c", mec="white", mew=1)
            if r["at_window_edge"] >= 0.2:
                ax.text(GRID[-1] - 0.3, i, f"{100 * r['at_window_edge']:.0f}% at limit", ha="right",
                        va="center", fontsize=6.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([f"{DATASETS[k]['label']}  ({res[grp][k]['n_vol']}/{res[grp][k]['n']})"
                            for k in keys])
        ax.set_title(f"{SHORT[grp]} ({EDGE[grp]})", loc="left", fontsize=9, color=INK)
        ax.set_xlim(GRID[0], GRID[-1])
        ax.tick_params(length=2)
    axes[-1, 0].set_xlabel("edge - annotated line, um per B-scan (+ = edge deeper, line on the bright side)")
    fig.suptitle("Spread within each annotation set: density of per-B-scan offsets (row-normalised).\n"
                 "Dot = median, bar = 95% bootstrap CI over volumes, dotted = +-6 px search limit, "
                 "(volumes/B-scans) after each name.", fontsize=7.5, color=MUTED, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(OUT, f"bootstrap_density{tag}.png"), dpi=140)


def plot_summary(res, tag):
    groups = [g for g in EDGE if g in res]
    keys = [k for k in DATASETS if any(k in res[g] for g in groups)]
    M = np.full((len(keys), len(groups)), np.nan)
    Q = np.full_like(M, np.nan)
    for j, g in enumerate(groups):
        for i, k in enumerate(keys):
            if k in res[g]:
                M[i, j] = res[g][k]["median"]
                Q[i, j] = res[g][k]["iqr"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.34 * len(keys) + 1.6))
    for ax, A, cmap, vmin, vmax, title, fmt in (
            (axes[0], M, DIV, -15, 15, "median edge - line, um  [95% CI]", "med"),
            (axes[1], Q, SEQ, 0, 15, "IQR over B-scans, um (spread within the set)", "iqr")):
        ax.imshow(np.ma.masked_invalid(A), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_facecolor("#f3f4f6")
        for i, k in enumerate(keys):
            for j, g in enumerate(groups):
                if np.isnan(A[i, j]):
                    continue
                r = res[g][k]
                s = (f"{r['median']:+.0f}\n[{r['ci'][0]:+.0f},{r['ci'][1]:+.0f}]" if fmt == "med"
                     else f"{r['iqr']:.0f}")
                dark = abs(A[i, j]) > 0.6 * vmax
                ax.text(j, i, s, ha="center", va="center", fontsize=6 if fmt == "med" else 7,
                        color="white" if dark else INK, linespacing=0.95)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([SHORT[g] for g in groups])
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([DATASETS[k]["label"] for k in keys] if ax is axes[0] else [])
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"bootstrap_summary{tag}.png"), dpi=140)


# ---------------------------------------------------------------- healthy vs all
def plot_compare(res_all, res_sub, tag_out, sub_name="healthy only"):
    """Median and 95% CI per annotation set, all volumes vs a subset, one panel per surface."""
    groups = [g for g in EDGE if g in res_sub]
    nrow = [len(res_sub[g]) for g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(8, 0.3 * sum(nrow) + 0.9 * len(groups)),
                             gridspec_kw=dict(height_ratios=nrow), squeeze=False)
    for ax, g in zip(axes[:, 0], groups):
        keys = list(res_sub[g])
        for i, k in enumerate(keys):
            for r, col, dy, lab in ((res_all.get(g, {}).get(k), "#9aa3b2", -0.17, "all volumes"),
                                    (res_sub[g][k], "#2b5fae", 0.17, sub_name)):
                if r is None:
                    continue
                ax.plot(r["ci"], [i + dy] * 2, color=col, lw=2.4, solid_capstyle="round")
                ax.plot([r["median"]], [i + dy], "o", ms=5, mfc=col, mec="white", mew=1,
                        label=lab if (i == 0 and ax is axes[0, 0]) else None)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([f"{DATASETS[k]['label']}  ({res_sub[g][k]['n_vol']} healthy vols)" for k in keys])
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_xlim(-16, 17)
        ax.grid(axis="x", color="#e3e6eb", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{SHORT[g]} ({EDGE[g]})", loc="left", fontsize=9, color=INK)
    axes[0, 0].legend(loc="lower right", fontsize=7, frameon=False)
    axes[-1, 0].set_xlabel("edge - annotated line, um: median and 95% bootstrap CI over volumes")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"bootstrap_compare{tag_out}.png"), dpi=140)


# ---------------------------------------------------------------- by device
DEVICE = dict(OCTA500="RTVue XR", DOCTR_S="Spectralis", DOCTR_H="SELF-OCT (home)", A2A="Bioptigen",
              KIEL="Spectralis", HCMS="Spectralis", Chiu1="Spectralis", Chiu2="Spectralis",
              HEG="Spectralis", GOALS="unverified", OCT5k_1="Spectralis", OCT5k_2="Spectralis",
              OCT5k_3="Spectralis", ISF_M="Spectralis", ISF_S="Spectralis", OCTAVE="Spectralis",
              OCTAVE_T="Spectralis", AROI_L="Cirrus", AROI_inter="Cirrus", AROI_intra="Cirrus")
DEVICE_ORDER = ["Spectralis", "RTVue XR", "SELF-OCT (home)", "Bioptigen", "Cirrus", "unverified"]
DEVICE_COLOR = {"Spectralis": "#2b5fae", "RTVue XR": "#c2410c", "SELF-OCT (home)": "#2a9d8f",
                "Bioptigen": "#8a5cc2", "Cirrus": "#b8860b", "unverified": "#9aa3b2"}
# one annotation per dataset when pooling (second graders, repeats, alternative label versions and
# OCTAVE's labels on the HEGTian images would count the same images twice)
SECONDARY = {"Chiu2", "OCT5k_2", "OCT5k_3", "ISF_S", "AROI_inter", "AROI_intra", "OCTAVE_T"}


def pooled_device(res, rng):
    """Per device and surface: pooled median with a two-level bootstrap (data sets, then volumes)."""
    out = {}
    for g in EDGE:
        for dev in DEVICE_ORDER:
            sets = [k for k in res.get(g, {}) if DEVICE.get(k) == dev and k not in SECONDARY]
            if not sets:
                continue
            per = []
            for k in sets:
                x, v = np.asarray(res[g][k]["values"]), np.asarray(res[g][k]["vol"])
                uv, inv = np.unique(v, return_inverse=True)
                per.append([x[inv == j] for j in range(len(uv))])
            meds = np.empty(N_BOOT)
            for b in range(N_BOOT):
                pick_sets = rng.integers(0, len(per), len(per)) if len(per) > 1 else [0]
                xs = []
                for si in pick_sets:
                    vols = per[si]
                    # equal weight per data set: draw the same number of B-scans' worth of volumes
                    xs.append(np.concatenate([vols[j] for j in rng.integers(0, len(vols), len(vols))]))
                meds[b] = np.median(np.concatenate([rng.choice(x, 200) for x in xs]))
            set_meds = [res[g][k]["median"] for k in sets]
            out.setdefault(g, {})[dev] = dict(
                sets=sets, median=float(np.median(np.concatenate([rng.choice(np.asarray(res[g][k]["values"]), 2000)
                                                                   for k in sets]))),
                ci=[float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
                set_min=float(min(set_meds)), set_max=float(max(set_meds)),
                set_sd=float(np.std(set_meds, ddof=1)) if len(sets) > 1 else float("nan"))
    return out


def device_analysis(tag):
    res, _ = compute(tag)
    rng = np.random.default_rng(1)
    pooled = pooled_device(res, rng)
    lines = ["Conditioned on OCT device. Pooled = one annotation per data set, equal weight per set; "
             "95% CI from a two-level bootstrap (data sets, then volumes), so it includes the disagreement "
             "between data sets of the same device. um, + = edge deeper.",
             "surface | device | data sets | pooled median [95% CI] | range of set medians | SD of set medians"]
    for g in EDGE:
        for dev, r in pooled.get(g, {}).items():
            lines.append(f"{SHORT[g]} | {dev} | {len(r['sets'])} ({', '.join(r['sets'])}) | {r['median']:+.1f} "
                         f"[{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {r['set_min']:+.1f} .. {r['set_max']:+.1f} | "
                         f"{r['set_sd']:.1f}")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, f"bootstrap_device{tag}.txt"), "w").write(txt + "\n")
    json.dump(pooled, open(os.path.join(OUT, f"bootstrap_device{tag}.json"), "w"), indent=1)

    # figure: per surface, annotation sets grouped by device (dot + CI), pooled device estimate as a band
    groups = [g for g in EDGE if g in res]
    rows = {g: [k for dev in DEVICE_ORDER for k in res[g] if DEVICE.get(k) == dev] for g in groups}
    nrow = [len(rows[g]) for g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(8.5, 0.26 * sum(nrow) + 0.95 * len(groups)),
                             gridspec_kw=dict(height_ratios=nrow), squeeze=False)
    for ax, g in zip(axes[:, 0], groups):
        keys = rows[g]
        start = 0
        for dev in DEVICE_ORDER:
            ks = [k for k in keys if DEVICE.get(k) == dev]
            if not ks:
                continue
            col = DEVICE_COLOR[dev]
            p = pooled.get(g, {}).get(dev)
            if p:
                ax.fill_betweenx([start - 0.45, start + len(ks) - 0.55], p["ci"][0], p["ci"][1], color=col,
                                 alpha=0.14, lw=0)
                ax.plot([p["median"]] * 2, [start - 0.45, start + len(ks) - 0.55], color=col, lw=1, ls="--")
            for i, k in enumerate(ks):
                r = res[g][k]
                y = start + i
                ax.plot(r["ci"], [y, y], color=col, lw=2.2, solid_capstyle="round")
                ax.plot([r["median"]], [y], "o", ms=4.5, mfc=col if k not in SECONDARY else "white",
                        mec=col, mew=1.2)
            start += len(ks)
            if start < len(keys):
                ax.axhline(start - 0.5, color="#d9dde5", lw=0.8)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([f"{DATASETS[k]['label']}" for k in keys])
        for t, k in zip(ax.get_yticklabels(), keys):
            t.set_color(DEVICE_COLOR[DEVICE[k]])
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_xlim(-16, 17)
        ax.grid(axis="x", color="#e3e6eb", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{SHORT[g]} ({EDGE[g]})", loc="left", fontsize=9, color=INK)
    axes[-1, 0].set_xlabel("edge - annotated line, um.\nDot + bar: one annotation set (median, 95% CI); "
                           "open dot = second grader / label version, not pooled.\n"
                           "Dashed line + band: pooled device estimate and its two-level 95% CI.", fontsize=7.5)
    handles = [plt.Line2D([], [], color=DEVICE_COLOR[d], marker="o", lw=2, label=d) for d in DEVICE_ORDER]
    axes[0, 0].legend(handles=handles, loc="lower right", fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"bootstrap_device{tag}.png"), dpi=140)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="use the uncorrected index base")
    ap.add_argument("--subset", default=None, help="e.g. healthy: read all_surfaces_landmarks{tag}_healthy.json")
    ap.add_argument("--device", action="store_true", help="condition on the OCT device")
    a = ap.parse_args()
    tag = "" if a.raw else "_indexcorrected"
    if a.device:
        device_analysis(tag)
    elif a.subset:
        main(tag + "_" + a.subset)
        plot_compare(compute(tag)[0], compute(tag + "_" + a.subset)[0], tag + "_" + a.subset)
    else:
        main(tag)
