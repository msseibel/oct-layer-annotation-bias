"""Paper figure of the injected bias: shifted model S1 (assignments P1-P3 of -/0/+ 15.5 um), incl. held-out datasets.

Run names: S0 = native model, S1 = shifted model, S2b = random-shift control (S2, SP-0: earlier controls).
Reads the evaluation outputs:
  <eval>/per_volume.csv   evaluate_injection.py --out <eval>
  <probe>/report.md       probe_injection.py --out <probe> (mean p(j | x) of the held-out sets)
  <probe>/pjx_{test,ood}.npz  per-B-scan p(j | x) (optional): held-out volumes coloured by their argmax dataset

Panels P1, P2, P3: per dataset, the measured output shift Delta_hat = y_S0 - y_S1 (um, bias sign: + = the
model's line moved up) on TEST volumes (training datasets) or on the held-out datasets, with the injected
training shift beta_j (training datasets) or the similarity prediction sum_j p(j | x) beta_j (held-out sets).
Delta_hat per volume = mean over the annotated main slots of the per-volume median (fluid-free A-scans);
dataset value = mean over subjects, 95% cluster bootstrap over subjects (as the evaluation report).
Last panel: spread S (um) of S0, S1 (mean of P1-P3), S2 (same shifts drawn per volume, independent of the
dataset) and SP-0 (edge-referenced labels + a random style per B-scan and epoch, zero prompt), each control
with its own mixture expectation (the spread if the model averages over the shifts it cannot predict).

Run: python fig_s1_patterns.py --s1_eval <dir> --design v1|v2 [--s2_eval <dir>] [--sp0_eval <dir>]
                               [--control inj_S2b_d15p5_seed0] --probe <probe dir> --out <stem>
  Paper version: --design v2 --s1_eval <evaluation of S0 seeds 0/1, S1v2 P1-P3 and S2b, sets valid test ood ood2>
  --control inj_S2b_d15p5_seed0 --probe <probe dir>; no SP-0.
  v1 = an earlier cyclic design, v2 = six distinct orderings (the paper's).
"""
import argparse
import re
import textwrap
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAIN = ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "OB_RPE"]
TRAIN = [("octa500_6mm", "OCTA500 6mm"), ("octa500_3mm", "OCTA500 3mm"), ("doctr_spectralis", "DOCTR"),
         ("a2a", "A2A"), ("hcms", "HCMS"), ("oct5k", "OCT5k")]
HELD_BY_DESIGN = {
    "v1": [("heg", "HEG", "test"), ("aroi_lines", "AROI", "test"),
           ("chiu2015", "Chiu 2015, grader 1", "ood"), ("chiu2015_r2", "Chiu 2015, grader 2", "ood")],
    # v2: one row per held-out IMAGE set. Delta_hat = y(S0) - y(S1) does not use the labels, so
    # several label sets of the same images (Chiu graders, Isfahan manual / semi-auto, HEG / OCTAVE labels) would
    # repeat the row; one label set per image set only decides which lines are averaged.
    "v2": [("heg", "HEG", "test"), ("aroi_lines", "AROI", "test"), ("chiu2015", "Chiu 2015", "ood"),
           ("isfahan_manual", "Isfahan DME", "ood2"), ("octave", "OCTAVE", "ood2")]}
# GOALS left out (not in the paper): circumpapillary anatomy; the probe calls it OCTA500 6mm
# (0.64), but S1's shifts there (+2.7 / -6.4 / +3.9 um) do not follow that assignment.
# paper names: Chiu 2015 = DukeDME, A2A = DukeAMD
PAPER_NAMES = {"a2a": "DukeAMD", "chiu2015": "DukeDME", "octa500_6mm": "OCTA500 (6mm)", "octa500_3mm": "OCTA500 (3mm)",
               "doctr_spectralis": "DOCTR (Spectralis)", "heg": "HEG (Tian)", "isfahan_manual": "Isfahan"}
# DOCTR SELFF-OCT left out (not in the paper): S0 does not segment it (S0 seed pair differs by a
# median 19 um per volume, 10 of 20 volumes > 15 um), so bias transfer cannot be measured there.
HELD = HELD_BY_DESIGN["v1"]
# held-out volumes are coloured by the training dataset the probe assigns them to (mean over the volume's B-scans)
CONTROL_LABEL = {"inj_S2_d15p5_seed0": "S2 (same shifts, random per volume)",
                 "inj_S2b_d15p5_seed0": "S2b (same shifts, random per B-scan and epoch)"}
CLASS_COLOR = {"doctr_spectralis": "#CC79A7", "oct5k": "#8C6D1F", "hcms": "#7B4FBF", "octa500_6mm": "#17A2B8",
               "octa500_3mm": "#4D4D4D", "a2a": "#B8860B"}
EXPLAIN = (
    "Δ̂ = y(S0) − y(S1): depth of a line predicted by the reference model S0 (same network, trained on the unshifted "
    "native labels) minus the depth predicted by S1, in µm; + = S1's line lies higher. Grey line Δ̂ = 0: S1 agrees with "
    "S0, i.e. with S0's reproduction of the dataset's native lines; it is neither the manual annotation nor the image "
    "edge. Errors that S0 and S1 make alike cancel. Per volume: median over fluid-free A-scans, mean over the dataset's "
    "annotated main lines; per dataset: mean over subjects, 95% bootstrap CI over subjects. Training datasets: test "
    "split (subjects never seen in training). Held-out sets: expectation Σ_j q_j β_j, q_j = probability of training "
    "dataset j from a linear probe on the frozen features of S0 (one model), averaged over the set's B-scans (shares "
    "≥ 0.1 under the names); colour of a held-out volume = training dataset with the highest mean probability over its B-scans. Spread S = ½·E|B − B′| of the predicted depth distribution per A-scan, median per volume. "
    "Devices: OCTA500 RTVue, A2A Bioptigen, AROI Cirrus, all others Spectralis.")
RUNS_BY_DESIGN = {"v1": {p: f"inj_S1_{p}_d15p5_seed0" for p in ("P1", "P2", "P3")},
                  "v2": {p: f"inj_S1v2_{p}_d15p5_seed0" for p in ("P1", "P2", "P3")}}
RUNS = RUNS_BY_DESIGN["v1"]
S2 = "inj_S2_d15p5_seed0"
SP0 = "sp_zero_seed0"
BLUE, ORANGE, VERM, GREY, GREEN = "#0072B2", "#E69F00", "#D55E00", "#8a8a8a", "#009E73"
N_BOOT, SEED = 2000, 0
STAT = "mean"      # "median" (design v2): robust to the few failure volumes of Isfahan / OCTAVE


def per_volume(v, run, sset, ds, col="delta_um"):
    m = v[(v.run == run) & (v.set == sset) & (v.dataset == ds) & v.annotated & v.slot.isin(MAIN)]
    return m.groupby(["subject", "volume"]).agg(x=(col, "mean"), b=("beta_um", "first")).reset_index()


def expected_mixture_spread(s_ref, D=15.5):
    """S = 1/2 E|B - B'| of an equal mixture of {-D, 0, +D} around N(0, sigma^2), sigma = S_ref * sqrt(pi) (the Gaussian
    with the reference's S); the same formula as evaluate_injection.expected_spread_mixture (Monte-Carlo checked)."""
    if not np.isfinite(s_ref):
        return np.nan
    c, sd = np.array([-D, 0.0, D]), np.sqrt(2.0) * s_ref * np.sqrt(np.pi)
    mu = (c[:, None] - c[None, :]).ravel()
    from math import erf
    ma = [sd * np.sqrt(2 / np.pi) * np.exp(-m ** 2 / (2 * sd ** 2)) + m * erf(m / (sd * np.sqrt(2))) for m in mu]
    return float(0.5 * np.mean(ma))


def subj_mean_ci(g, rng):
    s = g.groupby("subject").x.mean().to_numpy()
    if len(s) == 0:
        return np.nan, (np.nan, np.nan)
    f = np.median if STAT == "median" else np.mean
    boots = [f(s[rng.integers(0, len(s), len(s))]) for _ in range(N_BOOT)]
    return float(f(s)), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def probe_means(path):
    """mean p(j | x) per held-out set from the probe report's assignment table."""
    txt = open(path).read()
    sec = txt.split("## Assignment of the evaluation-only sets")[1].split("##")[0]
    rows = [r for r in sec.splitlines() if r.startswith("|")]
    cols = [c.strip() for c in rows[0].strip("|").split("|")][2:]
    out = {}
    for r in rows[2:]:
        c = [x.strip() for x in r.strip("|").split("|")]
        out[c[0]] = {k: float(re.match(r"([0-9.]+)", x).group(1)) for k, x in zip(cols, c[2:])}
    return out, cols


def volume_assignment(probe_dir):
    """{(dataset, volume): (argmax class, mean p)} from the probe's per-B-scan p(j | x) (pjx_*.npz)."""
    out = {}
    for which in ("test", "ood", "ood2", "goals"):
        try:
            z = np.load(f"{probe_dir}/pjx_{which}.npz", allow_pickle=False)
        except FileNotFoundError:
            continue
        cl = [str(c) for c in z["classes"]]
        df = pd.DataFrame(z["p"], columns=cl)
        df["dataset"], df["volume"] = z["dataset"], z["volume"]
        for (d, vol), g in df.groupby(["dataset", "volume"]):
            m = g[cl].mean()
            out[(d, vol)] = (m.idxmax(), float(m.max()))
    return out


def main(eval_dir, probe_dir, out, s2_dir=None, sp0_dir=None, design="v1", note=None, control=S2, probe_text=None,
         heldout_expectation=None):
    """design v2 = paper version: no caption in the image (it goes into the paper), no "S1v2"
    in the titles, paper dataset names, S as a formula under the spread panel. probe_text / heldout_expectation
    (default: off in v2, on in v1) show the probe shares under the held-out names and the expectation
    sum_j q_j beta_j; off, the held-out rows rely on the colour of the volume dots (probe argmax) only."""
    global RUNS, HELD, STAT
    RUNS = RUNS_BY_DESIGN[design]
    HELD = HELD_BY_DESIGN[design]
    STAT = "median" if design == "v2" else "mean"
    paper = design == "v2"
    probe_text = (not paper) if probe_text is None else probe_text
    heldout_expectation = (not paper) if heldout_expectation is None else heldout_expectation
    name = (lambda k, lab: PAPER_NAMES.get(k, lab)) if paper else (lambda k, lab: lab)
    explain = EXPLAIN.replace("per dataset: mean over subjects", f"per dataset: {STAT} over subjects")
    rng = np.random.default_rng(SEED)
    v = pd.read_csv(f"{eval_dir}/per_volume.csv")
    v2s = pd.read_csv(f"{s2_dir or eval_dir}/per_volume.csv")
    vsp = pd.read_csv(f"{sp0_dir}/per_volume.csv") if sp0_dir else None
    esp = pd.read_csv(f"{sp0_dir}/sp0_expected.csv") if sp0_dir else None
    pj, cls = probe_means(f"{probe_dir}/report.md")
    vassign = volume_assignment(probe_dir)
    rows = [(k, lab, "test", True) for k, lab in TRAIN] + [(k, lab, s, False) for k, lab, s in HELD]
    y = {}
    pos = 0.0
    for k, lab, s, tr in rows:
        if not tr and k == HELD[0][0]:
            pos += 0.8                              # gap before the held-out block
        y[k] = pos
        pos += 1.0
    ytr_end = y[TRAIN[-1][0]] + 0.5
    yho_start, yho_end = y[HELD[0][0]] - 0.5, y[HELD[-1][0]] + 0.5

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 5.0 if paper else 6.4), sharey=True,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 0.95], wspace=0.08))
    for ax, (pname, run) in zip(axes[:3], RUNS.items()):
        ax.axhspan(yho_start, yho_end, color="0.94", zorder=0)
        ax.axvline(0, color="0.6", lw=0.8, zorder=1)
        betas = {k: per_volume(v, run, "test", k).b.iloc[0] for k, _ in TRAIN}
        for k, lab, s, tr in rows:
            g = per_volume(v, run, s, k)
            if g.empty:
                continue
            jit = (rng.random(len(g)) - 0.5) * 0.36
            if tr or not vassign:
                ax.plot(g.x, y[k] + jit, "o", ms=2.0, color=GREY, alpha=0.35, mew=0, zorder=2)
            else:
                col = [CLASS_COLOR.get(vassign.get((k, vol), ("", 0))[0], GREY) for vol in g.volume]
                ax.scatter(g.x, y[k] + jit, s=9, c=col, alpha=0.85, linewidths=0, zorder=2)
            if tr:
                exp = betas[k]
            else:
                exp = sum(pj[k].get(c, 0.0) * betas[c] for c in cls) if heldout_expectation else None
            if exp is not None:
                ax.plot(exp, y[k], "D", ms=8.5, mfc="none", mec=ORANGE, mew=1.6, zorder=3)
            m, (lo, hi) = subj_mean_ci(g, rng)
            ax.plot([lo, hi], [y[k], y[k]], color=BLUE, lw=2.2, zorder=4, solid_capstyle="round")
            ax.plot(m, y[k], "o", ms=5.5, color=BLUE, mec="white", mew=0.7, zorder=5)
        pat = "  ".join(f"{'+' if betas[k] > 0 else ('−' if betas[k] < 0 else '0')}" for k, _ in TRAIN)
        ax.set_title(f"assignment {pname[1:]}" if paper else f"S1 pattern {pname}", fontsize=10)
        ax.set_xlim(-24, 24)
        ax.set_xticks([-15.5, 0, 15.5])
        ax.set_xticklabels(["−15.5", "0", "+15.5"], fontsize=8)
        if pname == "P2":                           # one x label, centred under the three pattern panels
            ax.set_xlabel("output shift β̂ of the shifted model (µm)" if paper else
                          "output shift Δ̂ = y(S0) − y(S1) (µm)", fontsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # spread panel
    ax = axes[3]
    ax.axhspan(yho_start, yho_end, color="0.94", zorder=0)
    for k, lab, s, tr in rows:
        ref = per_volume(v, RUNS["P1"], s, k, "spread_ref_um")
        s1 = pd.concat([per_volume(v, r, s, k, "spread_um") for r in RUNS.values()])
        s2 = per_volume(v2s, control, s, k, "spread_um")
        vals = [subj_mean_ci(gg, rng)[0] for gg in (ref, s1, s2)]
        ax.plot(vals[0], y[k] - 0.3, "o", ms=5, color=GREY, zorder=3)
        ax.plot(vals[1], y[k] - 0.1, "o", ms=5, color=BLUE, zorder=3)
        ax.plot(vals[2], y[k] + 0.1, "s", ms=5, color=VERM, zorder=3)
        if vsp is not None:
            sp = per_volume(vsp, SP0, s, k, "spread_um")
            if not sp.empty:
                ax.plot(subj_mean_ci(sp, rng)[0], y[k] + 0.3, "D", ms=5, color=GREEN, zorder=3)
            e = esp[(esp.set == s) & (esp.dataset == k)].spread_expected_um.mean()
            if np.isfinite(e):
                ax.plot(e, y[k] + 0.3, "D", ms=8, mfc="none", mec=GREEN, mew=1.2, zorder=2)
    # Expectation per (volume, line) from that volume's S0 spread, then aggregated like the measured markers
    # (not from the dataset's MEAN S0 spread, which a few failure volumes of Isfahan / OCTAVE inflate).
    v2s = v2s.copy()
    v2s["spread_exp_um"] = [expected_mixture_spread(x) for x in v2s.spread_ref_um]
    for k, lab, s, tr in rows:
        e = subj_mean_ci(per_volume(v2s, control, s, k, "spread_exp_um"), rng)[0]
        if np.isfinite(e):
            ax.plot(e, y[k] + 0.1, "s", ms=8, mfc="none", mec=VERM, mew=1.2, zorder=2)
    ax.set_xlim(0, 10)
    ax.set_title("spread" if paper else "spread S of the predicted\ndepth distribution", fontsize=10)
    ax.set_xlabel("S = ½·E|B − B′| (µm)" if paper else "S (µm)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # y labels, block labels, legends
    a0 = axes[0]
    a0.set_yticks([y[k] for k, *_ in rows])
    a0.set_ylim(pos - 0.4, -0.6)
    labels = []
    for k, lab, s_, tr in rows:
        if tr or not probe_text:
            labels.append(name(k, lab))
        else:
            sh = sorted(((q, c) for c, q in pj[k].items() if q >= 0.1), reverse=True)
            labels.append(name(k, lab) + "\nprobe: " + ", ".join(f"{dict(TRAIN)[c]} {q:.2f}".replace(" 0.", " .") for q, c in sh))
    a0.set_yticklabels(labels, fontsize=8.5)
    for t in a0.get_yticklabels()[len(TRAIN):]:
        t.set_fontsize(7.8 if probe_text else 8.5)
    a0.text(-23.5, yho_start - 0.06, "held out (never trained on)", fontsize=7.5, color="0.3",
            va="bottom", ha="left", style="italic")

    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], marker="D", ls="", ms=8, mfc="none", mec=ORANGE, mew=1.6,
                 label=("expected: injected shift β_j (training datasets) /\nΣ_j q_j β_j (held-out sets)"
                        if heldout_expectation else r"injected shift $\beta_j$")),
          Line2D([], [], marker="o", ls="-", ms=5.5, color=BLUE, lw=2.2,
                 label=(f"measured β̂: {STAT} over subjects, 95% CI" if paper else f"measured Δ̂: {STAT} over subjects, 95% CI")),
          Line2D([], [], marker="o", ls="", ms=3, color=GREY, alpha=0.6, label="single volumes")]
    if vassign:
        used = sorted({vassign[(k, v_)][0] for k, *_ in HELD for v_ in v[v.dataset == k].volume.unique()
                       if (k, v_) in vassign}, key=[c for c, _ in TRAIN].index)
        hc = [Line2D([], [], marker="o", ls="", ms=3.5, color=CLASS_COLOR[c],
                     label=(name(c, dict(TRAIN)[c]) if paper else f"held-out volume → {dict(TRAIN)[c]}"))
              for c in used]
        if not paper:
            h1 += hc
    # paper: plain model names, no S0/S1/S2b
    ctrl = CONTROL_LABEL.get(control, control)
    h2 = [Line2D([], [], marker="o", ls="", ms=5, color=GREY,
                 label="native model" if paper else "S0 (native labels)"),
          Line2D([], [], marker="o", ls="", ms=5, color=BLUE,
                 label="shifted model (mean over assignments)" if paper else "S1 (dataset-tied, mean P1–P3)"),
          Line2D([], [], marker="s", ls="", ms=5, color=VERM, label="random-shift control" if paper else ctrl),
          Line2D([], [], marker="s", ls="", ms=8, mfc="none", mec=VERM, mew=1.2,
                 label="control, expected if it averages the shifts" if paper
                 else f"{ctrl.split(' ')[0]} expected if the model averages")]
    if vsp is not None:
        h2 += [Line2D([], [], marker="D", ls="", ms=5, color=GREEN,
                      label="SP-0 (random style per B-scan and epoch)"),
               Line2D([], [], marker="D", ls="", ms=8, mfc="none", mec=GREEN, mew=1.2,
                      label="SP-0 expected if the model averages")]
    if paper:                                       # caption goes into the paper (figures/s1v2_patterns_caption.tex)
        fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.1, 0.0), ncol=1, fontsize=7.3, frameon=False)
        if vassign:
            fig.legend(handles=hc, loc="lower left", bbox_to_anchor=(0.36, 0.0), ncol=2, fontsize=7.3, frameon=False,
                       title="held-out volume, most similar training dataset:", title_fontsize=7.3, alignment="left")
        fig.legend(handles=h2, loc="lower right", bbox_to_anchor=(0.995, 0.0), ncol=1, fontsize=7.2, frameon=False)
        fig.subplots_adjust(left=0.135, right=0.985, top=0.85, bottom=0.27)
        x0, x1 = axes[0].get_position().x0, axes[2].get_position().x1      # group title over the three shift panels
        fig.text((x0 + x1) / 2, 0.935, r"Label shift $\beta_j$ injected per training dataset: three assignments",
                 ha="center", va="center", fontsize=10.5)
    else:
        fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.155, 0.155), ncol=3, fontsize=7.3, frameon=False)
        fig.legend(handles=h2, loc="lower right", bbox_to_anchor=(0.995, 0.155), ncol=1, fontsize=7.2, frameon=False)
        fig.text(0.005, 0.03, textwrap.fill(explain, 205), fontsize=6.6, color="0.15", ha="left", va="bottom", linespacing=1.35)
        fig.subplots_adjust(left=0.165, right=0.985, top=0.93, bottom=0.39)
    if note:
        fig.text(0.005, 0.005, note, fontsize=6.5, color="0.4", ha="left", va="bottom")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=220)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1_eval", required=True)
    ap.add_argument("--design", default="v1", choices=["v1", "v2"])
    ap.add_argument("--s2_eval", default=None, help="evaluation dir holding the control run (default: --s1_eval)")
    ap.add_argument("--control", default=S2, help="control run of the spread panel: inj_S2_d15p5_seed0 (v1 figure) or "
                    "inj_S2b_d15p5_seed0 (S2b, the paper figure)")
    ap.add_argument("--sp0_eval", default=None, help="evaluation dir of SP-0 with sp0_expected.csv")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default=None, help="small footnote, e.g. 'preliminary'")
    ap.add_argument("--probe_text", type=int, default=None, help="1/0: probe shares under the held-out names "
                    "(default: on in v1, off in v2)")
    ap.add_argument("--heldout_expectation", type=int, default=None, help="1/0: diamonds sum_j q_j beta_j on the held-out "
                    "rows (default: on in v1, off in v2)")
    a = ap.parse_args()
    opt = lambda x: None if x is None else bool(x)
    main(a.s1_eval, a.probe, a.out, a.s2_eval, a.sp0_eval, a.design, a.note, a.control, opt(a.probe_text),
         opt(a.heldout_expectation))
