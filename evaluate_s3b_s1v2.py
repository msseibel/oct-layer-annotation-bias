"""Dataset ID as input: the ID model (S3b) trained on native and on shifted (S1v2) labels.

Run names: S0 = native model, S1v2 P1-P3 = shifted model (assignments P1-P3), S3b = ID model (one-hot dataset ID,
FiLM), S3b-S1v2 P = ID model trained on the shifted labels of assignment P.

Question: on held-out images, does a dataset ID given as input decide which injected shift the output carries,
instead of image similarity? Readouts from the siMAD decomposition of a difference e between two line sets on the
same A-scans, as the paper's siMAD and ranking_metrics.py: offset c = the shift that
minimises the subject-weighted MAD (weighted median of e, each A-scan weighted 1 / (n_subjects * n_volumes(subject) *
n_ascans(volume))); siMAD, MAD, F20 = mean over subjects of the mean over their volumes of the per-volume mean of
|e - c|, |e|, [|e - c| > 20 um].

Runs: S3b-S1v2 P1-P3 and S3b native; a second S3b native run of the same config trained on another machine
(--s3b_native_v100, platform check); S0 seeds 0 / 1 (floor of R2); S1v2 P1-P3 (contrast of R1).

  R1 (primary)  c of y(S3b, k) - y(S3b-S1v2 P, k) on every image, every prompted ID k, every P (expected +beta_k^P).
                Training sets: slope of c on beta_k^P per (dataset, slot): pass slope in [0.9, 1.1] and R2 >= 0.95.
                Held-out sets: c = a + b_beta beta_k^P + b_s s^P(X), s^P(X) = sum_j q_j(X) beta_j^P (S0 probe, probe_injection.py);
                pass: 95% CIs of b_beta inside [0.9, 1.1] and of b_s inside [-0.1, 0.1] (cluster bootstrap over
                subjects). Contrast (no criterion): c of y(S0) - y(S1v2 P) fitted on s^P alone.
  R2            siMAD of the same difference; per training dataset, mean over (k, P) and slots;
                pass <= 1.5 x siMAD of y(S0 seed 0) - y(S0 seed 1). Platform: the two S3b native runs.
  R3            own ID on the own dataset's test split against the native labels: siMAD(S3b-S1v2 P) <= 1.25 x
                siMAD(S0 seed 0) per training dataset (mean over the annotated main slots); MAD and c reported.
  R4            F20 (computed, no criterion, not for the paper); OCTA500 6mm split NORMAL vs other diagnoses.
  V1 input      S3b-S1v2 P under every ID on X's images against X's native labels: MAD and siMAD per k.

Columns: retina present (the dataset's first and last line annotated), fluid-free (Chiu fluid file), main slots
annotated by the image set X and, for a prompted ID k, by k (a line a set does not annotate is unconstrained).
Units: um on the common grid (per B-scan axial um per crop px). Evaluation v2: image-placed crop, all B-scans.

Stages:
  predict  (GPU, one run per call)  --predict <run> --kind s3b|plain   -> <run>/eval_s3b/pred_<set>_<tag>.npz
  analyse  (CPU)                    all runs below                     -> --out: report.md + CSVs
  selftest (CPU, no data)           synthetic shifts: pure offset -> c = beta, siMAD = 0; slopes 1
Usage (from the repo root):
  python evaluate_s3b_s1v2.py --predict outputs/inj7/inj_S3b_S1v2_P1_seed0/<ts> --kind s3b      # GPU
  python evaluate_s3b_s1v2.py --analyse \
      --s3b_p <P1> <P2> <P3> --s3b_native <run> --s3b_native_v100 <second run> --s0 <s0> --s0b <s0 seed 1> \
      --s1v2 <P1> <P2> <P3> --probe outputs/probe --out outputs/id_model
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

SETS = ("test", "ood")                 # ID test splits + HEG, AROI (test_only / eval_only); Chiu graders (ood)
MAIN = ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "OB_RPE"]
QUANT = 100.0
F_TAU = 20.0
HELD_OUT_SKIP = {"chiu2015_r2"}        # same images as chiu2015: R1 / R2 use one label set per image set
R1_SLOPE, R1_R2, R1_BS = (0.9, 1.1), 0.95, 0.1
R2_RATIO, R3_RATIO = 1.5, 1.25


# ---------------------------------------------------------------------------------------------
# core statistics (also used by the self-test)
# ---------------------------------------------------------------------------------------------
def decompose(e):
    """offset c = median, siMAD = mean |e - c|, F20, MAD = mean |e| of a 1-D array of differences (um)."""
    e = e[np.isfinite(e)]
    if e.size == 0:
        return dict(c=math.nan, simad=math.nan, f20=math.nan, mad=math.nan, n=0)
    c = float(np.median(e))
    r = np.abs(e - c)
    return dict(c=c, simad=float(r.mean()), f20=float((r > F_TAU).mean()), mad=float(np.abs(e).mean()), n=int(e.size))


def wmedian(e, vcode, subj_of_vol):
    """= ranking_metrics.min_mad_shift: the c minimising mean_subjects mean_volumes mean_ascans |e - c|."""
    if e.size == 0:
        return math.nan
    n_a = np.bincount(vcode, minlength=len(subj_of_vol))
    has = n_a > 0
    n_v = np.bincount(subj_of_vol[has], minlength=subj_of_vol.max() + 1)
    w = 1.0 / (np.count_nonzero(n_v) * n_v[subj_of_vol[vcode]] * n_a[vcode])
    o = np.argsort(e, kind="stable")
    cw = np.cumsum(w[o])
    return float(e[o][np.searchsorted(cw, 0.5 * cw[-1])])


def decompose_groups(groups, c=None):
    """groups: list over subjects of lists over their volumes of 1-D arrays e (um); a subject may appear twice
    (bootstrap) and counts twice. Returns decompose's keys with the paper's aggregation (Eq. simad)."""
    groups = _clean(groups)
    if not groups:
        return dict(c=math.nan, simad=math.nan, f20=math.nan, mad=math.nan, n=0)
    if c is None:
        c = group_shift(groups, clean=False)

    def agg(f):
        return float(np.mean([np.mean([f(v).mean() for v in g]) for g in groups]))
    return dict(c=c, simad=agg(lambda v: np.abs(v - c)), f20=agg(lambda v: np.abs(v - c) > F_TAU),
                mad=agg(np.abs), n=int(sum(v.size for g in groups for v in g)))


def _clean(groups):
    groups = [[v[np.isfinite(v)] for v in g] for g in groups]
    return [g for g in ([v for v in g if v.size] for g in groups) if g]


def group_shift(groups, clean=True):
    """offset c of decompose_groups alone (the subject-weighted median; bootstrap)."""
    if clean:
        groups = _clean(groups)
    if not groups:
        return math.nan
    arrs = [v for g in groups for v in g]
    s_of_v = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    vcode = np.repeat(np.arange(len(arrs)), [len(v) for v in arrs])
    return wmedian(np.concatenate(arrs), vcode, s_of_v)


def ols(X, y):
    """least squares with intercept; returns (coefficients incl. intercept, R2)."""
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    sst = ((y - y.mean()) ** 2).sum()
    return coef, (1.0 - (res ** 2).sum() / sst) if sst > 0 else math.nan


def selftest():
    rng = np.random.default_rng(0)
    for beta in (-15.5, 0.0, 15.5):
        d = decompose(np.full(10000, beta))
        assert abs(d["c"] - beta) < 1e-9 and d["simad"] < 1e-9, d
        sig = 2.0
        d = decompose(beta + rng.normal(0, sig, 200000))
        assert abs(d["c"] - beta) < 0.05 and abs(d["simad"] - sig * math.sqrt(2 / math.pi)) < 0.05, d
    # weighted version: a constant shift is recovered exactly; one subject with many A-scans does not dominate
    g = [[np.full(1000, 5.0)], [np.full(10, -1.0)], [np.full(10, -1.0), np.full(10, 9.0), np.full(5, -1.0)]]
    d = decompose_groups(g)
    assert d["c"] == -1.0, d                       # subjects 1/3 each: -1 carries 1/3 + 2/9 > 1/2 (plain median: 5)
    assert abs(d["mad"] - (5 + 1 + (1 + 9 + 1) / 3) / 3) < 1e-9, d
    d = decompose_groups([[v + 7.0 for v in gg] for gg in g])
    assert d["c"] == 6.0, d
    betas = np.array([-15.5, 0, 15.5] * 6, float)
    coef, r2 = ols(betas[:, None], betas + rng.normal(0, 0.2, betas.size))
    assert abs(coef[1] - 1) < 0.05 and r2 > 0.99, (coef, r2)
    s = np.repeat([4.0, -2.0, 1.0], 6)                       # similarity term constant within a pattern
    c = 0.3 + 1.0 * betas + 0.0 * s + rng.normal(0, 0.2, betas.size)
    coef, _ = ols(np.column_stack([betas, s]), c)
    assert abs(coef[1] - 1) < 0.05 and abs(coef[2]) < 0.1, coef
    c = 0.3 + 0.0 * betas + 1.0 * s
    coef, _ = ols(np.column_stack([betas, s]), c)
    assert abs(coef[1]) < 1e-6 and abs(coef[2] - 1) < 1e-6, coef
    print("selftest passed: pure offset -> c = beta, siMAD = 0; Gaussian noise -> siMAD = sigma sqrt(2/pi); "
          "slope 1; joint fit separates beta_k from the similarity term")


# ---------------------------------------------------------------------------------------------
# stage 1: predictions
# ---------------------------------------------------------------------------------------------
def cache_path(run, which, tag):
    import evaluate_injection as ei                      # set `test`: evaluation v3 (every annotated B-scan)
    return os.path.join(run, "eval_s3b", f"pred_{which}_{ei.set_tag(tag, which)}.npz")


def predict(args):
    for run in args.predict:
        predict_one(args, run)


def predict_one(args, run):
    import torch
    import evaluate
    import evaluate_injection as ei
    import evaluate_style_prompt as es
    from omegaconf import OmegaConf
    run = run.rstrip("/")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = evaluate.load_model(run, evaluate.find_ckpt(run, args.ckpt), device)
    assert cfg.get("frame") == es.FRAME
    root = args.data_root or cfg["data_root"]
    tag = ei.ckpt_tag(args.ckpt, 0)
    tds = list(cfg["train_datasets"])
    if args.kind == "s3b":
        assert int(cfg["model"]["cond_dim"]) == len(tds), "not a dataset-conditioned run"
        prompts = {f"id_{d}": np.eye(len(tds), dtype=np.float32)[tds.index(d)] for d in tds}
    else:
        assert not int((cfg.get("model") or {}).get("cond_dim", 0) or 0), "conditioned run passed as plain"
        prompts = {"none": None}
    for which in args.sets:
        path = cache_path(run, which, tag)
        if os.path.exists(path) and not args.overwrite:
            print(f"[predict] {run} {which}: cached", flush=True)
            continue
        recs = es.records(cfg, which, root, 0, 0)                 # all B-scans
        H = cfg["image_height"]
        pos = {n: [] for n in prompts}
        com = {k: [] for k in ("gt", "um", "ck", "fluid")}
        with torch.no_grad():
            for b in es.loader(recs, cfg, args.batch_size, args.num_workers):
                img = b["img"].to(device)
                B = img.shape[0]
                assert not b["flipped"].any()
                com["gt"].append(b["gt_surface"].numpy())
                com["um"].append((b["axial_um"] / b["scale_h"]).numpy())
                com["ck"].append(img.double().flatten(1).sum(1).cpu().numpy())
                com["fluid"].append(b["fluid"].numpy().astype(bool))
                for n, v in prompts.items():
                    cond = None if v is None else torch.as_tensor(np.broadcast_to(v, (B, len(v))).copy(),
                                                                  dtype=torch.float32, device=device)
                    p = model(img, cond)["raw_positions"][:, es.MAIN_IDX].float().clamp(0, H - 1)
                    pos[n].append((p * QUANT).round().to(torch.int32).cpu().numpy().astype(np.uint16))
        gt = np.concatenate(com["gt"])
        ds = np.array([r["dataset"] for r in recs])
        out = {f"pos__{n}": np.concatenate(v) for n, v in pos.items()}
        out.update(gt=gt[:, es.MAIN_IDX].astype(np.float32), retina=es.retina_mask(gt, ds, H),
                   fluid=np.concatenate(com["fluid"]), um_per_px=np.concatenate(com["um"]).astype(np.float32),
                   checksum=np.concatenate(com["ck"]), dataset=ds, volume=np.array([r["volume"] for r in recs]),
                   slice_index=np.array([r["slice_index"] for r in recs]), H=np.int64(H),
                   prompts=np.array(list(prompts)), train_datasets=np.array(tds),
                   arm=np.array(str(OmegaConf.load(os.path.join(run, "config_resolved.yaml"))["arm"])))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, **out)
        os.replace(tmp, path)
        print(f"[predict] {run} {which}: {len(recs)} B-scans x {len(prompts)} prompts -> {path}", flush=True)


# ---------------------------------------------------------------------------------------------
# stage 2: analysis
# ---------------------------------------------------------------------------------------------
def frame_annot(ds):
    from simple_sdnet import frame
    return [s for s in MAIN if s in frame.FRAMES["iowa"]["lines"][ds]]


def subject_of(ds, vol):
    import evaluate_injection as ei
    return ei.subject_of_volume(ds, vol)


def betas_of(arm):
    ops = json.load(open(os.path.join(REPO, "data", "label_ops", f"{arm}.json")))
    return {d: float(v.get("beta_um", 0.0)) for d, v in ops["datasets"].items()}


def probe_means(path):
    """mean p(j | x) per evaluation-only set from the probe report (as fig_s1_patterns.py)."""
    txt = open(os.path.join(path, "report.md")).read()
    sec = txt.split("## Assignment of the evaluation-only sets")[1].split("##")[0]
    rows = [r for r in sec.splitlines() if r.startswith("|")]
    cols = [c.strip() for c in rows[0].strip("|").split("|")][2:]
    out = {}
    for r in rows[2:]:
        c = [x.strip() for x in r.strip("|").split("|")]
        out[c[0]] = {k: float(re.match(r"([0-9.]+)", x).group(1)) for k, x in zip(cols, c[2:])}
    return out


def load(run, which, tag):
    z = np.load(cache_path(run, which, tag), allow_pickle=False)
    return {k: z[k] for k in z.files}


class SetData:
    """one evaluation set: the shared B-scans of all runs, masks, subjects."""
    def __init__(self, caches, which):
        ref = next(iter(caches.values()))
        for name, P in caches.items():
            assert np.array_equal(P["volume"], ref["volume"]) and np.array_equal(P["slice_index"], ref["slice_index"]), name
            assert np.allclose(P["checksum"], ref["checksum"], rtol=1e-9), f"{which} {name}: inputs differ"
        self.which, self.P = which, caches
        self.ds, self.vol = ref["dataset"], ref["volume"]
        self.H = int(ref["H"])
        self.gt, self.um = ref["gt"], ref["um_per_px"]
        self.lab_ok = (ref["gt"] > 0) & (ref["gt"] < self.H)
        self.base = ref["retina"] & ~ref["fluid"]                                   # (N, W)
        self.subj = np.array([f"{d}:{subject_of(d, v)}" for d, v in zip(self.ds, self.vol)])

    def pu(self, run, prompt, b, si):
        """predicted depth (um) of run under prompt, rows b, slot index si: (n, W)."""
        P = self.P[run]
        return P[f"pos__{prompt}"][b, si].astype(np.float32) / QUANT * P["um_per_px"][b, None]

    def label(self, b, si):
        return self.gt[b, si] * self.um[b, None]

    def cols(self, X, s, with_label=False):
        """(rows, mask (n, W)) of image set X, slot s."""
        b = np.nonzero(self.ds == X)[0]
        m = self.base[b].copy()
        if with_label:
            m &= self.lab_ok[b, MAIN.index(s)]
        return b, m


def per_subject(e, b, m, subj, vol):
    """{subject: [1-D array of e over the masked columns of each of its volumes]} for rows b."""
    out = {}
    sb, vb = subj[b], vol[b]
    for u in np.unique(sb):
        r = sb == u
        out[u] = [e[r & (vb == v)][m[r & (vb == v)]] for v in np.unique(vb[r])]
    return out


def dec(e, b, m, D):
    """decompose_groups of e (rows b, mask m) grouped by subject and volume (paper Eq. simad)."""
    return decompose_groups(list(per_subject(e, b, m, D.subj, D.vol).values()))


def boot_c(groups, rng, n_boot):
    keys = list(groups)
    arrs = [groups[k] for k in keys]
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(arrs), len(arrs))
        out[i] = np.median(np.concatenate([arrs[j] for j in pick]))
    return out


def fmt(x, d=2):
    return "–" if x is None or not np.isfinite(x) else f"{x:+.{d}f}" if d >= 0 else f"{x:.{-d}f}"


def analyse(a):
    import evaluate_injection as ei
    tag = ei.ckpt_tag(a.ckpt, 0)
    rng = np.random.default_rng(0)
    runs = dict(native=a.s3b_native, native_v100=a.s3b_native_v100, s0=a.s0, s0b=a.s0b,
                **{f"P{i + 1}": r for i, r in enumerate(a.s3b_p)}, **{f"S1v2_P{i + 1}": r for i, r in enumerate(a.s1v2)})
    pats = [f"P{i + 1}" for i in range(len(a.s3b_p))]
    sets = {w: SetData({k: load(r, w, tag) for k, r in runs.items()}, w) for w in a.sets}
    train = [str(d) for d in sets[a.sets[0]].P["P1"]["train_datasets"]]
    beta = {p: betas_of(str(sets[a.sets[0]].P[p]["arm"])) for p in pats}
    for p in pats:
        s1 = str(sets[a.sets[0]].P[f"S1v2_{p}"]["arm"])
        assert s1 == str(sets[a.sets[0]].P[p]["arm"]), f"S1v2 {p} arm {s1} differs from S3b-S1v2 {p}"
    q = probe_means(a.probe)
    os.makedirs(a.out, exist_ok=True)
    rows_c, rows_r1, rows_r1h, rows_r2, rows_r3, rows_v1, rows_plat = [], [], [], [], [], [], []

    # ---- R1 / R2 point estimates: pairwise differences for every (set, X, slot, k, P)
    groups = {}                                          # (X, s, k, P) -> per-subject arrays (held-out bootstrap)
    for w, D in sets.items():
        Xs = [x for x in dict.fromkeys(D.ds) if x not in HELD_OUT_SKIP]
        for X in Xs:
            held = X not in train
            for s in frame_annot(X):
                si = MAIN.index(s)
                b, m = D.cols(X, s)
                native = {k: D.pu("native", f"id_{k}", b, si) for k in train if s in frame_annot(k)}
                for k in train:
                    if s not in frame_annot(k):
                        continue
                    for p in pats:
                        e = native[k] - D.pu(p, f"id_{k}", b, si)                    # + = S3b-S1v2 line higher
                        st = dec(e, b, m, D)
                        rows_c.append(dict(set=w, dataset=X, held_out=held, slot=s, prompt=k, pattern=p,
                                           beta=beta[p].get(k, 0.0), **st))
                        if held:
                            groups[(X, s, k, p)] = per_subject(e, b, m, D.subj, D.vol)
                # platform: the two S3b native runs, same ID (all IDs annotating s)
                for k in train:
                    if s in frame_annot(k):
                        e = native[k] - D.pu("native_v100", f"id_{k}", b, si)
                        rows_plat.append(dict(set=w, dataset=X, slot=s, prompt=k, **dec(e, b, m, D)))
                # floor: S0 seed 0 - seed 1; contrast: S0 - S1v2 P
                y0 = D.pu("s0", "none", b, si)
                e = y0 - D.pu("s0b", "none", b, si)
                rows_r2.append(dict(set=w, dataset=X, slot=s, kind="floor_S0_seed_pair", **dec(e, b, m, D)))
                for p in pats:
                    e = y0 - D.pu(f"S1v2_{p}", "none", b, si)
                    rows_r2.append(dict(set=w, dataset=X, slot=s, kind=f"contrast_S0-S1v2_{p}", pattern=p, **dec(e, b, m, D)))
                    if held:
                        groups[(X, s, "S0-S1v2", p)] = per_subject(e, b, m, D.subj, D.vol)

    C = {(r["dataset"], r["slot"], r["prompt"], r["pattern"]): r for r in rows_c}

    # ---- R1 training sets: slope of c on beta per (X, slot)
    for X in train:
        for s in frame_annot(X):
            pts = [(C[(X, s, k, p)]["beta"], C[(X, s, k, p)]["c"]) for k in train for p in pats if (X, s, k, p) in C]
            x, y = np.array(pts).T
            coef, r2 = ols(x[:, None], y)
            ok = R1_SLOPE[0] <= coef[1] <= R1_SLOPE[1] and r2 >= R1_R2
            rows_r1.append(dict(dataset=X, slot=s, n_points=len(x), slope=coef[1], intercept=coef[0], r2=r2, pass_=ok))

    # ---- R1 held-out sets: joint fit with cluster bootstrap over subjects; contrast S0 - S1v2 on s alone
    held_sets = sorted({X for (X, *_r) in groups})
    for X in held_sets:
        for s in frame_annot(X):
            keys = [(k, p) for k in train for p in pats if (X, s, k, p) in groups]
            if not keys:
                continue
            sP = {p: sum(q[X].get(j, 0.0) * beta[p].get(j, 0.0) for j in train) for p in pats}
            xb = np.array([beta[p].get(k, 0.0) for k, p in keys])
            xs = np.array([sP[p] for k, p in keys])
            y = np.array([C[(X, s, k, p)]["c"] for k, p in keys])
            coef, r2 = ols(np.column_stack([xb, xs]), y)
            subjects = sorted(set().union(*[groups[(X, s, k, p)].keys() for k, p in keys]))
            bb, bs = [], []
            for _ in range(a.n_boot):
                pick = [subjects[i] for i in rng.integers(0, len(subjects), len(subjects))]
                yb = []
                for k, p in keys:
                    g = groups[(X, s, k, p)]
                    yb.append(group_shift([g[u] for u in pick if u in g]))
                cb, _ = ols(np.column_stack([xb, xs]), np.array(yb))
                bb.append(cb[1]); bs.append(cb[2])
            lo_b, hi_b = np.nanpercentile(bb, [2.5, 97.5])
            lo_s, hi_s = np.nanpercentile(bs, [2.5, 97.5])
            ok = (R1_SLOPE[0] <= lo_b and hi_b <= R1_SLOPE[1]) and (-R1_BS <= lo_s and hi_s <= R1_BS)
            yc = np.array([group_shift(list(groups[(X, s, "S0-S1v2", p)].values())) for p in pats])
            cc, r2c = ols(np.array([sP[p] for p in pats])[:, None], yc) if np.ptp([sP[p] for p in pats]) > 0 else (
                [math.nan, math.nan], math.nan)
            rows_r1h.append(dict(dataset=X, slot=s, n_points=len(keys), n_subjects=len(subjects), b_beta=coef[1],
                                 b_beta_lo=lo_b, b_beta_hi=hi_b, b_s=coef[2], b_s_lo=lo_s, b_s_hi=hi_s, r2=r2, pass_=ok,
                                 contrast_b_s=cc[1], contrast_r2=r2c,
                                 **{f"s_{p}": sP[p] for p in pats}, **{f"contrast_c_{p}": yc[i] for i, p in enumerate(pats)}))

    # ---- R2 per dataset (mean over (k, P) and slots), floor and verdict
    r2tab = []
    for X in [x for x in dict.fromkeys(r["dataset"] for r in rows_c)]:
        pair = [r["simad"] for r in rows_c if r["dataset"] == X]
        fl = [r["simad"] for r in rows_r2 if r["dataset"] == X and r["kind"] == "floor_S0_seed_pair"]
        f20 = [r["f20"] for r in rows_c if r["dataset"] == X]
        pl = [r for r in rows_plat if r["dataset"] == X]
        pm, fm = float(np.nanmean(pair)), float(np.nanmean(fl))
        r2tab.append(dict(dataset=X, held_out=X not in train, simad_pair=pm, simad_floor=fm, ratio=pm / fm,
                          pass_=(pm <= R2_RATIO * fm) if X in train else None, f20_pair=float(np.nanmean(f20)),
                          platform_c=float(np.nanmean([r["c"] for r in pl])),
                          platform_simad=float(np.nanmean([r["simad"] for r in pl]))))

    # ---- R3 (own ID, own test split, native labels) and V1 input (every ID, native labels)
    diag = {}
    spl = json.load(open(os.path.join(REPO, "data", "splits_injection_v1.json")))["datasets"]
    for X, v in spl.items():
        for subj, d in (v.get("diagnosis") or {}).items():
            diag[(X, str(subj))] = d
    for w, D in sets.items():
        for X in [x for x in dict.fromkeys(D.ds)]:
            for s in frame_annot(X):
                si = MAIN.index(s)
                b, m = D.cols(X, s, with_label=True)
                lab = D.label(b, si)
                if X in train:
                    cand = {"S0": ("s0", "none"), "S3b_native": ("native", f"id_{X}")}
                    cand.update({f"S3b_S1v2_{p}": (p, f"id_{X}") for p in pats})
                    for name, (run_, pr_) in cand.items():
                        e = D.pu(run_, pr_, b, si) - lab
                        rows_r3.append(dict(dataset=X, slot=s, model=name, **dec(e, b, m, D)))
                        if X == "octa500_6mm":
                            sub = np.array([subject_of(X, v) for v in D.vol[b]])
                            nrm = np.array([diag.get((X, u), "") == "NORMAL" for u in sub])
                            for lab_, sel in (("normal", nrm), ("other", ~nrm)):
                                d = dec(e[sel], b[sel], m[sel], D)
                                rows_r3.append(dict(dataset=f"{X}:{lab_}", slot=s, model=name, **d))
                for p in pats:
                    for k in train:
                        if s not in frame_annot(k):
                            continue
                        e = D.pu(p, f"id_{k}", b, si) - lab
                        rows_v1.append(dict(set=w, dataset=X, slot=s, pattern=p, prompt=k, beta=beta[p].get(k, 0.0),
                                            **dec(e, b, m, D)))

    r3tab = []
    for X in train:
        s0 = np.nanmean([r["simad"] for r in rows_r3 if r["dataset"] == X and r["model"] == "S0"])
        for name in ["S3b_native"] + [f"S3b_S1v2_{p}" for p in pats]:
            rr = [r for r in rows_r3 if r["dataset"] == X and r["model"] == name]
            sm = float(np.nanmean([r["simad"] for r in rr]))
            r3tab.append(dict(dataset=X, model=name, simad=sm, simad_S0=s0, ratio=sm / s0,
                              mad=float(np.nanmean([r["mad"] for r in rr])), c=float(np.nanmean([r["c"] for r in rr])),
                              f20=float(np.nanmean([r["f20"] for r in rr])),
                              pass_=(sm <= R3_RATIO * s0) if name.startswith("S3b_S1v2") else None))

    # ---- write
    import csv
    def wcsv(name, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(a.out, name), "w", newline="") as f:
            wr = csv.DictWriter(f, keys)
            wr.writeheader()
            wr.writerows(rows)
    for n, r in (("pair_offsets.csv", rows_c), ("r1_train.csv", rows_r1), ("r1_heldout.csv", rows_r1h),
                 ("r2_floor_contrast.csv", rows_r2), ("r2_summary.csv", r2tab), ("platform.csv", rows_plat),
                 ("r3.csv", rows_r3), ("r3_summary.csv", r3tab), ("v1_input.csv", rows_v1)):
        wcsv(n, r)

    L = ["# Dataset ID as input: ID model (S3b) on native and shifted (S1v2) labels", "",
         f"Checkpoint `{a.ckpt}`, evaluation v2 (image-placed crop; set test: v3, every annotated B-scan), sets "
         f"{', '.join(a.sets)}. Units um. Offset c = subject-weighted median, siMAD / MAD / F20 = mean over subjects of "
         "the mean over their volumes (siMAD), over fluid-free retina columns of the main slots annotated by "
         "the image set and the prompted ID.", ""]
    n_ok = sum(r["pass_"] for r in rows_r1)
    L += [f"## R1 training sets: slope of c on beta_k^P per (dataset, slot): {n_ok}/{len(rows_r1)} pass "
          f"(slope in [{R1_SLOPE[0]}, {R1_SLOPE[1]}], R2 >= {R1_R2})", "",
          "| dataset | slot | n | slope | intercept | R2 | pass |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['dataset']} | {r['slot']} | {r['n_points']} | {r['slope']:.3f} | {fmt(r['intercept'])} | "
          f"{r['r2']:.3f} | {'yes' if r['pass_'] else '**no**'} |" for r in rows_r1]
    n_ok = sum(r["pass_"] for r in rows_r1h)
    L += ["", f"## R1 held-out sets: c = a + b_beta beta_k + b_s s(X): {n_ok}/{len(rows_r1h)} pass "
          f"(CI of b_beta in [{R1_SLOPE[0]}, {R1_SLOPE[1]}], CI of b_s in [-{R1_BS}, {R1_BS}]); "
          f"contrast S0 - S1v2 fitted on s alone", "",
          "| set | slot | n | subjects | b_beta [95% CI] | b_s [95% CI] | R2 | pass | contrast b_s (R2) |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['dataset']} | {r['slot']} | {r['n_points']} | {r['n_subjects']} | {r['b_beta']:.3f} "
          f"[{r['b_beta_lo']:.3f}, {r['b_beta_hi']:.3f}] | {fmt(r['b_s'], 3)} [{fmt(r['b_s_lo'], 3)}, {fmt(r['b_s_hi'], 3)}] | "
          f"{r['r2']:.3f} | {'yes' if r['pass_'] else '**no**'} | {fmt(r['contrast_b_s'], 2)} ({fmt(r['contrast_r2'], -2)}) |"
          for r in rows_r1h]
    L += ["", f"## R2 the correction is a pure offset: siMAD of the pair vs the S0 seed pair (pass <= {R2_RATIO} x floor, "
          "training datasets); platform = the two S3b native runs", "",
          "| dataset | siMAD pair | floor | ratio | pass | F20 pair | platform c | platform siMAD |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['dataset']}{' (held out)' if r['held_out'] else ''} | {r['simad_pair']:.2f} | {r['simad_floor']:.2f} | "
          f"{r['ratio']:.2f} | {'–' if r['pass_'] is None else 'yes' if r['pass_'] else '**no**'} | {r['f20_pair']:.4f} | "
          f"{fmt(r['platform_c'])} | {r['platform_simad']:.2f} |" for r in r2tab]
    L += ["", f"## R3 no quality cost: own ID, own test split, native labels (pass siMAD <= {R3_RATIO} x S0)", "",
          "| dataset | model | siMAD | S0 siMAD | ratio | MAD | c | F20 | pass |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['dataset']} | {r['model']} | {r['simad']:.2f} | {r['simad_S0']:.2f} | {r['ratio']:.2f} | {r['mad']:.2f} | "
          f"{fmt(r['c'])} | {r['f20']:.4f} | {'–' if r['pass_'] is None else 'yes' if r['pass_'] else '**no**'} |"
          for r in r3tab]
    L += ["", "## R4 (computed, no criterion, not for the paper): OCTA500 6mm by diagnosis, own ID, native labels", "",
          "| subset | model | siMAD | F20 |", "|---|---|---|---|"]
    for sub in ("octa500_6mm:normal", "octa500_6mm:other"):
        for name in ["S0", "S3b_native"] + [f"S3b_S1v2_{p}" for p in pats]:
            rr = [r for r in rows_r3 if r["dataset"] == sub and r["model"] == name]
            if rr:
                L.append(f"| {sub} | {name} | {np.nanmean([r['simad'] for r in rr]):.2f} | "
                         f"{np.nanmean([r['f20'] for r in rr]):.4f} |")
    L += ["", "## V1 input (metric validation): S3b-S1v2 under every ID against the native labels, mean over (dataset, slot)",
          "", "| beta_k | MAD | siMAD | n |", "|---|---|---|---|"]
    for bv in (-15.5, 0.0, 15.5):
        rr = [r for r in rows_v1 if abs(r["beta"] - bv) < 1e-6]
        L.append(f"| {bv:+.1f} | {np.nanmean([r['mad'] for r in rr]):.2f} | {np.nanmean([r['simad'] for r in rr]):.2f} | {len(rr)} |")
    L += ["", "Files: pair_offsets.csv (every set, dataset, slot, ID, pattern), r1_train.csv, r1_heldout.csv, "
          "r2_floor_contrast.csv, r2_summary.csv, platform.csv, r3.csv, r3_summary.csv, v1_input.csv."]
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--predict", nargs="+", default=None, help="run folder(s) to predict (stage 1), all of --kind")
    ap.add_argument("--kind", choices=["s3b", "plain"], default="s3b")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--s3b_p", nargs="+", default=[])
    ap.add_argument("--s3b_native", default=None)
    ap.add_argument("--s3b_native_v100", default=None)
    ap.add_argument("--s0", default=None)
    ap.add_argument("--s0b", default=None)
    ap.add_argument("--s1v2", nargs="+", default=[])
    ap.add_argument("--probe", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.predict:
        predict(a)
    if a.analyse:
        selftest()
        analyse(a)


if __name__ == "__main__":
    main()
