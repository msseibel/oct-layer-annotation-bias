"""Dataset-identity probe of the injected-bias experiments and the similarity regression on held-out data.

1. Probe. Features of the S0 reference model (the taps of probe_dataset_id.py: encoder stages,
   decoder, U-Net output, head; per-channel mean and std, concatenated). A multinomial logistic
   regression (class-balanced, L2 chosen on the valid split) is trained to tell the six training
   datasets apart on train-split B-scans (--n_train per dataset, evenly spaced) and scored on the ID
   test split (balanced accuracy, 95% bootstrap over test volumes, confusion matrix). It gives
   p(j | x) for every B-scan of evaluate_injection's `test` and `ood` sets (same records, same crops:
   the input checksums are compared with the evaluation caches).

2. Similarity regression (needs evaluate_injection's caches of the reference and the S1 runs).
   Per B-scan and run: Delta_hat_b = median over the A-scans (retina present, fluid-free) of
   ref - run in um, per annotated main slot, then the mean over those slots. Predictors per B-scan:
     similarity  sum_j p(j | x) beta_j        (soft assignment to the training datasets)
     nearest     beta of argmax_j p(j | x)    (hard assignment)
     size_mix    sum_j w_j beta_j             (w_j = training draw probability; the same for every image)
     largest     beta of the dataset(s) with the largest draw probability (tie: mean)
   Pooled over the S1 runs, per evaluation dataset: OLS slope / intercept / R², and R² of the
   prediction itself (Delta_hat = predictor, no fit): 1 - SSE / SST.

Per-model probe (not in the paper): --features_run <S1 run> takes the features from that run instead of
S0; Delta_hat stays ref - run. With --runs <the same S1 run>, the similarity regression then asks whether the
model's shift follows its OWN dataset assignment. The paper uses the S0 probe (default).

Usage (GPU; after evaluate_injection.py has cached `test` and `ood` (and `ood2` with --sets ... ood2) for the runs):
  python probe_injection.py --ref outputs/inj7/inj_S0_seed0/<ts> --runs outputs/inj7/inj_S1v2_P1_d15p5_seed0/<ts> ... \
      --out outputs/probe
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from simple_sdnet import data, frame  # noqa: E402
import evaluate  # noqa: E402
import evaluate_injection as EI  # noqa: E402  (also aliases numpy._core for checkpoints written with numpy 2)
from probe_dataset_id import TAPS, L2_GRID, Tapper, fit_logreg, balanced_acc, boot_ci  # noqa: E402

EVAL_SETS = ("test", "ood")


@torch.no_grad()
def features(model, tapper, recs, cfg, batch_size, num_workers, device):
    size = (cfg["image_height"], cfg["image_width"])
    pipe = data.build_pipeline(False, data.load_label_ops("native"), size,
                               target_spacing_um=cfg.get("target_spacing_um"), frame_name=EI.FRAME, eval_crop="image")
    dl = DataLoader(data.BScanDataset(recs, pipe, train=False, seed=0, eval_seed="bscan"), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers)
    X, ck = [], []
    for i, b in enumerate(dl):
        img = b["img"].to(device)
        model(img)
        X.append(np.concatenate([tapper.out[t].cpu().numpy() for t in TAPS], axis=1).astype(np.float32))
        ck.append(img.double().flatten(1).sum(1).cpu().numpy())
        if i % 100 == 0:
            print(f"[features] batch {i}/{len(dl)}", flush=True)
    return np.concatenate(X), np.concatenate(ck)


def fit_probe(Xtr, ytr, Xva, yva, n_cls, device):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    z = lambda X: ((X - mu) / sd).astype(np.float32)  # noqa: E731
    best = None
    for l2 in L2_GRID:
        W, b = fit_logreg(z(Xtr), ytr, n_cls, l2, device)
        pv = (torch.as_tensor(z(Xva), device=device) @ W + b).argmax(1).cpu().numpy()
        acc = balanced_acc(yva, pv, n_cls)
        print(f"[probe] l2 {l2:g}: valid balanced accuracy {acc:.3f}", flush=True)
        if best is None or acc > best[0]:
            best = (acc, l2, W, b)
    acc, l2, W, b = best

    def proba(X):
        return torch.softmax(torch.as_tensor(z(X), device=device) @ W + b, dim=1).cpu().numpy()
    return proba, l2, acc


def per_bscan_delta(ref, P, slots):
    """(N, n_slots) per-B-scan median of (ref - run) in um over retina, fluid-free A-scans; NaN where
    the slot is not annotated by the B-scan's dataset."""
    H = int(ref["H"])
    gt = ref["gt"]
    lab_ok = (gt > 0) & (gt < H)
    fl = EI.fluid_of(ref)
    out = np.full((len(gt), len(slots)), np.nan)
    for ds in np.unique(ref["dataset"]):
        own = [g for g in frame.FRAMES[EI.FRAME]["lines"][ds] if g is not None]
        b = np.nonzero(ref["dataset"] == ds)[0]
        m = lab_ok[b, slots.index(own[0])] & lab_ok[b, slots.index(own[-1])] & ~fl[b]
        um = ref["um_per_px"][b][:, None]
        for k, g in enumerate(slots):
            if g not in own:
                continue
            d = np.where(m, (ref["pos"][b, k] - P["pos"][b, k]) * um, np.nan)
            with np.errstate(all="ignore"):
                out[b, k] = np.nanmedian(d, axis=1)
    return out


def fit_stats(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = dict(n=int(len(x)))
    sst = ((y - y.mean()) ** 2).sum() if len(y) else 0.0
    r["r2_direct"] = float(1 - ((y - x) ** 2).sum() / sst) if sst > 0 else math.nan
    r["mae_direct_um"] = float(np.abs(y - x).mean()) if len(y) else math.nan
    if len(x) >= 3 and np.ptp(x) > 0 and sst > 0:
        A = np.stack([x, np.ones_like(x)], 1)
        (s, c), *_ = np.linalg.lstsq(A, y, rcond=None)
        r.update(slope=float(s), intercept=float(c), r2_fit=float(1 - ((y - A @ [s, c]) ** 2).sum() / sst))
    else:
        r.update(slope=math.nan, intercept=math.nan, r2_fit=math.nan)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="S0 reference run (features and Delta_hat reference)")
    ap.add_argument("--runs", nargs="*", default=[], help="S1 runs for the similarity regression")
    ap.add_argument("--features_run", default=None,
                    help="run whose features the probe uses (default: --ref; per-model probe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--n_train", type=int, default=1000, help="train-split B-scans per dataset (evenly spaced)")
    ap.add_argument("--n_valid", type=int, default=300)
    ap.add_argument("--ood_splits", default=EI.OOD_SPLITS)
    ap.add_argument("--sets", nargs="+", default=["test", "ood"], choices=["test", "ood", "ood2", "goals"],
                    help="evaluation sets (ood2 = data/eval_ood_v2.json, goals = data/eval_goals_v1.json)")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=12)
    a = ap.parse_args()
    EVAL_SETS = tuple(a.sets)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    feat_run = a.features_run or a.ref
    model, cfg = evaluate.load_model(feat_run, evaluate.find_ckpt(feat_run, a.ckpt), device)
    if feat_run != a.ref:   # same family: same splits, datasets and pipeline as the reference
        from omegaconf import OmegaConf
        rcfg = OmegaConf.to_container(OmegaConf.load(os.path.join(a.ref, "config_resolved.yaml")), resolve=True)
        for key in ("train_datasets", "splits_json", "min_valid_frac", "image_height", "image_width",
                    "target_spacing_um", "sampling_alpha"):
            assert rcfg.get(key) == cfg.get(key), f"--features_run differs from --ref in {key}"
    root = a.data_root or cfg["data_root"]
    tapper = Tapper(model.net)
    train_ds = list(cfg["train_datasets"])
    classes = sorted(train_ds)
    spec = json.load(open(os.path.join(a.ref, "splits.json")))

    # -- probe training data
    sets = {}
    for split, n in (("train", a.n_train), ("valid", a.n_valid)):
        recs = []
        for ds in train_ds:
            recs += data.subsample_evenly(data.build_index(split, [ds], root, splits_json=cfg["splits_json"],
                                                           min_valid_frac=cfg["min_valid_frac"]), n)
        X, _ = features(model, tapper, recs, cfg, a.batch_size, a.num_workers, device)
        sets[split] = (X, np.array([classes.index(r["dataset"]) for r in recs]), recs)
        print(f"[probe] {split}: {len(recs)} B-scans", flush=True)
    # draw probabilities of the training datasets (train.py: n_bscans ** sampling_alpha)
    n_tr = {ds: len(data.build_index("train", [ds], root, splits_json=cfg["splits_json"],
                                     min_valid_frac=cfg["min_valid_frac"])) for ds in train_ds}
    w = {ds: n_tr[ds] ** cfg["sampling_alpha"] for ds in train_ds}
    w = {ds: v / sum(w.values()) for ds, v in w.items()}
    proba, l2, acc_va = fit_probe(sets["train"][0], sets["train"][1], sets["valid"][0], sets["valid"][1],
                                  len(classes), device)

    # -- p(j | x) on the evaluation sets, aligned with the evaluate_injection caches
    tag = EI.ckpt_tag(a.ckpt)          # evaluation v2 caches (image-placed crop, all B-scans)
    pj, meta = {}, {}
    for which in EVAL_SETS:
        recs, _ = EI.set_records(cfg, spec, which, root, 0, 0, a.ood_splits)
        X, ck = features(model, tapper, recs, cfg, a.batch_size, a.num_workers, device)
        ref = EI.load_pred(a.ref, which, tag)
        assert np.array_equal(ref["volume"], np.array([r["volume"] for r in recs]))
        assert np.allclose(ref["checksum"], ck, rtol=1e-9), f"{which}: inputs differ from the evaluation cache"
        pj[which] = proba(X)
        meta[which] = ref
        np.savez_compressed(os.path.join(a.out, f"pjx_{which}.npz"), p=pj[which], classes=np.array(classes),
                            dataset=ref["dataset"], volume=ref["volume"], slice_index=ref["slice_index"])
    # ID test accuracy
    ref_t, p_t = meta["test"], pj["test"]
    idm = np.isin(ref_t["dataset"], classes)
    yt = np.array([classes.index(d) for d in ref_t["dataset"][idm]])
    pt = p_t[idm].argmax(1)
    acc_te = balanced_acc(yt, pt, len(classes))
    ci = boot_ci(yt, pt, ref_t["volume"][idm], len(classes), np.random.default_rng(0))
    conf = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(conf, (yt, pt), 1)
    title = ("# Dataset-identity probe on the S0 reference (P5)" if feat_run == a.ref else
             "# Dataset-identity probe on an S1 model (per-model)")
    L = [title, "",
         f"Features of `{feat_run}` ({a.ckpt}); Delta_hat reference `{a.ref}`; features: {', '.join(TAPS)} (per-channel mean and std, concatenated); "
         f"probe trained on {a.n_train} train B-scans per dataset, L2 {l2:g} (valid balanced accuracy {acc_va:.3f}).", "",
         f"**ID test balanced accuracy {acc_te:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]** (chance {1 / len(classes):.3f}, "
         f"{idm.sum()} B-scans)", "", "Confusion (test, rows = true, columns = predicted):", "",
         "| | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for c, row in zip(classes, conf):
        L.append(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    L += ["", "## Assignment of the evaluation-only sets: mean p(j | x) [share of B-scans with argmax j]", "",
          "| dataset | n | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes)]
    for which in EVAL_SETS:
        ref = meta[which]
        for ds in [d for d in dict.fromkeys(ref["dataset"]) if d not in classes]:
            m = ref["dataset"] == ds
            mp, am = pj[which][m].mean(0), np.bincount(pj[which][m].argmax(1), minlength=len(classes)) / m.sum()
            L.append(f"| {ds} | {m.sum()} | " + " | ".join(f"{x:.2f} [{y:.2f}]" for x, y in zip(mp, am)) + " |")
    L.append("")

    # -- similarity regression
    if a.runs:
        slots = frame.slots(EI.FRAME)
        main_k = [slots.index(g) for g in frame.IOWA_MAIN]
        rows, by = [], {}
        for run in a.runs:
            info = EI.run_info(run)
            assert info["scenario"] == "S1", f"{run}: scenario {info['scenario']}"
            beta = {ds: float(info["ops"][ds].get("beta_um", 0.0)) for ds in train_ds}
            bvec = np.array([beta[c] for c in classes])
            top = max(w.values())
            largest = float(np.mean([beta[d] for d in train_ds if abs(w[d] - top) < 1e-9]))
            size_mix = float(sum(w[d] * beta[d] for d in train_ds))
            for which in EVAL_SETS:
                ref, P = meta[which], EI.load_pred(run, which, tag)
                assert np.array_equal(P["volume"], ref["volume"]) and np.allclose(P["checksum"], ref["checksum"], rtol=1e-9)
                D = per_bscan_delta(ref, P, slots)
                with np.errstate(all="ignore"):
                    y = np.nanmean(D[:, main_k], axis=1)
                pr = dict(similarity=pj[which] @ bvec, nearest=bvec[pj[which].argmax(1)],
                          size_mix=np.full(len(y), size_mix), largest=np.full(len(y), largest))
                for ds in dict.fromkeys(ref["dataset"]):
                    m = ref["dataset"] == ds
                    e = by.setdefault((which, ds), dict(y=[], run=[], **{k: [] for k in pr}))
                    e["y"].append(y[m]); e["run"] += [info["name"]] * int(m.sum())
                    for k, v in pr.items():
                        e[k].append(v[m])
                    rows += [dict(run=info["name"], set=which, dataset=ds, volume=v, slice_index=int(s), delta_um=float(dy),
                                  **{k: float(pr[k][i]) for k in pr})
                             for i, v, s, dy in zip(np.nonzero(m)[0], ref["volume"][m], ref["slice_index"][m], y[m])]
        EI.write_csv(os.path.join(a.out, "similarity_per_bscan.csv"), rows)
        L += ["## Similarity regression (S1 runs pooled): does Delta_hat follow sum_j p(j | x) beta_j?", "",
              f"Draw probabilities w_j: " + ", ".join(f"{d} {w[d]:.3f}" for d in train_ds) + ".", "",
              "Per B-scan Delta_hat (mean over the annotated main slots, fluid-free A-scans) against each "
              "predictor. R² direct = 1 - SSE/SST of Delta_hat = predictor (no fit); fit = OLS slope, R².", "",
              "| set | dataset | n B-scans | similarity: R² direct / slope / R² fit | nearest: R² direct / slope / R² fit "
              "| size_mix: R² direct | largest: R² direct / slope / R² fit |", "|---|---|---|---|---|---|---|"]
        srows = []
        for (which, ds), e in by.items():
            y = np.concatenate(e["y"])
            st = {k: fit_stats(np.concatenate(e[k]), y) for k in ("similarity", "nearest", "size_mix", "largest")}
            for k, r in st.items():
                srows.append(dict(set=which, dataset=ds, predictor=k, **r))
            f = lambda r: f"{r['r2_direct']:.2f} / {r['slope']:.2f} / {r['r2_fit']:.2f}"  # noqa: E731
            L.append(f"| {which} | {ds} | {st['similarity']['n']} | {f(st['similarity'])} | {f(st['nearest'])} | "
                     f"{st['size_mix']['r2_direct']:.2f} | {f(st['largest'])} |")
        EI.write_csv(os.path.join(a.out, "similarity.csv"), srows)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(ref=a.ref, features_run=feat_run, runs=a.runs, classes=classes, l2=l2, bal_acc_valid=acc_va, bal_acc_test=acc_te,
                   ci95=ci, confusion=conf.tolist(), draw_prob=w), open(os.path.join(a.out, "probe.json"), "w"), indent=1)
    print("\n".join(L))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
