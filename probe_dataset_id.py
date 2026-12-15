"""Linear probe: can a trained simple_sdnet re-identify the dataset a B-scan comes from?

The feature taps and the probe (TAPS, Tapper, fit_logreg, balanced_acc, boot_ci) are used by probe_injection.py,
the probe of the paper. Run on its own, this script measures how linearly decodable the dataset identity is from
the network's features, and how much of that the OCT training added on top of what the image itself and an
untrained network already carry.

Models: the given runs (best / last checkpoint) and two references of the same architecture that
never saw OCT labels: `imagenet_init` (ImageNet encoder, random decoder/head) and `random_init`.
Taps (forward hooks): encoder stages enc1..enc5, decoder output `dec`, U-Net output `unet` (64 ch,
input of the boundary head) and the boundary head's penultimate block `head` (32 ch), plus `concat`
(all of them). Every tap is reduced to per-channel mean and std over the B-scan (2C features). A
model-free baseline `pixels` uses the 22x20 average-pooled image plus a 32-bin intensity histogram.

Inputs are exactly what the network sees at validation: deterministic crop, resize to 352x320,
min-max rescaling (data.build_pipeline(train=False)), native labels.

Probe: multinomial logistic regression on standardised features, class-balanced loss, L2 strength
picked on the VALID split, scored on the TEST split. Splits are subject-disjoint, so the probe is
tested on volumes it never saw. Reported: balanced accuracy with a 95% cluster-bootstrap CI over test
volumes, and the chance level (1 / n_classes).

Tasks:
  dataset     all datasets of the runs (7-way)
  spectralis  the Spectralis datasets among themselves (DOCTR, HCMS, HEG, OCT5k): same device,
              different graders / sites -- the case that matters for re-identifying an annotation bias
  octa500     OCTA500 6mm vs 3mm (same device, separate annotation rounds)
  device      device (Spectralis / RTVueXR / Bioptigen): reference, expected to be easy

Usage (GPU):
    python probe_dataset_id.py --runs outputs/<run>/<ts> ... --splits_json data/splits_injection_v1.json --tag <tag>
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from evaluate import find_ckpt, load_model
from simple_sdnet import data, frame
from simple_sdnet.lit import SimpleSDNetModule

TAPS = ["enc1", "enc2", "enc3", "enc4", "enc5", "dec", "unet", "head"]
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def tasks_for(datasets):
    spec = [d for d in datasets if frame.DATASETS[d]["device"] == "Spectralis"]
    t = {"dataset": {d: d for d in datasets}}
    if len(spec) >= 2:
        t["spectralis"] = {d: d for d in spec}
    if {"octa500_6mm", "octa500_3mm"} <= set(datasets):
        t["octa500"] = {"octa500_6mm": "6mm", "octa500_3mm": "3mm"}
    t["device"] = {d: frame.DATASETS[d]["device"] for d in datasets}
    return t


def reference_model(cfg, weights, device, seed=0):
    cfg = json.loads(json.dumps(cfg))
    cfg["model"]["encoder_weights"] = weights
    torch.manual_seed(seed)
    return SimpleSDNetModule(cfg, cfg["val_datasets"]).to(device).eval()


class Tapper:
    """Forward hooks that pool every tap to per-channel (mean, std)."""

    def __init__(self, net):
        self.out = {}
        u = net.u_net
        u.encoder.register_forward_hook(self._enc)
        u.decoder.register_forward_hook(lambda m, i, o: self._put("dec", o))
        u.register_forward_hook(lambda m, i, o: self._put("unet", o))
        net.layer_predictor.model[-2].register_forward_hook(lambda m, i, o: self._put("head", o))

    @staticmethod
    def pool(x):
        x = x.float()
        return torch.cat([x.mean(dim=(2, 3)), x.std(dim=(2, 3))], dim=1)

    def _put(self, k, x):
        self.out[k] = self.pool(x)

    def _enc(self, m, i, o):
        for s in range(1, 6):                       # o[0] is the input itself
            self._put(f"enc{s}", o[s])


def pixel_features(img):
    pooled = F.adaptive_avg_pool2d(img, (22, 20)).flatten(1)
    hist = torch.stack([torch.histc(x, bins=32, min=0.0, max=1.0) / x.numel() for x in img])
    return torch.cat([pooled, hist], dim=1)


@torch.no_grad()
def extract(models, cfg, datasets, data_root, n_per_split, splits_json, batch_size, num_workers, device):
    size = (cfg["image_height"], cfg["image_width"])
    ops = data.load_label_ops("native")
    recs, split_of = [], []
    for split, n in n_per_split.items():
        for ds in datasets:
            r = data.subsample_evenly(data.build_index(split, [ds], data_root, splits_json=splits_json,
                                                       min_valid_frac=cfg["min_valid_frac"], cache_dir=None), n)
            recs += r
            split_of += [split] * len(r)
            print(f"[data] {split} {ds}: {len(r)} B-scans", flush=True)
    dset = data.BScanDataset(recs, data.build_pipeline(False, ops, size, target_spacing_um=cfg.get("target_spacing_um")), train=False, seed=0)
    dl = DataLoader(dset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    tappers = {k: Tapper(m.net) for k, m in models.items()}
    feats = {k: {t: [] for t in TAPS} for k in models}
    feats["pixels"] = {"pixels": []}
    idx = []
    for i, b in enumerate(dl):
        img = b["img"].to(device)
        for k, m in models.items():
            m(img)
            for t in TAPS:
                feats[k][t].append(tappers[k].out[t].cpu().numpy().astype(np.float32))
        feats["pixels"]["pixels"].append(pixel_features(img).cpu().numpy().astype(np.float32))
        idx.append(b["index"].numpy())
        if i % 50 == 0:
            print(f"[extract] batch {i}/{len(dl)}", flush=True)
    idx = np.concatenate(idx)
    feats = {k: {t: np.concatenate(v)[np.argsort(idx)] for t, v in d.items()} for k, d in feats.items()}
    for k in models:
        feats[k]["concat"] = np.concatenate([feats[k][t] for t in TAPS], axis=1)
    meta = dict(dataset=np.array([r["dataset"] for r in recs]), volume=np.array([r["volume"] for r in recs]),
                split=np.array(split_of))
    return feats, meta


def fit_logreg(X, y, n_cls, l2, device, iters=300):
    X = torch.as_tensor(X, device=device)
    y = torch.as_tensor(y, device=device)
    counts = torch.bincount(y, minlength=n_cls).float()
    w_cls = counts.sum() / (n_cls * counts.clamp(min=1))
    W = torch.zeros(X.shape[1], n_cls, device=device, requires_grad=True)
    b = torch.zeros(n_cls, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y, weight=w_cls) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def balanced_acc(y, p, n_cls):
    recalls = [np.mean(p[y == c] == c) for c in range(n_cls) if np.any(y == c)]
    return float(np.mean(recalls))


def boot_ci(y, p, vol, n_cls, rng, n_boot=500):
    """Cluster bootstrap over test volumes, resampled within each class (keeps every class present)."""
    per_cls = {c: np.unique(vol[y == c]) for c in range(n_cls) if np.any(y == c)}
    rows = {v: np.nonzero(vol == v)[0] for vs in per_cls.values() for v in vs}
    out = []
    for _ in range(n_boot):
        sel = np.concatenate([rows[v] for vs in per_cls.values() for v in rng.choice(vs, len(vs))])
        out.append(balanced_acc(y[sel], p[sel], n_cls))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def probe(X, meta, label_map, device, rng):
    keep = np.isin(meta["dataset"], list(label_map))
    classes = sorted(set(label_map.values()))
    y_all = np.array([classes.index(label_map[d]) if k else -1 for d, k in zip(meta["dataset"], keep)])
    sp = meta["split"]
    tr, va, te = [keep & (sp == s) for s in ("train", "valid", "test")]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = ((X - mu) / sd).astype(np.float32)
    best = None
    for l2 in L2_GRID:
        W, b = fit_logreg(Z[tr], y_all[tr], len(classes), l2, device)
        pv = (torch.as_tensor(Z[va], device=device) @ W + b).argmax(1).cpu().numpy()
        acc_v = balanced_acc(y_all[va], pv, len(classes))
        if best is None or acc_v > best[0]:
            best = (acc_v, l2, W, b)
    acc_v, l2, W, b = best
    pt = (torch.as_tensor(Z[te], device=device) @ W + b).argmax(1).cpu().numpy()
    yt = y_all[te]
    conf = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(conf, (yt, pt), 1)
    return dict(classes=classes, l2=l2, bal_acc_valid=acc_v, bal_acc_test=balanced_acc(yt, pt, len(classes)),
                ci95=boot_ci(yt, pt, meta["volume"][te], len(classes), rng), chance=1.0 / len(classes),
                n_test=int(te.sum()), confusion_test=conf.tolist())


def assign_holdout(X, meta, holdout, datasets, device):
    """Leave-one-out prediction: a probe trained on the remaining datasets
    (train split; L2 chosen on their valid split) classifies every extracted B-scan of `holdout`.
    Returns the share of the held-out B-scans assigned to each remaining dataset."""
    rest = [d for d in datasets if d != holdout]
    keep = np.isin(meta["dataset"], rest)
    classes = sorted(rest)
    y = np.array([classes.index(d) if k else -1 for d, k in zip(meta["dataset"], keep)])
    tr, va = keep & (meta["split"] == "train"), keep & (meta["split"] == "valid")
    ho = meta["dataset"] == holdout
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = ((X - mu) / sd).astype(np.float32)
    best = None
    for l2 in L2_GRID:
        W, b = fit_logreg(Z[tr], y[tr], len(classes), l2, device)
        pv = (torch.as_tensor(Z[va], device=device) @ W + b).argmax(1).cpu().numpy()
        acc = balanced_acc(y[va], pv, len(classes))
        if best is None or acc > best[0]:
            best = (acc, l2, W, b)
    acc, l2, W, b = best
    p = (torch.as_tensor(Z[ho], device=device) @ W + b).argmax(1).cpu().numpy()
    share = {c: float(np.mean(p == i)) for i, c in enumerate(classes)}
    vols = meta["volume"][ho]
    per_vol = {}
    for v in np.unique(vols):
        pv = p[vols == v]
        per_vol[str(v)] = classes[int(np.bincount(pv, minlength=len(classes)).argmax())]
    vol_share = {c: float(np.mean([x == c for x in per_vol.values()])) for c in classes}
    return dict(holdout=holdout, classes=classes, l2=l2, bal_acc_valid_rest=acc, n_bscans=int(ho.sum()),
                n_volumes=len(per_vol), share_bscans=share, share_volumes_majority=vol_share)


def table(res, task_names):
    lines = ["Linear probe of the dataset identity. Balanced accuracy on the TEST split [95% CI over test volumes];"
             " chance in the header.", ""]
    first = next(iter(res.values()))
    hdr = "model / tap".ljust(26) + "".join(
        f"{t} (chance {first[next(iter(first))][t]['chance']:.2f})".rjust(28) for t in task_names)
    lines.append(hdr)
    for model, taps in res.items():
        for tap, r in taps.items():
            row = f"{model} / {tap}".ljust(26)
            for t in task_names:
                x = r[t]
                row += f"{x['bal_acc_test']:.3f} [{x['ci95'][0]:.2f},{x['ci95'][1]:.2f}]".rjust(28)
            lines.append(row)
        lines.append("")
    for model, taps in res.items():
        if "concat" not in taps:
            continue
        x = taps["concat"]["dataset"]
        lines.append(f"confusion (test, rows = true, cols = predicted) {model} / concat, task dataset:")
        lines.append(" " * 18 + "".join(c[:10].rjust(11) for c in x["classes"]))
        for c, row in zip(x["classes"], x["confusion_test"]):
            lines.append(c[:17].ljust(18) + "".join(str(v).rjust(11) for v in row))
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ckpt", choices=["best", "last"], default="best")
    ap.add_argument("--splits_json", default=None, help="split file the runs were trained with")
    ap.add_argument("--data_root", default=os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct")))
    ap.add_argument("--n_train", type=int, default=1000, help="B-scans per dataset, evenly spaced")
    ap.add_argument("--n_valid", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--no_references", action="store_true", help="skip imagenet_init / random_init")
    ap.add_argument("--references_only", action="store_true",
                    help="probe only pixels / imagenet_init / random_init (the runs only supply the config)")
    ap.add_argument("--target_spacing_um", type=float, nargs=2, default=None, metavar=("AXIAL", "LATERAL"),
                    help="override the preprocessing: resample to this spacing (um/px)")
    ap.add_argument("--source_px", action="store_true", help="override: no resampling (source pixels)")
    ap.add_argument("--image_size", type=int, nargs=2, default=None, metavar=("H", "W"), help="override the crop")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_features", action="store_true")
    ap.add_argument("--holdout_assign", nargs="*", default=None,
                    help="leave-one-out predictions only: for each listed dataset, train the probe on the others "
                         "(first run, concat features) and report which dataset its B-scans are assigned to")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    models, cfg = {}, None
    for run in a.runs:
        run = run.rstrip("/")
        if a.references_only:
            cfg = cfg or OmegaConf.to_container(OmegaConf.load(os.path.join(run, "config_resolved.yaml")), resolve=True)
            continue
        m, c = load_model(run, find_ckpt(run, a.ckpt), device)
        models[c.get("run_label") or c["arm"]] = m
        cfg = cfg or c
        print(f"[model] {c['arm']}: {run}", flush=True)
    if a.target_spacing_um is not None:
        cfg["target_spacing_um"] = list(a.target_spacing_um)
    if a.source_px:
        cfg["target_spacing_um"] = None
    if a.image_size is not None:
        cfg["image_height"], cfg["image_width"] = a.image_size
    print(f"[preprocessing] target_spacing_um={cfg.get('target_spacing_um')} crop {cfg['image_height']}x{cfg['image_width']}",
          flush=True)
    if not a.no_references:
        models["imagenet_init"] = reference_model(cfg, "imagenet", device)
        models["random_init"] = reference_model(cfg, None, device)
    datasets = list(cfg["val_datasets"])
    feats, meta = extract(models, cfg, datasets, a.data_root,
                          {"train": a.n_train, "valid": a.n_valid, "test": a.n_test},
                          a.splits_json, a.batch_size, a.num_workers, device)
    out_dir = os.path.join("outputs", "probe", a.tag or "default")
    os.makedirs(out_dir, exist_ok=True)
    if a.save_features:
        np.savez_compressed(os.path.join(out_dir, "features.npz"), meta=np.array(meta, dtype=object),
                            feats=np.array(feats, dtype=object))
    if a.holdout_assign is not None:
        model = next(iter(feats))
        X = feats[model]["concat"]
        out = {}
        lines = [f"Leave-one-out probe assignment: model {model}, concat features. A probe trained "
                 "on the remaining datasets classifies the held-out dataset's B-scans.", ""]
        for ho in a.holdout_assign:
            r = assign_holdout(X, meta, ho, datasets, device)
            out[ho] = r
            top = sorted(r["share_bscans"].items(), key=lambda kv: -kv[1])
            lines.append(f"{ho:17s} ({r['n_bscans']} B-scans, {r['n_volumes']} volumes; probe valid bal. acc on the rest "
                         f"{r['bal_acc_valid_rest']:.3f}):  " + ", ".join(f"{c} {v:.2f}" for c, v in top if v > 0))
            lines.append(" " * 19 + "volume majority: " + ", ".join(
                f"{c} {v:.2f}" for c, v in sorted(r["share_volumes_majority"].items(), key=lambda kv: -kv[1]) if v > 0))
        json.dump(dict(runs=a.runs, model=model, results=out), open(os.path.join(out_dir, "holdout_assign.json"), "w"), indent=1)
        txt = "\n".join(lines)
        open(os.path.join(out_dir, "holdout_assign.txt"), "w").write(txt + "\n")
        print(txt)
        return
    tasks = tasks_for(datasets)
    rng = np.random.default_rng(0)
    res = {}
    for model, taps in feats.items():
        res[model] = {}
        for tap, X in taps.items():
            res[model][tap] = {t: probe(X, meta, lm, device, rng) for t, lm in tasks.items()}
            print(f"[probe] {model}/{tap}: " + ", ".join(
                f"{t} {r['bal_acc_test']:.3f}" for t, r in res[model][tap].items()), flush=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(dict(runs=a.runs, ckpt=a.ckpt, splits_json=a.splits_json, tasks=tasks, results=res), f, indent=1)
    txt = table(res, list(tasks))
    with open(os.path.join(out_dir, "table.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
