"""Is OCTA500 3mm annotated like OCTA500 6mm?

Both come from the same device (RTVue XR) and the same label release (Label/GT_Layers/*.mat), but
the main measurement (conventions_all.py) covers only 6mm. This measures the edge offsets of healthy
volumes with the same method (conventions_all.profile_cols / landmarks) in three samples:

    6mm          full B-scans of the 6mm scans
    6mm_central  central 3 mm of the 6mm scans (middle half of the B-scans AND of the columns),
                 i.e. the same retinal region as a 3mm scan
    3mm          full B-scans of the 3mm scans

and reports, per surface, the median edge offset with a cluster bootstrap over volumes, plus the
differences 3mm - 6mm_central and 3mm - 6mm. Offsets are edge minus line (+ = edge deeper), the
edge being the steepest rise / fall of the depth profile (bootstrap_conventions.EDGE).

Run (CPU, needs the data): python octa500_fov_check.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conventions import TMP, load_volume, zscore  # noqa: E402
from conventions_all import landmarks, profile_cols  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
LABELS = os.path.join(OUT, "..", "..", "data", "OCTA500", "Text_labels_{}.csv")
# OCTA500 boundary index -> (name, edge landmark); index 4 has no edge rule in the measurement
SURF = [("ILM", "rise"), ("IPL/INL", "fall"), ("OPL/ONL", "fall"), ("EZ onset", "rise"),
        ("inner RPE line", "rise"), ("BM", "fall")]
N_VOL, N_BSCAN, N_BOOT = 40, 8, 2000


def normal_ids(fov):
    with open(LABELS.format(fov)) as f:
        return {r["ID"] for r in csv.DictReader(f) if r["Disease"] == "NORMAL"}


def measure(fov, central, rng):
    ids = normal_ids(fov)
    dirs = sorted(d for d in glob.glob(f"{TMP}/OCTA500_sitk/{fov}/*/") if os.path.basename(d.rstrip("/")) in ids)
    dirs = [dirs[i] for i in rng.choice(len(dirs), size=min(N_VOL, len(dirs)), replace=False)]
    per = {name: {} for name, _ in SURF}     # surface -> {volume: [offset per B-scan]}
    sp_all, shapes = [], set()
    for d in dirs:
        vol, B, sp = load_volume(d)
        sp_all.append(sp)
        nb, H, W = vol.shape
        shapes.add((nb, H, W))
        B = np.where(B > 0, B, np.nan)
        if central:
            b_rng, c_rng = (nb // 4, 3 * nb // 4), (W // 4, 3 * W // 4)
        else:
            b_rng, c_rng = (0, nb), (0, W)
        cols = np.zeros(W, bool)
        cols[c_rng[0]:c_rng[1]] = True
        for i in rng.choice(np.arange(*b_rng), size=N_BSCAN, replace=False):
            img = zscore(vol[i])
            for k, (name, edge) in enumerate(SURF):
                line = np.where(cols, B[k, i], np.nan)
                p = profile_cols(img, line)
                if p is None or not np.isfinite(p).all():
                    continue
                per[name].setdefault(d, []).append(landmarks(p)[edge])
    return per, float(np.median(sp_all)), sorted(shapes), len(dirs)


def boot_median(per_vol, rng):
    vols = list(per_vol)
    pooled = np.concatenate([per_vol[v] for v in vols])
    bs = [np.median(np.concatenate([per_vol[vols[j]] for j in rng.integers(0, len(vols), len(vols))]))
          for _ in range(N_BOOT)]
    return float(np.median(pooled)), np.asarray(bs)


def main():
    rng = np.random.default_rng(0)
    samples = {"6mm": ("6mm", False), "6mm_central": ("6mm", True), "3mm": ("3mm", False)}
    res, boots, meta = {}, {}, {}
    for tag, (fov, central) in samples.items():
        per, sp, shapes, nv = measure(fov, central, rng)
        meta[tag] = dict(um_per_px=sp, shapes=[list(s) for s in shapes], n_vol=nv)
        print(tag, meta[tag], flush=True)
        for name, _ in SURF:
            if not per[name]:
                continue
            med, bs = boot_median(per[name], rng)
            boots[(tag, name)] = bs
            res.setdefault(name, {})[tag] = dict(median_px=med, ci_px=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                 n_bscans=int(sum(len(v) for v in per[name].values())), n_vol=len(per[name]))
    lines = ["OCTA500 healthy: edge - line (px; + = edge deeper), median [95% cluster-bootstrap CI over volumes]",
             "um/px: " + ", ".join(f"{t} {m['um_per_px']:.3f} {m['shapes']}" for t, m in meta.items()),
             "surface (edge) | 6mm | 6mm_central | 3mm | 3mm - 6mm_central | 3mm - 6mm"]
    for name, edge in SURF:
        r = res.get(name, {})
        cells = [f"{r[t]['median_px']:+.2f} [{r[t]['ci_px'][0]:+.2f}, {r[t]['ci_px'][1]:+.2f}]" if t in r else "-"
                 for t in samples]
        for a, b in (("3mm", "6mm_central"), ("3mm", "6mm")):
            if (a, name) in boots and (b, name) in boots:
                d = boots[(a, name)] - boots[(b, name)]
                diff = r[a]["median_px"] - r[b]["median_px"]
                cells.append(f"{diff:+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
                r.setdefault("diff", {})[f"{a}-{b}"] = dict(px=diff, ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
            else:
                cells.append("-")
        lines.append(f"{name} ({edge}) | " + " | ".join(cells))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "octa500_fov_check.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "octa500_fov_check.json"), "w") as f:
        json.dump(dict(meta=meta, surfaces=res), f, indent=1)


if __name__ == "__main__":
    main()
