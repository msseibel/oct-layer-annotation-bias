"""Common B-scan-plane pixel spacing for training: the median over DATASETS of each dataset's median.

Rule: resize every dataset to the median resolution across datasets, not across
volumes or B-scans (otherwise the 500 OCTA500 volumes would dominate). Only the B-scan plane is
resampled (axial rows and A-scans), never the B-scan axis.

Per dataset: median over all its volumes in data/splits.json of the header spacing (axial, lateral
um/px; frame.DATASETS overrides apply). Target: median over the datasets of those medians, separately
for axial and lateral. Each volume is later resampled with its OWN header spacing (data.ResampleToSpacing).

Also reports each dataset's size after resampling, so the crop (image_height x image_width) can be
checked to fit every dataset without stretching or padding.

Run where the data is (SimpleITK + numpy, headers only):  python simple_sdnet/tools/make_target_spacing.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)


def spacing_um(img_path, axial_override=None, lateral_override=None):   # = simple_sdnet.data.spacing_um
    import SimpleITK as sitk
    r = sitk.ImageFileReader()
    r.SetFileName(img_path)
    r.ReadImageInformation()
    lat, ax = r.GetSpacing()[0], r.GetSpacing()[1]
    um = lambda v: float(v * 1000 if v < 0.1 else v)
    size = r.GetSize()
    return ((float(axial_override) if axial_override is not None else um(ax),
             float(lateral_override) if lateral_override is not None else um(lat)), (size[1], size[0]))


def main():
    from simple_sdnet.frame import DATASETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct")))
    ap.add_argument("--splits", default=os.path.join(REPO, "data", "splits.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "target_spacing.json"))
    a = ap.parse_args()
    spec = json.load(open(a.splits))["datasets"]
    per = {}
    for ds, s in spec.items():
        meta = DATASETS[ds]
        if meta.get("eval_only"):          # evaluation-only sets do not define the training spacing
            continue
        sp, hw = [], []
        for vols in s["volumes"].values():
            for v in vols:
                (ax, lat), size = spacing_um(os.path.join(a.root, v, "data.nii.gz"), meta["axial_um"], meta.get("lateral_um"))
                sp.append((ax, lat))
                hw.append(size)
        sp, hw = np.array(sp), np.array(hw)
        per[ds] = dict(n_volumes=len(sp), axial_um_median=float(np.median(sp[:, 0])), lateral_um_median=float(np.median(sp[:, 1])),
                       axial_um_range=[float(sp[:, 0].min()), float(sp[:, 0].max())],
                       lateral_um_range=[float(sp[:, 1].min()), float(sp[:, 1].max())],
                       _sp=sp, _hw=hw)
    target = (float(np.median([p["axial_um_median"] for p in per.values()])),
              float(np.median([p["lateral_um_median"] for p in per.values()])))
    print(f"target (axial, lateral) um/px = {target}")
    for ds, p in per.items():
        sp, hw = p.pop("_sp"), p.pop("_hw")
        h = np.round(hw[:, 0] * sp[:, 0] / target[0]).astype(int)
        w = np.round(hw[:, 1] * sp[:, 1] / target[1]).astype(int)
        p["resampled_height_px_min"], p["resampled_width_px_min"] = int(h.min()), int(w.min())
        print(f"{ds:17s} n={p['n_volumes']:3d} axial {p['axial_um_median']:.4g} {p['axial_um_range']}  "
              f"lateral {p['lateral_um_median']:.4g} {p['lateral_um_range']}  -> min H x W after resampling "
              f"{h.min()} x {w.min()}")
    with open(a.out, "w") as f:
        json.dump(dict(_doc=__doc__.strip().splitlines()[0], rule="median over datasets of per-dataset medians",
                       target_spacing_um=dict(axial=target[0], lateral=target[1]), datasets=per), f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
