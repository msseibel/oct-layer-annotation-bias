"""Write the label operations native, fixed and edge to data/label_ops/ (the paper trains on native; the
injected-bias operations start from it, simple_sdnet/tools/make_injection_ops.py).

Each arm lists, per training dataset and per STORED line, a row shift (px, + = deeper) and one
lateral shift per dataset (columns; new(x) = line(x - s), as sanity_checks.shift_x). They are
applied to the stored boundaries before any augmentation (simple_sdnet.data.LabelFrame).

  native  the labels as stored. Nothing changed.
  fixed   deterministic storage / geometry errors removed:
            * 1-based MATLAB row index stored unchanged -> -1 px on every line:
              A2A, HCMS (confirmed), HEG (likely)          [conventions_all.INDEX_SHIFT]
            * OCT5k labels half a column off the image (resize centre/edge mix-up)
              -> lateral -0.5 column                       [sanity_checks shift scan]
  edge    fixed + every harmonised line moved onto the image edge of its interface: the steepest
          rise / fall of the intensity profile (bootstrap_conventions.EDGE). The offset per
          (dataset, line) is the median over healthy B-scans of (edge - index-corrected line),
          from the measured per-B-scan landmarks (all_surfaces_landmarks_indexcorrected_healthy.json; DOCTR
          from ..._only-DOCTR_S-DOCTR_S4.json, measured on DOCTR-RELEASEv4);
          OCTA500 3mm from octa500_fov_check.json (the main measurement covers only 6mm, and 3mm differs by
          ~3 px). A line is moved only if its 95% cluster-bootstrap CI is at most MAX_CI_PX wide and
          the median is not at the search-window limit; otherwise it keeps its `fixed` position and
          the reason is written down. The two inner-RPE slots are not moved: OS_RPE has no single
          edge (it sits in a dark gap above the RPE), and the IB_RPE rise is not robust (95% CI
          1.3-4.7 px wide in 3 of its 4 sets). So 7 interfaces are harmonised: ILM, RNFL/GCL,
          IPL/INL, INL/OPL, OPL/ONL, EZ onset, BM.

No model output enters these numbers.

Run (numpy only):  python simple_sdnet/tools/make_label_ops.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
AUD = os.path.join(REPO, "analysis", "annotation_bias")
OUT = os.path.join(REPO, "data", "label_ops")
sys.path.insert(0, os.path.join(REPO))
from simple_sdnet.frame import DATASETS  # noqa: E402
DATASETS = {k: v for k, v in DATASETS.items() if not v.get("eval_only")}   # training datasets only

MAX_CI_PX, N_BOOT, WIN = 1.5, 2000, 6
INDEX_SHIFT = {"a2a": -1.0, "hcms": -1.0, "heg": -1.0}
LATERAL = {"oct5k": -0.5}
EDGE = {"ILM": "rise", "RNFL_GCL": "fall", "IPL_INL": "fall", "INL_OPL": "rise", "OPL_ONL": "fall",
        "EZ": "rise", "IB_RPE": None, "BM": "fall", "OS_RPE": None}
NO_EDGE = {"OS_RPE": "no single image edge (sits in a dark gap above the RPE)",
           "IB_RPE": "edge not robust: rise CI 1.3-4.7 px wide in 3 of 4 sets (OCTA500 6mm/3mm, OCT5k)"}
AUDIT_KEY = {"octa500_6mm": "OCTA500", "doctr_spectralis": "DOCTR_S4", "a2a": "A2A", "hcms": "HCMS",
             "heg": "HEG", "oct5k": "OCT5k_1"}
# landmark file per measurement key; DOCTR is measured on DOCTR-RELEASEv4 (the copy simple_sdnet trains on)
LANDMARKS = "all_surfaces_landmarks_indexcorrected_healthy.json"
LANDMARKS_OVERRIDE = {"DOCTR_S4": "all_surfaces_landmarks_indexcorrected_healthy_only-DOCTR_S-DOCTR_S4.json"}
# global slot -> measurement group. OCT5k's INL/OPL line was filed under OPL/ONL in an earlier measurement (by its name)
GROUP = {"ILM": "ILM", "RNFL_GCL": "RNFL/GCL", "IPL_INL": "IPL/INL", "INL_OPL": "INL/OPL",
         "OPL_ONL": "OPL/ONL (OPL_HFL)", "EZ": "EZ onset (BMEIS, ISM/ISE, IS/OS)",
         "IB_RPE": "inner RPE line (IB_RPE, IB_OPR, OS/RPE, inner RPEDC)", "BM": "BM / outer RPE"}
GROUP_OVERRIDE = {("oct5k", "INL_OPL"): "OPL/ONL (OPL_HFL)"}
FOV_NAME = {"ILM": "ILM", "IPL_INL": "IPL/INL", "OPL_ONL": "OPL/ONL", "EZ": "EZ onset",
            "IB_RPE": "inner RPE line", "BM": "BM"}


def cluster_boot(values, vols, rng):
    values, vols = np.asarray(values, float), np.asarray(vols)
    uv = np.unique(vols)
    groups = [values[vols == v] for v in uv]
    bs = [np.median(np.concatenate([groups[j] for j in rng.integers(0, len(uv), len(uv))])) for _ in range(N_BOOT)]
    return float(np.median(values)), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], len(uv), len(values)


def edge_offsets():
    rng = np.random.default_rng(0)
    lm_files = {}

    def landmarks_for(key):
        f = LANDMARKS_OVERRIDE.get(key, LANDMARKS)
        if f not in lm_files:
            lm_files[f] = json.load(open(os.path.join(AUD, f)))["data"]
        return lm_files[f], f
    fov = json.load(open(os.path.join(AUD, "octa500_fov_check.json")))["surfaces"]
    out = {}
    for ds, spec in DATASETS.items():
        for i, slot in enumerate(spec["lines"]):
            if slot is None:
                continue
            edge = EDGE[slot]
            if edge is None:
                out[(ds, i)] = dict(slot=slot, reason="not moved: " + NO_EDGE[slot])
                continue
            if ds == "octa500_3mm":
                r = fov.get(FOV_NAME[slot], {}).get("3mm")
                if r is None:
                    out[(ds, i)] = dict(slot=slot, reason="not measured")
                    continue
                out[(ds, i)] = dict(slot=slot, edge=edge, median_px=r["median_px"], ci_px=r["ci_px"],
                                    n_vol=r["n_vol"], n_bscans=r["n_bscans"], source="octa500_fov_check.json (3mm)")
                continue
            grp = GROUP_OVERRIDE.get((ds, slot), GROUP[slot])
            lm, lm_file = landmarks_for(AUDIT_KEY[ds])
            a = lm.get(grp, {}).get(AUDIT_KEY[ds])
            if a is None:
                out[(ds, i)] = dict(slot=slot, reason=f"no healthy landmarks for {AUDIT_KEY[ds]} in '{grp}'")
                continue
            med, ci, nv, nb = cluster_boot(a[edge], a["vol"], rng)
            out[(ds, i)] = dict(slot=slot, edge=edge, median_px=med, ci_px=ci, n_vol=nv, n_bscans=nb,
                                source=f"{lm_file} [{grp}][{AUDIT_KEY[ds]}]")
    return out


def build_arms(edges=None):
    """{arm: {dataset: dict(row_shift_px, col_shift, lines)}} for native / fixed / edge (nothing written)."""
    edges = edge_offsets() if edges is None else edges
    arms = {}
    for arm in ("native", "fixed", "edge"):
        tab = {}
        for ds, spec in DATASETS.items():
            rows, notes = [], []
            idx = INDEX_SHIFT.get(ds, 0.0) if arm != "native" else 0.0
            for i, slot in enumerate(spec["lines"]):
                sh = idx
                note = dict(index=i, slot=slot, index_shift_px=idx)
                if arm == "edge" and slot is not None:
                    e = edges[(ds, i)]
                    note.update({k: v for k, v in e.items() if k != "slot"})
                    if "median_px" in e:
                        width = e["ci_px"][1] - e["ci_px"][0]
                        if width > MAX_CI_PX:
                            note["reason"] = f"not moved: CI {width:.2f} px wide > {MAX_CI_PX}"
                        elif abs(e["median_px"]) >= WIN - 0.5:
                            note["reason"] = "not moved: edge at the search-window limit"
                        else:
                            sh = idx + e["median_px"]
                            note["edge_shift_px"] = e["median_px"]
                rows.append(round(sh, 3))
                notes.append(note)
            tab[ds] = dict(row_shift_px=rows, col_shift=(LATERAL.get(ds, 0.0) if arm != "native" else 0.0), lines=notes)
        arms[arm] = tab
    return arms


def main():
    os.makedirs(OUT, exist_ok=True)
    arms = build_arms()
    for arm, tab in arms.items():
        with open(os.path.join(OUT, f"{arm}.json"), "w") as f:
            json.dump(dict(arm=arm, doc=__doc__.strip(), datasets=tab), f, indent=1)
    print(f"{'dataset':17s} {'arm':6s} col   row shift per stored line (px, + = deeper)")
    for ds in DATASETS:
        for arm in arms:
            t = arms[arm][ds]
            print(f"{ds:17s} {arm:6s} {t['col_shift']:+.1f}  " + "  ".join(
                f"{s:+.2f}" if n["slot"] else "  -  " for s, n in zip(t["row_shift_px"], t["lines"])))
        skipped = [f"{n['slot']}: {n['reason']}" for n in arms["edge"][ds]["lines"] if n["slot"] and "reason" in n]
        if skipped:
            print(" " * 18 + "edge, kept: " + "; ".join(skipped))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
