"""Split file of the injected-bias experiments (data/splits_injection_v1.json).

Starts from the subject-disjoint data/splits.json and applies, per dataset:
  * train capped at N_TRAIN_MAX = 40 volumes: whole subjects drawn with seed 0, stratified by diagnosis
    (largest-remainder allocation over strata), only if the dataset has more; valid and test not capped.
  * DOCTR: one randomly drawn eye per subject (seed 0) in train and valid; both eyes in test
    (bootstrap clustered by subject).
  * HEG: test only (all subjects of train / valid / test move to test).
  * HCMS: re-split (data/splits.json had no healthy eye in test): all subjects pooled,
    seeded 60 / 20 / 20 per diagnosis (hc / ms), valid and test = round(0.2 n) per stratum.
  * AROI lines: evaluation only, test as before; subject = patient (several visits per patient).
  * B-scans: those whose first and last stored line (ILM, OB_RPE) are annotated in >= MIN_VALID_FRAC of
    the columns (as data.build_index), then round(linspace(0, n-1, min(n, 100))) of them. Stored per
    volume, so the loader never draws again.
Labels are not touched.

Checks (in the report): no subject in two splits; train volumes <= 40 per dataset; every listed
B-scan exists in the image and the boundaries file; OCTA500 6mm and 3mm subject IDs disjoint.

Outputs: <out_dir>/splits_injection_v1.json and <out_dir>/splits_injection_v1_report.md
Run where the data is (numpy + SimpleITK):  python simple_sdnet/tools/make_injection_splits.py --out_dir <dir>
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from simple_sdnet import frame  # noqa: E402

ROOT = os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct"))
SRC_SPLITS = os.path.join(REPO, "data", "splits.json")
SEED = 0
N_TRAIN_MAX = 40
N_BSCAN_MAX = 100
MIN_VALID_FRAC = 0.5
SPLITS = ("train", "valid", "test")
TRAIN_DATASETS = ["octa500_6mm", "octa500_3mm", "doctr_spectralis", "a2a", "hcms", "oct5k"]
TEST_ONLY = ["heg"]
EVAL_ONLY = ["aroi_lines"]
RESPLIT = {"hcms": dict(valid=0.2, test=0.2)}       # stratified by diagnosis()


def octa_labels(fname):
    with open(os.path.join(REPO, "data", "OCTA500", fname)) as f:
        return {r["ID"]: r["Disease"] for r in csv.DictReader(f)}


OCTA = {"octa500_6mm": octa_labels("Text_labels_6mm.csv"), "octa500_3mm": octa_labels("Text_labels_3mm.csv")}


def diagnosis(ds, subject):
    if ds in OCTA:
        return OCTA[ds].get(subject, "unknown")
    if ds == "a2a":
        return subject.split("-")[0]                           # AMD / Control
    if ds == "hcms":
        return {"hc": "healthy", "ms": "MS"}[subject[:2]]
    if ds == "oct5k":
        m = re.match(r"^(AMD|DME|Normal)", subject)            # AMDPart1_..., DME_DME11..., NormalPart2_...
        return m.group(1) if m else "unknown"
    if ds in ("doctr_spectralis", "heg"):
        return "healthy"
    if ds == "aroi_lines":
        return "nAMD"
    return "unknown"


def subject_of_volume(ds, vol):
    name = vol.split("/")
    if ds == "doctr_spectralis":
        return name[1]                                         # DOCTR-RELEASEv4/<subject>/<eye>/SD-OCT
    if ds == "aroi_lines":
        return name[-1].split("_")[1]                          # DB_<patient>_<date>_<eye>
    return name[-1]


def capped_subjects(subjects, ds, n_max, rng):
    """Whole subjects, stratified by diagnosis, largest-remainder allocation; sorted output."""
    if len(subjects) <= n_max:
        return sorted(subjects)
    strata = defaultdict(list)
    for s in sorted(subjects):
        strata[diagnosis(ds, s)].append(s)
    exact = {k: n_max * len(v) / len(subjects) for k, v in strata.items()}
    alloc = {k: int(np.floor(x)) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - alloc[k]), k))[:n_max - sum(alloc.values())]:
        alloc[k] += 1
    out = []
    for k in sorted(strata):
        out += rng.sample(strata[k], alloc[k])
    return sorted(out)


def stratified_resplit(subjects, ds, fractions, rng):
    """Pool all subjects, split per diagnosis stratum: valid / test = round(frac * n), rest train."""
    strata = defaultdict(list)
    for sub in sorted(subjects):
        strata[diagnosis(ds, sub)].append(sub)
    out = {sp: [] for sp in SPLITS}
    for k in sorted(strata):
        v = list(strata[k])
        rng.shuffle(v)
        n_va, n_te = round(fractions["valid"] * len(v)), round(fractions["test"] * len(v))
        out["valid"] += v[:n_va]
        out["test"] += v[n_va:n_va + n_te]
        out["train"] += v[n_va + n_te:]
    return {sp: sorted(x) for sp, x in out.items()}


def valid_bscans(ds, vol):
    meta = frame.DATASETS[ds]
    B = np.load(os.path.join(ROOT, vol, meta["bfile"]))
    first, last = B[0], B[-1]
    ok = np.isfinite(first) & (first > 0) & np.isfinite(last) & (last > 0)   # (n_bscans, W)
    return np.nonzero(ok.mean(axis=1) >= MIN_VALID_FRAC)[0], B.shape[1]


def pick_bscans(idx):
    if len(idx) <= N_BSCAN_MAX:
        return [int(i) for i in idx]
    pos = np.round(np.linspace(0, len(idx) - 1, N_BSCAN_MAX)).astype(int)
    return [int(idx[p]) for p in pos]


def n_slices(vol):
    import SimpleITK as sitk
    r = sitk.ImageFileReader()
    r.SetFileName(os.path.join(ROOT, vol, "data.nii.gz"))
    r.ReadImageInformation()
    return r.GetSize()[2]                                      # slice_axis = 2 (sitk x, y, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    src = json.load(open(SRC_SPLITS))["datasets"]
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out, report, problems = {}, [], []
    for ds in TRAIN_DATASETS + TEST_ONLY + EVAL_ONLY:
        rng = random.Random(f"{SEED}-{ds}")                    # independent stream per dataset
        s = src[ds]
        subj = {sp: list(s["subjects"][sp]) for sp in SPLITS}
        vols_by_subj = defaultdict(list)
        for sp in SPLITS:
            for v in s["volumes"][sp]:
                vols_by_subj[subject_of_volume(ds, v)].append(v)
        notes = []
        if ds in TEST_ONLY:
            subj = {"train": [], "valid": [], "test": sorted(subj["train"] + subj["valid"] + subj["test"])}
            notes.append("test only: train and valid subjects of data/splits.json moved to test")
        if ds in RESPLIT:
            before = {sp: Counter(diagnosis(ds, x) for x in subj[sp]) for sp in SPLITS}
            subj = stratified_resplit([x for sp in SPLITS for x in subj[sp]], ds, RESPLIT[ds], rng)
            notes.append("re-split, stratified by diagnosis (seeded 60/20/20 per stratum). "
                         "data/splits.json had " + "; ".join(f"{sp} {dict(sorted(before[sp].items()))}" for sp in SPLITS))
        if ds == "oct5k":
            notes.append("patient IDs not available: one volume = one subject (as in data/splits.json)")
        if ds == "aroi_lines":
            subj = {"train": [], "valid": [], "test": sorted(vols_by_subj)}
            notes.append("evaluation only; subject = patient (DB_<patient>_<date>_<eye>), several visits per patient")
        vols = {}
        for sp in SPLITS:
            vs = []
            for sub in subj[sp]:
                v = sorted(vols_by_subj[sub])
                if ds == "doctr_spectralis" and sp in ("train", "valid") and len(v) > 1:
                    v = [rng.choice(v)]
                vs += v
            vols[sp] = vs
        if ds == "doctr_spectralis":
            notes.append("one random eye per subject in train and valid; both eyes in test (bootstrap by subject)")
        if len(vols["train"]) > N_TRAIN_MAX:
            if ds == "doctr_spectralis":
                raise ValueError("DOCTR train exceeds the cap with one eye per subject; handle explicitly")
            keep = capped_subjects(subj["train"], ds, N_TRAIN_MAX, rng)
            notes.append(f"train capped: {len(subj['train'])} -> {len(keep)} subjects, stratified by diagnosis, seed {SEED}")
            subj["train"] = keep
            vols["train"] = [v for sub in keep for v in sorted(vols_by_subj[sub])]
        bscans, nb_total = {}, {}
        for sp in SPLITS:
            for v in vols[sp]:
                idx, nb = valid_bscans(ds, v)
                pick = pick_bscans(idx)
                if not pick:
                    problems.append(f"{ds} {v}: no B-scan with ILM and OB_RPE in >= {MIN_VALID_FRAC} of the columns")
                bscans[v] = pick
                nb_total[v] = nb
                img = os.path.join(ROOT, v, "data.nii.gz")
                if not os.path.exists(img):
                    problems.append(f"{ds} {v}: image missing")
                elif n_slices(v) != nb:
                    problems.append(f"{ds} {v}: image has {n_slices(v)} B-scans, boundaries {nb}")
                elif pick and max(pick) >= nb:
                    problems.append(f"{ds} {v}: B-scan index out of range")
        out[ds] = dict(folder=s["folder"], subjects=subj, volumes=vols, bscans=bscans, notes=notes,
                       diagnosis={sub: diagnosis(ds, sub) for sp in SPLITS for sub in subj[sp]})
        # checks
        seen = Counter(sub for sp in SPLITS for sub in subj[sp])
        dup = [k for k, c in seen.items() if c > 1]
        if dup:
            problems.append(f"{ds}: subjects in more than one split: {dup}")
        if len(vols["train"]) > N_TRAIN_MAX:
            problems.append(f"{ds}: {len(vols['train'])} train volumes > {N_TRAIN_MAX}")
        print(ds, {sp: (len(subj[sp]), len(vols[sp]), sum(len(bscans[v]) for v in vols[sp])) for sp in SPLITS}, flush=True)
    ids6 = {sub for sp in SPLITS for sub in out["octa500_6mm"]["subjects"][sp]}
    ids3 = {sub for sp in SPLITS for sub in out["octa500_3mm"]["subjects"][sp]}
    if ids6 & ids3:
        problems.append(f"OCTA500 6mm and 3mm share subject IDs: {sorted(ids6 & ids3)}")

    doc = dict(
        _doc=__doc__.split("\n\n")[0] + " See simple_sdnet/tools/make_injection_splits.py.",
        version="injection_v1", source=f"data/splits.json (repo commit {commit})", seed=SEED,
        n_train_max=N_TRAIN_MAX, n_bscan_max=N_BSCAN_MAX, min_valid_frac=MIN_VALID_FRAC,
        data_root="$OCT_DATA_ROOT", frame="iowa",
        train_datasets=TRAIN_DATASETS, test_only=TEST_ONLY, eval_only=EVAL_ONLY, datasets=out)
    with open(os.path.join(args.out_dir, "splits_injection_v1.json"), "w") as f:
        json.dump(doc, f, indent=1)

    # report
    R = ["# Split report: bias injection family, splits_injection_v1", "",
         f"Generated by `simple_sdnet/tools/make_injection_splits.py` from `data/splits.json` (repo commit {commit}), "
         f"seed {SEED}. Train cap {N_TRAIN_MAX} volumes, at most {N_BSCAN_MAX} equidistant B-scans per volume "
         f"(among B-scans with ILM and OB_RPE in >= {MIN_VALID_FRAC:.0%} of the columns).", "",
         "## Counts (subjects / volumes / B-scans)", "",
         "| dataset | train | valid | test |", "|---|---|---|---|"]
    for ds, d in out.items():
        cells = [f"{len(d['subjects'][sp])} / {len(d['volumes'][sp])} / {sum(len(d['bscans'][v]) for v in d['volumes'][sp])}"
                 for sp in SPLITS]
        R.append(f"| {ds} | " + " | ".join(cells) + " |")
    R += ["", "## Diagnosis per split (subjects)", "", "| dataset | split | diagnoses |", "|---|---|---|"]
    for ds, d in out.items():
        for sp in SPLITS:
            if d["subjects"][sp]:
                c = Counter(d["diagnosis"][s] for s in d["subjects"][sp])
                R.append(f"| {ds} | {sp} | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + " |")
    R += ["", "## B-scans per volume", "", "| dataset | stored per volume (min-max) | used per volume (min-max) |", "|---|---|---|"]
    for ds, d in out.items():
        allv = [v for sp in SPLITS for v in d["volumes"][sp]]
        used = [len(d["bscans"][v]) for v in allv]
        R.append(f"| {ds} | see boundaries files | {min(used)}-{max(used)} |")
    R += ["", "## Deviations from the rules and notes", ""]
    for ds, d in out.items():
        for n in d["notes"]:
            R.append(f"- **{ds}**: {n}")
    R += ["- OCTA500 6mm and 3mm: subject IDs disjoint by design (10001-10300 / 10301-10500). Whether the same "
          "person appears under two IDs cannot be checked from the release.",
          "", "## Checks", ""]
    R += [f"- FAILED: {p}" for p in problems] if problems else ["- all passed: no subject in two splits; train <= cap; "
                                                                  "every listed B-scan exists in image and boundaries; "
                                                                  "OCTA500 6mm / 3mm IDs disjoint"]
    with open(os.path.join(args.out_dir, "splits_injection_v1_report.md"), "w") as f:
        f.write("\n".join(R) + "\n")
    print("\n".join(R))
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
