"""Evaluation-only split file for labelled OOD sets that are not in data/splits_injection_v1.json.

Version 1: Chiu 2015 (Duke DME), graders 1 and 2 as two datasets on the same images
(chiu2015 = boundaries_1.npy, chiu2015_r2 = boundaries_2.npy; frame.py). Every volume is a test
volume; B-scans: those whose first and last line (ILM, BM) are annotated in >= MIN_VALID_FRAC of the
columns, as in data.build_index (Chiu: the 11 graded B-scans per volume). Same layout as the
injection split file, so data.build_index(splits_json=...) reads it.

Version 2 (`--version v2`, set "ood2" of evaluate_injection.py): held-out
label sets, annotation sets of the same images grouped so that they get IDENTICAL B-scans (a B-scan is kept if
ILM and the last stored line are annotated in >= MIN_VALID_FRAC of the columns in EVERY set of its group), then
at most N_BSCAN_MAX equidistant B-scans per volume (round(linspace(0, n-1, min(n, 100))), as
make_injection_splits.py):
  doctr_selff                      DOCTR SELFF-OCT of the injection test eyes (not used in the paper)
  heg_obs, heg_octave              HEG test images, HEG's lines / OCTAVE's labels (boundaries_octave.npy)
  oct5k_g1, oct5k_g2, oct5k_g3     OCT5k test volumes of the injection split, graders 1-3
  octave                           all OCTAVE volumes with at least one valid B-scan
  isfahan_manual, isfahan_semiauto all Isfahan DME subjects

Run where the data is (numpy only):
    python simple_sdnet/tools/make_eval_ood_splits.py --out data/eval_ood_v1.json
    python simple_sdnet/tools/make_eval_ood_splits.py --version v2 --out data/eval_ood_v2.json
(--version goals_v1 writes a GOALS split, set "goals"; not used in the paper.)
"""
import argparse
import glob
import json
import os

import numpy as np

MIN_VALID_FRAC = 0.5
SETS = {"chiu2015": ("Chiu2015_sitk", "Subject_*", "boundaries_1.npy"),
        "chiu2015_r2": ("Chiu2015_sitk", "Subject_*", "boundaries_2.npy")}


N_BSCAN_MAX = 100
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INJ_SPLITS = os.path.join(REPO, "data", "splits_injection_v1.json")
# group name: (datasets of the same images, bfile per dataset, volume list builder)
V2_GROUPS = {
    "doctr_selff": (["doctr_selff"], ["boundaries.npy"], "doctr_selff"),
    "heg": (["heg_obs", "heg_octave"], ["boundaries.npy", "boundaries_octave.npy"], "heg"),
    "oct5k": (["oct5k_g1", "oct5k_g2", "oct5k_g3"], ["boundaries_r1.npy", "boundaries_r2.npy", "boundaries_r3.npy"], "oct5k"),
    "octave": (["octave"], ["boundaries.npy"], "OCTAVE_sitk"),
    "isfahan": (["isfahan_manual", "isfahan_semiauto"], ["boundaries_manual.npy", "boundaries_semiauto.npy"], "IsfahanDME_sitk"),
}


def v2_volumes(key, data_root):
    inj = json.load(open(INJ_SPLITS))["datasets"]
    if key == "doctr_selff":
        return [v.replace("/SD-OCT", "/SELFF-OCT-preproc_v2") for v in inj["doctr_spectralis"]["volumes"]["test"]]
    if key in ("heg", "oct5k"):
        return list(inj[key]["volumes"]["test"])
    return [os.path.relpath(d, data_root) for d in sorted(glob.glob(os.path.join(data_root, key, "*"))) if os.path.isdir(d)]


def subject(ds, vol):
    return vol.split("/")[1] if ds == "doctr_selff" else vol.split("/")[-1]


def main_v2(a):
    out = dict(_doc=__doc__.split("\n\n")[1], version="eval_ood_v2", min_valid_frac=MIN_VALID_FRAC,
               n_bscan_max=N_BSCAN_MAX, eval_only=[d for g in V2_GROUPS.values() for d in g[0]], groups={}, datasets={})
    for gname, (dss, bfiles, key) in V2_GROUPS.items():
        vols, bsel = [], {}
        for v in v2_volumes(key, a.data_root):
            d = os.path.join(a.data_root, v)
            ok = None
            for bf in bfiles:
                B = np.load(os.path.join(d, bf))
                o = ((B[0] > 0) & (B[-1] > 0)).mean(axis=1) >= MIN_VALID_FRAC
                ok = o if ok is None else ok & o
            keep = np.nonzero(ok)[0]
            if len(keep) == 0:
                continue
            keep = keep[np.round(np.linspace(0, len(keep) - 1, min(len(keep), N_BSCAN_MAX))).astype(int)]
            vols.append(v)
            bsel[v] = [int(x) for x in keep]
        out["groups"][gname] = dss
        for ds in dss:
            subj = sorted({subject(ds, v) for v in vols})
            out["datasets"][ds] = dict(folder=os.path.dirname(vols[0]) if vols else "", subjects=dict(train=[], valid=[], test=subj),
                                       volumes=dict(train=[], valid=[], test=vols), bscans=bsel,
                                       notes=[f"group {gname} (identical B-scans: {', '.join(dss)}); all volumes test"])
        print(f"{gname} {dss}: {len(vols)} volumes, {len({subject(dss[0], v) for v in vols})} subjects, "
              f"{sum(len(x) for x in bsel.values())} B-scans (per volume {min(len(x) for x in bsel.values())}-"
              f"{max(len(x) for x in bsel.values())})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def main_goals(a):
    vols, bsel = [], {}
    for d in sorted(glob.glob(os.path.join(a.data_root, "GOALS_sitk", "*"))):
        if not os.path.isdir(d):
            continue
        B = np.load(os.path.join(d, "boundaries.npy"))
        keep = np.nonzero(((B[0] > 0) & (B[-1] > 0)).mean(axis=1) >= MIN_VALID_FRAC)[0]
        if len(keep):
            v = os.path.relpath(d, a.data_root)
            vols.append(v)
            bsel[v] = [int(x) for x in keep]
    subj = [v.split("/")[-1] for v in vols]
    out = dict(_doc="GOALS circumpapillary B-scans, native pixel grid (frame.py 'goals'); every labelled image is test.",
               version="eval_goals_v1", min_valid_frac=MIN_VALID_FRAC, eval_only=["goals"],
               datasets={"goals": dict(folder="GOALS_sitk", subjects=dict(train=[], valid=[], test=subj),
                                       volumes=dict(train=[], valid=[], test=vols), bscans=bsel,
                                       notes=["labels as released (lateral shift ~1 column, audit)"])})
    print(f"goals: {len(vols)} images")
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct")))
    ap.add_argument("--out", default="data/eval_ood_v1.json")
    ap.add_argument("--version", default="v1", choices=["v1", "v2", "goals_v1"])
    a = ap.parse_args()
    if a.version == "v2":
        return main_v2(a)
    if a.version == "goals_v1":
        return main_goals(a)
    out = dict(_doc=__doc__.split("\n\n")[0], version="eval_ood_v1", min_valid_frac=MIN_VALID_FRAC,
               eval_only=list(SETS), datasets={})
    for ds, (folder, pat, bfile) in SETS.items():
        vols, bsel = [], {}
        for d in sorted(glob.glob(os.path.join(a.data_root, folder, pat))):
            B = np.load(os.path.join(d, bfile))
            ok = (B[0] > 0) & (B[-1] > 0)
            keep = np.nonzero(ok.mean(axis=1) >= MIN_VALID_FRAC)[0]
            if len(keep) == 0:
                continue
            v = os.path.relpath(d, a.data_root)
            vols.append(v)
            bsel[v] = [int(x) for x in keep]
        subj = [v.split("/")[-1] for v in vols]
        out["datasets"][ds] = dict(folder=folder, subjects=dict(train=[], valid=[], test=subj),
                                   volumes=dict(train=[], valid=[], test=vols), bscans=bsel,
                                   diagnosis={s: "DME" for s in subj},
                                   notes=[f"labels {bfile}; all volumes test"])
        print(f"{ds}: {len(vols)} volumes, {sum(len(x) for x in bsel.values())} B-scans "
              f"(per volume {sorted(set(len(x) for x in bsel.values()))})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
