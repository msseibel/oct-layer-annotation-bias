"""Label operations of the injected-bias experiments.

Names: inj_S0 = native model, inj_S1v2_P{1,2,3} = shifted model (assignments P1-P3), inj_S2b = random-shift
control (see the README). inj_S1 and inj_S2 are earlier designs that the paper does not use.

Every config starts from the NATIVE labels and adds an injected bias beta in um, in the
bias sign convention (edge - line): beta > 0 moves every line of a B-scan UP by beta um (thicknesses
unchanged). simple_sdnet.data.LabelFrame turns it into the row shift -beta / axial_um of each volume
(source pixels), so the same beta means the same physical shift on every device.

Configs (sizes in um; 15.5 um = 4 px and 7.7 um = 2 px at 3.87 um/px):
  inj_S0                      no injection (= native)
  inj_S1_P{1,2,3}_d{D}        bias tied to the dataset: beta_j in {-D, 0, +D} per dataset, three cyclic
                              assignments (each dataset gets each value once; OCTA500 6mm and 3mm never
                              equal; every row sums to 0). D in {15.5, 7.7}. Design flaw: only three
                              distinct patterns, so 6mm = HCMS, 3mm = A2A, DOCTR = OCT5k in every run.
  inj_S1v2_P{1,2,3}_d{D}      S1 design v2 (the paper's shifted model): the six datasets get the six
                              DIFFERENT orderings of (-, 0, +); A2A, HCMS and OCT5k get the mirror image
                              (beta * -1) of their former partner. Each run still has two datasets per
                              value (row sum 0), 6mm and 3mm differ in every run. D in {15.5}
  inj_S2_d{D}                 bias independent of the dataset: beta per VOLUME in {-D, 0, +D}, balanced
                              within every (dataset, split) for train and valid, seed 0; the same sign
                              pattern for every D (dose-response). D in {15.5, 7.7, 3.9}. Test volumes
                              get no injected bias (evaluation compares with the native labels).
Writes data/label_ops/inj_<config>.json and, for every config, data/label_ops/inj_<config>_shifts.csv
(dataset, split, volume, beta_um) for the train and valid volumes of splits_injection_v1.json.

Run (stdlib only):  python simple_sdnet/tools/make_injection_ops.py
"""
import copy
import csv
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OPS = os.path.join(REPO, "data", "label_ops")
SPLITS = os.path.join(REPO, "data", "splits_injection_v1.json")
SEED = 0
TRAIN = ["octa500_6mm", "octa500_3mm", "doctr_spectralis", "a2a", "hcms", "oct5k"]
# signs of D per dataset and assignment
S1 = {"P1": dict(octa500_6mm=+1, octa500_3mm=-1, doctr_spectralis=0, a2a=-1, hcms=+1, oct5k=0),
      "P2": dict(octa500_6mm=0, octa500_3mm=+1, doctr_spectralis=-1, a2a=+1, hcms=0, oct5k=-1),
      "P3": dict(octa500_6mm=-1, octa500_3mm=0, doctr_spectralis=+1, a2a=0, hcms=-1, oct5k=+1)}
# S1 design v2: six distinct patterns over (P1, P2, P3)
S1V2 = {"P1": dict(octa500_6mm=+1, octa500_3mm=-1, doctr_spectralis=0, a2a=+1, hcms=-1, oct5k=0),
        "P2": dict(octa500_6mm=0, octa500_3mm=+1, doctr_spectralis=-1, a2a=-1, hcms=0, oct5k=+1),
        "P3": dict(octa500_6mm=-1, octa500_3mm=0, doctr_spectralis=+1, a2a=0, hcms=+1, oct5k=-1)}
S1_D = [15.5, 7.7]
S1V2_D = [15.5]
S2_D = [15.5, 7.7, 3.9]


def tag(d):
    return f"d{d:g}".replace(".", "p")


def check_s1(design, distinct=False):
    for ds in TRAIN:
        assert sorted(design[p][ds] for p in design) == [-1, 0, 1], ds
    for p, row in design.items():
        assert sorted(row.values()) == [-1, -1, 0, 0, 1, 1], p        # two datasets per value
        assert row["octa500_6mm"] != row["octa500_3mm"], p
    if distinct:                                                      # v2: every dataset its own pattern
        pats = {ds: tuple(design[p][ds] for p in sorted(design)) for ds in TRAIN}
        assert len(set(pats.values())) == len(TRAIN), pats


def s2_signs(splits):
    """{(dataset, split): {volume: sign}}: balanced -1 / 0 / +1, the extra ones drawn at random."""
    out = {}
    for ds in TRAIN:
        for sp in ("train", "valid"):
            vols = sorted(splits["datasets"][ds]["volumes"][sp])
            rng = random.Random(f"{SEED}-{ds}-{sp}")
            base = [-1, 0, 1]
            rng.shuffle(base)
            signs = [base[i % 3] for i in range(len(vols))]
            rng.shuffle(signs)
            out[(ds, sp)] = dict(zip(vols, signs))
    return out


def write(name, doc, datasets, rows, config):
    native = json.load(open(os.path.join(OPS, "native.json")))["datasets"]
    ops = copy.deepcopy(native)
    for ds, extra in datasets.items():
        ops[ds].update(extra)
    with open(os.path.join(OPS, f"{name}.json"), "w") as f:
        json.dump(dict(arm=name, doc=doc, config=config, base="native",
                       sign_convention="audit: beta = edge - line; beta > 0 moves the lines UP by beta um",
                       datasets=ops), f, indent=1)
    with open(os.path.join(OPS, f"{name}_shifts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "dataset", "split", "volume", "beta_um"])
        for r in rows:
            w.writerow([name] + list(r))


def main():
    check_s1(S1)
    check_s1(S1V2, distinct=True)
    splits = json.load(open(SPLITS))
    vols = {(ds, sp): sorted(splits["datasets"][ds]["volumes"][sp]) for ds in TRAIN for sp in ("train", "valid")}
    doc = __doc__.split("\n\n")[0]
    names = []
    # S0
    rows = [(ds, sp, v, 0.0) for (ds, sp), vs in vols.items() for v in vs]
    write("inj_S0", doc, {}, rows, dict(scenario="S0"))
    names.append("inj_S0")
    # S1
    for d in S1_D:
        for p, row in S1.items():
            name = f"inj_S1_{p}_{tag(d)}"
            beta = {ds: row[ds] * d for ds in TRAIN}
            rows = [(ds, sp, v, beta[ds]) for (ds, sp), vs in vols.items() for v in vs]
            write(name, doc, {ds: dict(beta_um=beta[ds]) for ds in TRAIN}, rows,
                  dict(scenario="S1", permutation=p, D_um=d))
            names.append(name)
    # S1 design v2
    for d in S1V2_D:
        for p, row in S1V2.items():
            name = f"inj_S1v2_{p}_{tag(d)}"
            beta = {ds: row[ds] * d for ds in TRAIN}
            rows = [(ds, sp, v, beta[ds]) for (ds, sp), vs in vols.items() for v in vs]
            write(name, doc, {ds: dict(beta_um=beta[ds]) for ds in TRAIN}, rows,
                  dict(scenario="S1", design="v2", permutation=p, D_um=d))
            names.append(name)
    # S2
    signs = s2_signs(splits)
    for d in S2_D:
        name = f"inj_S2_{tag(d)}"
        per_ds = {ds: dict(volume_beta_um={}) for ds in TRAIN}
        rows = []
        for (ds, sp), sv in signs.items():
            for v, sg in sv.items():
                per_ds[ds]["volume_beta_um"][v] = sg * d
                rows.append((ds, sp, v, sg * d))
        write(name, doc, per_ds, rows, dict(scenario="S2", D_um=d, seed=SEED))
        names.append(name)
    # S2b (random-shift control): native labels in the ops; the shift is drawn per B-scan ACCESS by the training
    # pipeline (style.mode=discrete, style.values=[-D, 0, +D], configs/inj7.yaml), so the ops carry no beta.
    # Separate file only so that the run is recognised as S2b (not S0) by the evaluation.
    for d in [15.5]:
        name = f"inj_S2b_{tag(d)}"
        rows = [(ds, sp, v, 0.0) for (ds, sp), vs in vols.items() for v in vs]
        write(name, doc, {}, rows, dict(scenario="S2b", D_um=d,
                                         note="shift drawn per B-scan access in training (style.mode=discrete)"))
        names.append(name)
    # summary
    print("written:", ", ".join(names))
    for (ds, sp), sv in signs.items():
        c = {k: list(sv.values()).count(k) for k in (-1, 0, 1)}
        print(f"S2 signs {ds:17s} {sp:5s} -1:{c[-1]:3d}  0:{c[0]:3d}  +1:{c[1]:3d}")


if __name__ == "__main__":
    main()
