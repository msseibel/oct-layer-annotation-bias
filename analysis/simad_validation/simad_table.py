"""Rows of the paper's siMAD table: MAD and siMAD (um) per test set, mean over the two runs of
each network of the dataset value of ranking_metrics.py (mean over subjects, then over the dataset's annotated main
lines; HEG (Tian)$^a$: ILM and BM only, the lines OCTAVE's labels have). Input: the metrics.csv of ranking_metrics.py for the sets test, ood, ood2 (same runs in each).
    python analysis/simad_validation/simad_table.py outputs/metrics_{test,ood,ood2}/metrics.csv [--all]
DukeDME (set ood): all A-scans scored, offset fitted on fluid-free A-scans (ranking_metrics.py --fluid offset_clean).
Run names (--names of ranking_metrics.py) as in METHODS; the TCCT, nnU-Net and SD-LayerNet runs are not part of
this repository; a network whose runs are missing from the input gets no column.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

METHODS = [("U-Net", ("S0_s0", "S0_s1")), ("TCCT", ("TCCT_s0", "TCCT_s1")), ("nnU-Net", ("nnUNet_r0", "nnUNet_r1")),
           ("SD-LayerNet", ("SDLN_s0", "SDLN_s1"))]
IN = [("OCTA500 (6mm)", "test", "octa500_6mm"), ("OCTA500 (3mm)", "test", "octa500_3mm"),
      ("DOCTR (Spectralis)", "test", "doctr_spectralis"), ("DukeAMD", "test", "a2a"), ("HCMS", "test", "hcms"),
      ("OCT5k", "test", "oct5k")]
# out-of-domain block (DukeDME and Isfahan with one annotation set each; the same-B-scans rows (SAME) are in the
# siMAD validation table and printed here only with --all)
OOD = [("HEG (Tian)", "test", "heg"), ("AROI", "test", "aroi_lines"), ("DukeDME (rater 1)", "ood", "chiu2015"),
       ("Isfahan (manual)", "ood2", "isfahan_manual"), ("OCTAVE", "ood2", "octave")]
LINES = {("ood2", "heg_obs"): {"ILM", "OB_RPE"}}     # table footnote a: ILM and BM only
SAME = [("HEG (Tian)$^a$", "ood2", "heg_obs"), ("HEG (OCTAVE)$^a$", "ood2", "heg_octave"),
        ("DukeDME rater 1", "ood", "chiu2015"), ("DukeDME rater 2", "ood", "chiu2015_r2"),
        ("Isfahan manual", "ood2", "isfahan_manual"), ("Isfahan semi-automatic", "ood2", "isfahan_semiauto"),
        ("OCT5k rater 1", "ood2", "oct5k_g1"), ("OCT5k rater 2", "ood2", "oct5k_g2"), ("OCT5k rater 3", "ood2", "oct5k_g3")]

vals = defaultdict(list)                       # (run, set, dataset, metric) -> per-line values
SHOW_ALL = "--all" in sys.argv
for path in [a for a in sys.argv[1:] if a != "--all"]:
    for r in csv.DictReader(open(path)):
        keep = LINES.get((r["set"], r["dataset"]))
        if r["metric"] in ("mad", "simad") and r["value"] not in ("", "nan") and (keep is None or r["item"] in keep):
            vals[(r["run"], r["set"], r["dataset"], r["metric"])].append(float(r["value"]))
_present = {k[0] for k in vals}                # columns only for the networks whose runs are in the input
METHODS = [(n, runs) for n, runs in METHODS if all(r in _present for r in runs)]


def cell(runs, st, ds, metric):
    per_run = [np.mean(vals[(r, st, ds, metric)]) for r in runs]
    assert all(vals[(r, st, ds, metric)] for r in runs), (runs, st, ds, metric)
    return float(np.mean(per_run))


def row(name, st, ds):
    v = [cell(runs, st, ds, m) for _, runs in METHODS for m in ("mad", "simad")]
    return v, f"  {name} & " + " & ".join(f"{x:.2f}" for x in v) + r" \\"


ins = []
for name, st, ds in IN:
    v, line = row(name, st, ds)
    ins.append(v)
    print(line)
print("  mean & " + " & ".join(f"{x:.2f}" for x in np.mean(ins, axis=0)) + r" \\")
print("  % out-of-domain")
for name, st, ds in OOD:
    print(row(name, st, ds)[1])
if SHOW_ALL:
    print("  % same B-scans")
    for name, st, ds in SAME:
        print(row(name, st, ds)[1])
print("  % OCTAVE siMAD per run: " + ", ".join(f"{m} " + " / ".join(f"{np.mean(vals[(r, 'ood2', 'octave', 'simad')]):.1f}"
                                                                      for r in runs) for m, runs in METHODS))
