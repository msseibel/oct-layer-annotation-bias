"""Evaluation split of the test set without the B-scan cap (the paper evaluates on all annotated B-scans).

data/splits_injection_v1.json keeps at most 100 equidistant B-scans per volume (a size decision for training). Every metric weights volumes and subjects equally, so the cap does not
balance anything in the evaluation. This file is splits_injection_v1.json without the `bscans` entries: the loader
(simple_sdnet.data.build_index) then keeps every B-scan whose ILM and BM are annotated in >= min_valid_frac (0.5)
of the columns. Volumes, subjects, diagnoses and splits are unchanged. Only the evaluation set `test` reads it
(evaluate_injection.TEST_SPLITS); training never does.

Run anywhere (json only):  python3 simple_sdnet/tools/make_alltest_split.py
"""
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SRC = os.path.join(REPO, "data", "splits_injection_v1.json")
DST = os.path.join(REPO, "data", "splits_injection_v1_alltest.json")


def main():
    spec = json.load(open(SRC))
    for ds, v in spec["datasets"].items():
        v.pop("bscans", None)
    spec["derived_from"] = "splits_injection_v1.json without `bscans` (make_alltest_split.py): every annotated B-scan"
    with open(DST, "w") as f:
        json.dump(spec, f, indent=1)
    print("wrote", DST)


if __name__ == "__main__":
    main()
