"""Dump the evaluation-v2 input crops of a few B-scans for the figure fig_id_prompt.py.

The crops are the exact model inputs of the evaluate_s3b_s1v2.py caches (checksum asserted), so the cached prompted
lines can be drawn on them. CPU only.
Usage: python analysis/injection/id_prompt_crops.py --run <ID model run> --pick heg:<vol>:<slice> ... --out <npz>
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)


def main():
    import evaluate_style_prompt as es
    from omegaconf import OmegaConf
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pick", nargs="+", required=True, help="dataset:volume:slice")
    ap.add_argument("--data_root", default=os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct")))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(a.run, "config_resolved.yaml")), resolve=True)
    z = np.load(os.path.join(a.run, "eval_s3b", "pred_test_last_v3.npz"))   # evaluation v3: every annotated B-scan
    want = [tuple(p.split(":")) for p in a.pick]
    recs = es.records(cfg, "test", a.data_root, 0, 0)
    assert len(recs) == len(z["volume"])
    idx = [next(i for i, r in enumerate(recs) if r["dataset"] == d and r["volume"] == v and int(r["slice_index"]) == int(s))
           for d, v, s in want]
    ds = es.loader([recs[i] for i in idx], cfg, 1, 0).dataset
    out = {}
    for n, i in enumerate(idx):
        b = ds[n]
        img = np.asarray(b["img"], dtype=np.float64)
        assert np.isclose(img.sum(), z["checksum"][i], rtol=1e-6), (want[n], img.sum(), z["checksum"][i])
        out[f"img_{n}"] = img[0].astype(np.float32)
        out[f"row_{n}"] = np.int64(i)
    np.savez_compressed(a.out, picks=np.array(a.pick), **out)
    print("->", a.out, idx)


if __name__ == "__main__":
    main()
