"""Floor / ceiling: FID and IS of REAL images against the real test images (what a perfect generator would approach)."""
import argparse, json, os
import numpy as np
import torch
from .data import load_cache
from .metrics import InceptionStats


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="results/runs/reference_real.json")
    a = p.parse_args(argv)
    dev = torch.device("cuda")
    c = load_cache(a.cache)
    te, tr, va = c["test"]["images"], c["train"]["images"], c["val"]["images"]
    st = InceptionStats(dev)
    st.set_real(te)
    r = {"n_test_images": len(te), "n_train_images": len(tr), "n_val_images": len(va)}
    r["fid_real_train_all_vs_test"] = st.fid_of(tr)
    rs = []
    for s in range(5):  # random equal-size subsets of train (n = n_test) -> comparable to the 1-caption-per-image FID
        idx = torch.from_numpy(np.random.RandomState(s).choice(len(tr), len(te), replace=False))
        rs.append(st.fid_of(tr[idx]))
    r["fid_real_train_subset_vs_test_mean"], r["fid_real_train_subset_vs_test_std"] = float(np.mean(rs)), float(np.std(rs))
    r["fid_real_val_vs_test"] = st.fid_of(va)
    r["is_real_test"] = st.is_of(te)
    r["is_real_train"] = st.is_of(tr)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
