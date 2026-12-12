"""What did the original splits/*.txt lists do? Compares them with Oxford's setid.mat and the class labels."""
import json, os, re, sys
import numpy as np
from scipy.io import loadmat

data, legacy = sys.argv[1], sys.argv[2]
lab = loadmat(f"{data}/imagelabels.mat")["labels"].ravel()
sid = loadmat(f"{data}/setid.mat")
oxford = {k: set(sid[k].ravel().tolist()) for k in ("trnid", "valid", "tstid")}
out = {}
cls = {}
for nm, f in (("train", "oxford_flower_train.txt"), ("valid", "oxford_flower_valid.txt"), ("test", "oxford_flower_test.txt")):
    rows = [l.split("\t")[0].strip() for l in open(f"{legacy}/{f}")]
    ids = {int(re.search(r"image_(\d+)", r).group(1)) for r in rows}
    cls[nm] = {int(lab[i - 1]) for i in ids}
    out[nm] = {"pairs": len(rows), "images": len(ids), "classes": len(cls[nm]),
               **{f"overlap_oxford_{k}": len(ids & v) for k, v in oxford.items()}}
out["test_classes_also_in_train"] = len(cls["test"] & cls["train"])
out["valid_classes_also_in_train"] = len(cls["valid"] & cls["train"])
print(json.dumps(out, indent=1))
