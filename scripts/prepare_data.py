"""Build the training cache: 64x64 images + 384-d sentence embeddings for the class-disjoint splits.

Inputs  (see scripts/download_data.sh): DATA/jpg/*.jpg, DATA/imagelabels.mat, DATA/reed/{text_c10,*classes.txt}
Output  : OUT cache.pt  and  splits/{train,val,test}_images.txt (committed to the repo)

Split   : the standard text-to-image class split of Reed et al. (ICML'16 / CVPR'16): 62 train + 20 val classes
          (= the 82 'trainval' classes) and 20 test classes. Test classes never appear in training or in checkpoint
          selection, so test captions describe flowers the model has never seen.
Images  : squashed (no crop, as in the original code) to 64x64 with PIL bilinear (antialiased), uint8.
"""
import argparse, os, re
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat


def read_list(p):
    return [l.strip() for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    reed = os.path.join(a.data, "reed", "ex") if os.path.isdir(os.path.join(a.data, "reed", "ex")) else os.path.join(a.data, "reed")
    labels = loadmat(os.path.join(a.data, "imagelabels.mat"))["labels"].ravel()  # 1..102, index = image id - 1
    cls_sets = {"train": read_list(f"{reed}/trainclasses.txt"), "val": read_list(f"{reed}/valclasses.txt"),
                "test": read_list(f"{reed}/testclasses.txt")}
    assert not (set(cls_sets["train"]) & set(cls_sets["val"])) and not (set(cls_sets["train"]) & set(cls_sets["test"])) \
        and not (set(cls_sets["val"]) & set(cls_sets["test"]))
    from t2i.text import load_encoder, embed, ENCODER
    enc = load_encoder(a.device)
    os.makedirs(a.splits_dir, exist_ok=True)
    cache = {"meta": {"encoder": ENCODER, "classes": cls_sets}}
    for split, classes in cls_sets.items():
        imgs, labs, ids, caps, cap_img = [], [], [], [], []
        for c in sorted(classes):
            cn = int(c.split("_")[1])
            for f in sorted(os.listdir(f"{reed}/text_c10/{c}")):
                iid = int(re.match(r"image_(\d+)\.txt", f).group(1))
                assert labels[iid - 1] == cn, (f, c, labels[iid - 1])
                lines = [l.strip() for l in open(f"{reed}/text_c10/{c}/{f}", encoding="utf-8", errors="replace") if l.strip()]
                assert len(lines) >= 10, (c, f, len(lines))
                im = Image.open(f"{a.data}/jpg/image_{iid:05d}.jpg").convert("RGB").resize((64, 64), Image.BILINEAR)
                imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
                labs.append(cn); ids.append(iid)
                for l in lines[:10]:
                    caps.append(l); cap_img.append(len(imgs) - 1)
        emb = embed(caps, enc)
        cache[split] = {"images": torch.stack(imgs), "img_labels": torch.tensor(labs), "img_ids": torch.tensor(ids),
                        "captions": caps, "cap_img": torch.tensor(cap_img), "emb": emb}
        with open(f"{a.splits_dir}/{split}_images.txt", "w") as f:
            for i, c in zip(ids, labs):
                f.write(f"image_{i:05d}\tclass_{c:05d}\n")
        print(split, "classes", len(classes), "images", len(imgs), "captions", len(caps), "emb", tuple(emb.shape), flush=True)
    torch.save(cache, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
