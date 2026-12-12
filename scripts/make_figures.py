"""Figures from finished runs.  python scripts/make_figures.py --cache cache.pt --runs RUNS_DIR --out docs
 * samples_<run>.png : fixed-caption 8x8 grid. Row i = test caption i (8 fixed captions from 8 different unseen classes),
                       column j = noise seed j. Identical columns mean the generator ignores the noise.
 * curves.png        : validation FID vs epoch for every run (history.json).
"""
import argparse, glob, json, os
import numpy as np
import torch
from torchvision.utils import save_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="docs")
    ap.add_argument("--which", nargs="*", default=["orig_s0", "bce_s0", "orig_nz_s0", "bce_nz_s0"])
    a = ap.parse_args()
    from t2i.models import Generator
    from t2i.metrics import to_u8
    os.makedirs(a.out, exist_ok=True)
    c = torch.load(a.cache, weights_only=False)["test"]
    labs = c["img_labels"].numpy()
    caps, idx = [], []
    for cl in sorted(set(labs.tolist()))[::2][:8]:  # every 2nd test class -> 8 classes
        i = int(np.where(labs == cl)[0][0])  # first image of the class, its first caption
        j = int(np.where(c["cap_img"].numpy() == i)[0][0])
        idx.append(j); caps.append(f"class_{cl:05d}: {c['captions'][j]}")
    open(f"{a.out}/samples_captions.txt", "w").write("\n".join(f"row {r + 1}: {t}" for r, t in enumerate(caps)) + "\n")
    emb = c["emb"][idx]
    div = {}
    for w in a.which:
        p = f"{a.runs}/{w}/best.pt"
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        G = Generator(bool(ck["args"].get("noise_fix", False)))
        G.load_state_dict(ck["G"]); G.eval()
        rows = []
        with torch.no_grad():
            for r in range(8):
                torch.manual_seed(0)
                outs = [G(emb[r:r + 1], torch.randn(1, 100, 1, generator=torch.Generator().manual_seed(s))) for s in range(8)]
                rows.append(torch.cat([to_u8(o) for o in outs]))
        grid = torch.cat(rows).float() / 255
        # diversity: per-pixel std (0-255 scale) across the 8 noise draws of the same caption, averaged
        div[w] = float(torch.stack([r.float().std(0).mean() for r in rows]).mean())
        grid = torch.nn.functional.interpolate(grid, scale_factor=2, mode="nearest")
        save_image(grid, f"{a.out}/samples_{w}.png", nrow=8, padding=2)
        print("wrote", w, "epoch", ck.get("epoch"))
    json.dump(div, open(f"{a.out}/diversity.json", "w"), indent=1)
    print("noise diversity (mean per-pixel std over 8 noise draws, 0-255):", div)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    col = {"orig": "tab:blue", "bce": "tab:orange", "orig_nz": "tab:green", "bce_nz": "tab:red"}
    done = set()
    for f in sorted(glob.glob(f"{a.runs}/*_s*/history.json")):
        name = os.path.basename(os.path.dirname(f))
        v = name.rsplit("_s", 1)[0]
        h = [r for r in json.load(open(f))["history"] if "val_fid" in r]
        plt.plot([r["epoch"] for r in h], [r["val_fid"] for r in h], color=col.get(v, "gray"), alpha=.8,
                 label=v if v not in done else None)
        done.add(v)
    plt.xlabel("epoch"); plt.ylabel("validation FID"); plt.yscale("log")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{a.out}/curves.png", dpi=130)


if __name__ == "__main__":
    main()
