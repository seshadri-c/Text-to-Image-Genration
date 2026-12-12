"""Held-out evaluation. python -m t2i.evaluate --ckpt X.pt --cache cache.pt --tag orig_s0 --out results/runs
Split = unseen-class test split (20 flower classes never used for training or checkpoint selection).
Generates one image per test caption (fixed noise seed), then FID / IS / CLIP consistency."""
import argparse, json, os
import numpy as np
import torch
from torchvision.utils import save_image, make_grid
from .models import Generator
from .data import load_cache, Split
from .metrics import InceptionStats, to_u8, ClipScorer, clip_consistency


@torch.no_grad()
def generate_all(G, split, seed, dev, bs=500):
    torch.manual_seed(seed)
    G.eval()
    return torch.cat([to_u8(G(split.emb[i:i + bs])).cpu() for i in range(0, split.n_cap, bs)])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results/runs")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    assert torch.cuda.is_available()
    dev = torch.device("cuda")
    cache = load_cache(a.cache)
    sp = Split(cache, a.split, dev)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    G = Generator(bool(ck.get('args', {}).get('noise_fix', False)))
    G.load_state_dict({k: v.float() for k, v in ck["G"].items()})
    G = G.to(dev)
    fake = generate_all(G, sp, a.seed, dev)  # (n_cap,3,64,64) uint8
    real = sp.images.cpu()
    st = InceptionStats(dev)
    st.set_real(real)
    res = {"tag": a.tag, "ckpt": os.path.basename(a.ckpt), "ckpt_epoch": ck.get("epoch"), "split": a.split,
           "n_real_images": int(len(real)), "n_fake_images": int(len(fake))}
    res["fid_all_captions"] = st.fid_of(fake)
    # one caption per real image -> same n as the real set (removes the n_fake > n_real asymmetry)
    g = np.random.RandomState(0)
    first = np.array([g.choice(np.where(sp.cap_img.cpu().numpy() == i)[0]) for i in range(sp.n_img)])
    res["fid_one_caption_per_image"] = st.fid_of(fake[first])
    res["is_mean"], res["is_std"] = st.is_of(fake)
    res["is_real_mean"], res["is_real_std"] = st.is_of(real)
    # text-image consistency
    cs = ClipScorer(dev)
    labels = sp.cap_labels.numpy() if hasattr(sp.cap_labels, "numpy") else np.asarray(sp.cap_labels)
    tf = cs.txt_feats(sp.captions)
    ff = cs.img_feats(fake)
    res["clip_fake"] = clip_consistency(ff, tf, labels)
    rf = cs.img_feats(real)[sp.cap_img.cpu()]  # real image paired with each of its captions
    res["clip_real"] = clip_consistency(rf, tf, labels)
    per = (ff * tf).sum(1).numpy()
    res["clip_per_caption_min_max"] = [float(per.min()), float(per.max())]
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.tag}.json"), "w"), indent=1)
    # failure cases: the 16 captions with the lowest CLIP score -> grid (generated | real), captions in a txt
    worst = np.argsort(per)[:16]
    fc = []
    for i in worst:
        fc += [fake[i], real[sp.cap_img[i].item()]]
    save_image(make_grid(torch.stack(fc).float() / 255, nrow=8, padding=2), os.path.join(a.out, f"{a.tag}_failures.png"))
    with open(os.path.join(a.out, f"{a.tag}_failures.txt"), "w") as f:
        for r, i in enumerate(worst):
            f.write(f"{r // 4}/{(r % 4)}\tclip={per[i]:.3f}\t{sp.captions[i]}\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
