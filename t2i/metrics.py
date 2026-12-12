"""Evaluation metrics. All images are uint8 (N,3,64,64) tensors.

FID / IS: torchmetrics (torch-fidelity InceptionV3 'pt_inception-2015-12-05' FID weights). The 64x64 images are
resized to 299x299 with bilinear interpolation inside the feature extractor, features = 2048-d pool3 (FID) and
logits-1008 softmax (IS, 10 splits). Reported FID depends on the number of samples: always compare numbers
computed with the same n_real / n_fake (see docs/PROTOCOL.md).

CLIP score / retrieval: HF transformers CLIP ViT-B/32 (openai/clip-vit-base-patch32); images upsampled to 224.
"""
import numpy as np
import torch
import torch.nn.functional as F


class InceptionStats:
    """Holds one FID metric object whose real statistics are computed once (reset_real_features=False)."""

    def __init__(self, device):
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.inception import InceptionScore
        self.device = device
        self.fid = FrechetInceptionDistance(feature=2048, reset_real_features=False, normalize=False).to(device)
        self.inception = InceptionScore(normalize=False).to(device)
        self._real_set = False

    @torch.no_grad()
    def set_real(self, imgs_u8, bs=250):
        self.fid.reset()
        for i in range(0, len(imgs_u8), bs):
            self.fid.update(imgs_u8[i:i + bs].to(self.device), real=True)
        self._real_set = True

    @torch.no_grad()
    def fid_of(self, imgs_u8, bs=250):
        assert self._real_set
        self.fid.reset()  # keeps real features
        for i in range(0, len(imgs_u8), bs):
            self.fid.update(imgs_u8[i:i + bs].to(self.device), real=False)
        return float(self.fid.compute())

    @torch.no_grad()
    def is_of(self, imgs_u8, bs=250):
        self.inception.reset()
        for i in range(0, len(imgs_u8), bs):
            self.inception.update(imgs_u8[i:i + bs].to(self.device))
        m, s = self.inception.compute()
        return float(m), float(s)


def fid_between(real_u8, fake_u8, device):
    s = InceptionStats(device)
    s.set_real(real_u8)
    return s.fid_of(fake_u8)


def to_u8(gen_out):
    """generator output (B,12288) or (B,3,64,64) in [-1,1] -> uint8 (B,3,64,64)."""
    x = gen_out.reshape(gen_out.shape[0], 3, 64, 64)
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


class ClipScorer:
    def __init__(self, device, name="openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPTokenizer
        self.device = device
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def img_feats(self, imgs_u8, bs=250):
        out = []
        for i in range(0, len(imgs_u8), bs):
            x = imgs_u8[i:i + bs].to(self.device).float() / 255.
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            f = self.model.get_image_features(pixel_values=(x - self.mean) / self.std)
            out.append(F.normalize(f, dim=-1).float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def txt_feats(self, captions, bs=500):
        out = []
        for i in range(0, len(captions), bs):
            t = self.tok(captions[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            out.append(F.normalize(self.model.get_text_features(**t), dim=-1).float().cpu())
        return torch.cat(out)


def clip_consistency(img_f, txt_f, labels, n_cand=100, seed=0):
    """img_f[i] is paired with txt_f[i]; labels = class id of each pair.
    - clip_score: mean 100*cos(img_i, txt_i)   (matched)   and mean over a random caption of another class (mismatched)
    - retrieval: for each image, rank its own caption among n_cand-1 captions drawn from other classes;
      R@1 / R@5 / mean reciprocal rank. Chance R@1 = 1/n_cand."""
    g = np.random.RandomState(seed)
    n = len(img_f)
    labels = np.asarray(labels)
    matched = (img_f * txt_f).sum(1)
    mism = np.empty(n)
    r1 = r5 = mrr = 0.0
    for i in range(n):
        while True:
            neg = g.randint(0, n, size=n_cand - 1)
            neg = neg[labels[neg] != labels[i]]
            if len(neg) >= n_cand - 1:
                break
            neg = None
            # fall back: sample until enough negatives
            pool = np.where(labels != labels[i])[0]
            neg = g.choice(pool, n_cand - 1, replace=False)
            break
        cands = np.concatenate([[i], neg])
        sims = (txt_f[cands] @ img_f[i]).numpy()
        rank = int((sims > sims[0]).sum())  # 0 = best
        r1 += rank == 0
        r5 += rank < 5
        mrr += 1.0 / (rank + 1)
        mism[i] = float(img_f[i] @ txt_f[neg[0]])
    return {"clip_score_matched": float(100 * matched.mean()), "clip_score_mismatched": float(100 * mism.mean()),
            "retrieval_R1": r1 / n, "retrieval_R5": r5 / n, "retrieval_MRR": mrr / n, "n_cand": n_cand}
