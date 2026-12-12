"""Loads the cache built by scripts/prepare_data.py and serves GPU-resident batches."""
import torch

SPLITS = ("train", "val", "test")


def load_cache(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class Split:
    """All (image, caption) pairs of one class split, tensors kept on `device`.
    images: uint8 (n_img,3,64,64); emb: float (n_cap,384); cap_img: image index of every caption."""

    def __init__(self, cache, name, device):
        d = cache[name]
        self.name = name
        self.images = d["images"].to(device)
        self.emb = d["emb"].to(device)
        self.cap_img = d["cap_img"].to(device)
        self.captions = d["captions"]
        self.img_labels = d["img_labels"]
        self.cap_labels = self.img_labels[d["cap_img"]]
        self.n_img, self.n_cap = len(self.images), len(self.emb)

    def batches(self, bs, gen=None, shuffle=True):
        idx = torch.randperm(self.n_cap, generator=gen).to(self.emb.device) if shuffle \
            else torch.arange(self.n_cap, device=self.emb.device)
        for i in range(0, self.n_cap, bs):
            j = idx[i:i + bs]
            yield self.emb[j], self.images[self.cap_img[j]].float().div_(127.5).sub_(1.0).flatten(1)
