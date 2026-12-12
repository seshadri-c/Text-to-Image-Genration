import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2i.models import Generator, Discriminator
from t2i.metrics import to_u8, clip_consistency
from t2i.data import Split


def test_generator_discriminator_shapes():
    G, D = Generator().eval(), Discriminator().eval()
    e = torch.randn(3, 384)
    x = G(e)
    assert x.shape == (3, 12288) and x.abs().max() <= 1.0
    assert D(x, e).shape == (3, 1)
    assert 100e6 < sum(p.numel() for p in G.parameters()) < 200e6  # dominated by the 12288x12288 dense layer


def test_original_generator_ignores_noise_fixed_one_uses_it():
    e = torch.randn(1, 384)
    G = Generator().eval()
    assert torch.allclose(G(e, torch.randn(1, 100, 1)), G(e, torch.randn(1, 100, 1)))  # legacy bug: noise has no effect
    assert not torch.allclose(G(e, torch.randn(1, 100, 1)), G(torch.randn(1, 384), torch.randn(1, 100, 1)))  # text matters
    Gf = Generator(noise_fix=True).eval()
    assert not torch.allclose(Gf(e, torch.randn(1, 100, 1)), Gf(e, torch.randn(1, 100, 1)))


def test_to_u8():
    x = torch.tensor([[-2., -1., 0., 1., 2.]]).repeat(1, 2457).reshape(1, 12285)[:, :12285]
    x = torch.cat([x, torch.zeros(1, 3)], 1)
    u = to_u8(x)
    assert u.dtype == torch.uint8 and u.shape == (1, 3, 64, 64) and u.min() == 0 and u.max() == 255


def test_clip_consistency_perfect_and_chance():
    g = np.random.RandomState(0)
    f = torch.nn.functional.normalize(torch.tensor(g.randn(300, 32), dtype=torch.float32), dim=-1)
    labels = np.repeat(np.arange(30), 10)
    r = clip_consistency(f, f.clone(), labels, n_cand=50)
    assert r["retrieval_R1"] == 1.0 and r["clip_score_matched"] > r["clip_score_mismatched"]
    t = torch.nn.functional.normalize(torch.tensor(g.randn(300, 32), dtype=torch.float32), dim=-1)
    assert clip_consistency(f, t, labels, n_cand=50)["retrieval_R1"] < 0.2  # chance 0.02


def test_split_batches():
    cache = {"train": {"images": torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8), "emb": torch.randn(8, 384),
                       "cap_img": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), "captions": ["c"] * 8, "img_labels": torch.tensor([1, 1, 2, 2])}}
    s = Split(cache, "train", "cpu")
    e, x = next(s.batches(5))
    assert e.shape == (5, 384) and x.shape == (5, 12288) and x.min() >= -1 and x.max() <= 1


def test_class_disjoint_splits_if_present():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fs = {s: os.path.join(root, "splits", f"{s}_images.txt") for s in ("train", "val", "test")}
    if not all(os.path.exists(f) for f in fs.values()):
        return
    cl, im = {}, {}
    for s, f in fs.items():
        rows = [l.split() for l in open(f)]
        im[s], cl[s] = {r[0] for r in rows}, {r[1] for r in rows}
    assert len(cl["train"]) == 62 and len(cl["val"]) == 20 and len(cl["test"]) == 20
    assert not (cl["train"] & cl["val"]) and not (cl["train"] & cl["test"]) and not (cl["val"] & cl["test"])
    assert len(im["train"]) + len(im["val"]) + len(im["test"]) == 8189
