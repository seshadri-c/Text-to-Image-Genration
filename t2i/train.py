"""Train the text-conditioned DC-GAN. python -m t2i.train --loss {orig,bce} --seed S --out runs/NAME
 orig : generator loss = KL(log_softmax(G(z,t)), log_softmax(real)) + BCE(D(G(z,t),t), 1)   (original project)
 bce  : generator loss = BCE(D(G(z,t),t), 1) only                                          (standard cGAN loss)
Everything else is identical (architecture, optimisers, lr, batch size, G.eval() during the D step, ...)."""
import argparse, json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from .models import Generator, Discriminator
from .data import load_cache, Split
from .metrics import InceptionStats, to_u8


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--loss", choices=["orig", "bce"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr_g", type=float, default=1e-4)
    p.add_argument("--lr_d", type=float, default=1e-5)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--n_val_caps", type=int, default=5000)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--noise_fix", action="store_true", help="extra experiment: make the noise path actually work")
    p.add_argument("--recipe", choices=["original", "std"], default="original",
                   help="std = common cGAN recipe: Adam(2e-4, betas 0.5/0.999) for both nets, generator in train() mode "
                        "during the D step, working noise path, BCE-only loss (use with --loss bce)")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = get_args(argv)
    assert torch.cuda.is_available(), "CUDA required (no silent CPU fallback)"
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    cache = load_cache(a.cache)
    tr, va = Split(cache, "train", dev), Split(cache, "val", dev)
    g = torch.Generator().manual_seed(a.seed)
    vsel = torch.randperm(va.n_cap, generator=torch.Generator().manual_seed(123))[: a.n_val_caps].to(dev)  # fixed across runs
    if a.recipe == "std":
        a.noise_fix, a.lr_g, a.lr_d = True, 2e-4, 2e-4
    betas = (0.5, 0.999) if a.recipe == "std" else (0.9, 0.999)
    G, D = Generator(a.noise_fix).to(dev), Discriminator().to(dev)
    oG = torch.optim.Adam(G.parameters(), lr=a.lr_g, betas=betas)
    oD = torch.optim.Adam(D.parameters(), lr=a.lr_d, betas=betas)
    bce, kl = nn.BCELoss(), nn.KLDivLoss(reduction="batchmean", log_target=True)
    stats = InceptionStats(dev)
    stats.set_real(va.images.cpu())
    hist, best, ep0 = [], float("inf"), 0
    last = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); oG.load_state_dict(ck["oG"]); oD.load_state_dict(ck["oD"])
        hist, best, ep0 = ck["hist"], ck["best"], ck["epoch"]
        g.set_state(ck["rng_g"]); torch.set_rng_state(ck["rng"].cpu()); torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        print("resumed from epoch", ep0, flush=True)
    t0 = time.time()
    for ep in range(ep0, a.epochs):
        s = dict(g_kl=0., g_adv=0., d_real=0., d_fake=0., n=0)
        for emb, real in tr.batches(a.bs, g):
            B = emb.shape[0]
            ones, zeros = torch.ones(B, 1, device=dev), torch.zeros(B, 1, device=dev)
            # --- generator step (D in eval mode) ---
            G.train(); D.eval()
            fake = G(emb)
            adv = bce(D(fake, emb), ones)
            klv = kl(F.log_softmax(fake, dim=1), F.log_softmax(real, dim=1))
            loss_g = (klv + adv) if a.loss == "orig" else adv
            oG.zero_grad(set_to_none=True); loss_g.backward(); oG.step()
            # --- discriminator step (G in eval mode, as in the original code) ---
            D.train(); G.train() if a.recipe == "std" else G.eval()
            with torch.no_grad():
                fake = G(emb)
            lr_, lf_ = bce(D(real, emb), ones), bce(D(fake, emb), zeros)
            oD.zero_grad(set_to_none=True); (lr_ + lf_).backward(); oD.step()
            s["g_kl"] += klv.item(); s["g_adv"] += adv.item(); s["d_real"] += lr_.item(); s["d_fake"] += lf_.item(); s["n"] += 1
        rec = {"epoch": ep + 1, **{k: v / s["n"] for k, v in s.items() if k != "n"}, "time_s": time.time() - t0}
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            G.eval()
            with torch.no_grad():
                fk = torch.cat([to_u8(G(va.emb[vsel[i:i + 500]])) for i in range(0, len(vsel), 500)]).cpu()
            rec["val_fid"] = stats.fid_of(fk)
            if rec["val_fid"] < best:
                best = rec["val_fid"]; rec["is_best"] = True
                torch.save({"G": G.state_dict(), "epoch": ep + 1, "val_fid": best, "args": vars(a)}, os.path.join(a.out, "best.pt"))
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(), "hist": hist + [rec],
                        "best": best, "epoch": ep + 1, "rng_g": g.get_state(), "rng": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state(), "args": vars(a)}, last)
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump({"args": vars(a), "history": hist, "best_val_fid": best}, open(os.path.join(a.out, "history.json"), "w"))
    torch.save({"G": G.state_dict(), "epoch": a.epochs, "args": vars(a)}, os.path.join(a.out, "final.pt"))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
