"""One command: python generate.py --text "a flower with white petals and a yellow centre" [--n 8] [--out out.png]
Writes a PNG grid of n images (64x64, upscaled x4 for viewing) sampled for the sentence."""
import argparse, os
import torch
from torchvision.utils import save_image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--ckpt", default="checkpoints/orig_best.pt", help="generator checkpoint (checkpoints/README.md)")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="generated.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if not os.path.exists(a.ckpt):
        raise SystemExit(f"checkpoint {a.ckpt} not found; see checkpoints/README.md for how to obtain it")
    from t2i.models import Generator
    from t2i.text import embed
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    G = Generator(bool(ck.get('args', {}).get('noise_fix', False)))
    G.load_state_dict({k: v.float() for k, v in ck["G"].items()})
    G = G.to(a.device).eval()
    torch.manual_seed(a.seed)
    e = embed([a.text]).to(a.device).repeat(a.n, 1)
    with torch.no_grad():
        x = G(e).reshape(a.n, 3, 64, 64).clamp(-1, 1)
    x = torch.nn.functional.interpolate((x + 1) / 2, scale_factor=4, mode="nearest")
    save_image(x, a.out, nrow=min(a.n, 8), padding=4)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
