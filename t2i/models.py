"""Text-conditioned DC-GAN, architecture identical to the original course project (legacy/generator.py,
legacy/discriminator.py), cleaned up: no module-level side effects, noise drawn with torch (seedable).

Generator   : 100-d noise -> Conv1d encoder -> 384-d, concatenated with the 384-d sentence embedding (768 ch,
              1x1) -> 6 x (ConvTranspose2d + residual convs) -> 3x64x64 -> flatten -> Dense(12288) + Tanh.
Discriminator: strided residual conv encoder -> 512-d, concatenated with the 384-d embedding -> MLP -> sigmoid.
Images are in [-1, 1], flattened to 12288 on the generator output (as in the original).
"""
import torch
import torch.nn as nn

EMB_DIM = 384
NOISE_DIM = 100


class Conv1d(nn.Module):
    def __init__(self, cin, cout, k, stride, padding, residual=False):
        super().__init__()
        self.conv_block = nn.Sequential(nn.Conv1d(cin, cout, k, stride, padding), nn.BatchNorm1d(cout))
        self.act = nn.ReLU()
        self.residual = residual

    def forward(self, x):
        out = self.conv_block(x)
        if self.residual:
            out = out + x
        return self.act(out)


class Conv2d(nn.Module):
    def __init__(self, cin, cout, k, stride, padding, residual=False, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, k, stride, padding)]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        self.conv_block = nn.Sequential(*layers)
        self.act = nn.LeakyReLU()
        self.residual = residual

    def forward(self, x):
        out = self.conv_block(x)
        if self.residual:
            out = out + x
        return self.act(out)


class Conv2dTranspose(nn.Module):
    def __init__(self, cin, cout, k, stride, padding, output_padding=0):
        super().__init__()
        self.conv_block = nn.Sequential(nn.ConvTranspose2d(cin, cout, k, stride, padding, output_padding),
                                        nn.BatchNorm2d(cout))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.conv_block(x))


class Dense(nn.Module):
    def __init__(self, fin, fout, activation="sigmoid"):
        super().__init__()
        self.dense_layer = nn.Linear(fin, fout)
        self.act = {"sigmoid": nn.Sigmoid, "leakyrelu": nn.LeakyReLU, "tanh": nn.Tanh}[activation]()

    def forward(self, x):
        return self.act(self.dense_layer(x))


class Generator(nn.Module):
    """noise_fix=False reproduces the original code exactly. In the original, every noise Conv1d has kernel 1, stride 3,
    padding 1 on a length-1 input, so the single output position is a *zero-padding* position: the noise is multiplied
    by nothing and the generator is a deterministic function of the sentence embedding (see docs/PROTOCOL.md).
    noise_fix=True uses padding 0 so the 100-d noise really reaches the image generator."""

    def __init__(self, noise_fix=False):
        super().__init__()
        pad = 0 if noise_fix else 1
        c1 = lambda ci, co, r=False: Conv1d(ci, co, 1, 3, pad, residual=r)
        self.noise_encoder = nn.Sequential(
            c1(100, 128), c1(128, 128, True), c1(128, 128, True),
            c1(128, 256), c1(256, 256, True), c1(256, 256, True),
            c1(256, 384), c1(384, 384, True), c1(384, 384, True))
        layers = []
        for ci, co in [(768, 512), (512, 256), (256, 128), (128, 64), (64, 32)]:
            layers += [Conv2dTranspose(ci, co, 3, 2, 1, 1), Conv2d(co, co, 3, 1, 1, residual=True)]
        layers += [Conv2dTranspose(32, 16, 3, 2, 1, 1),
                   Conv2d(16, 16, 3, 1, 1, True), Conv2d(16, 16, 3, 1, 1, True)]
        for ci, co in [(16, 8), (8, 4), (4, 3)]:
            layers += [Conv2d(ci, co, 3, 1, 1), Conv2d(co, co, 3, 1, 1, True), Conv2d(co, co, 3, 1, 1, True)]
        layers += [nn.Flatten(), Dense(12288, 12288, "tanh")]
        self.image_generator = nn.Sequential(*layers)

    def forward(self, emb, noise=None):
        """emb: (B,384) or (B,384,1,1). Returns (B,12288) in [-1,1] (reshape to (B,3,64,64))."""
        emb = emb.reshape(emb.shape[0], EMB_DIM, 1, 1)
        if noise is None:
            noise = torch.randn(emb.shape[0], NOISE_DIM, 1, device=emb.device, dtype=emb.dtype)
        noise_emb = self.noise_encoder(noise).unsqueeze(3)
        return self.image_generator(torch.cat((noise_emb, emb), dim=1))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = [(3, 32, 4), (32, 64, 4), (64, 128, 4), (128, 256, 4), (256, 512, 2)]
        layers = []
        for ci, co, s in blocks:
            layers += [Conv2d(ci, co, 3, s, 1, norm=False),
                       Conv2d(co, co, 3, 1, 1, True, norm=False), Conv2d(co, co, 3, 1, 1, True, norm=False)]
        layers.append(nn.Flatten())
        self.image_discriminator = nn.Sequential(*layers)
        self.image_discriminator_final = nn.Sequential(
            Dense(896, 512, "leakyrelu"), Dense(512, 128, "leakyrelu"), Dense(128, 32, "leakyrelu"),
            Dense(32, 8, "leakyrelu"), Dense(8, 1, "sigmoid"))

    def forward(self, image, emb):
        feat = self.image_discriminator(image.reshape(image.shape[0], 3, 64, 64))
        return self.image_discriminator_final(torch.cat((feat, emb.reshape(emb.shape[0], EMB_DIM)), 1))
