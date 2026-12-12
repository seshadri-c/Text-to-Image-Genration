# Checkpoints

Generator-only weights (fp32, `{"G": state_dict, "epoch": selected epoch, "val_fid": ..., "args": training args}`), 12 files of
about 640 MB each (7.3 GB total; the 151 M-parameter 12288x12288 output layer dominates). The discriminators and optimiser states
are not released. Weights are **not** in git and **not** staged next to this repo (above the 200 MB limit); upload is pending the
owner's approval, so every link below is a placeholder.

Selection rule: the epoch with the lowest validation FID (20 validation classes, 5,000 fixed captions) within a fixed 100-epoch budget.
Test numbers for every file are in `results/runs/<name>.json` and aggregated in `results/RESULTS.md`.

| file | what | selected epoch | size (bytes) | sha256 | link |
|---|---|---|---|---|---|
| `orig_s0_best.pt` | original model (KL + BCE), seed 0 | 100 | 639646615 | `806e7b972959c73dfedd02023f7859b1eaa9f0c9ba6934c01d192d9ecd2f4c15` | [release](https://github.com/seshadri-c/Text-to-Image-Genration/releases/tag/v2.0-checkpoints) |
| `orig_s1_best.pt` | original model (KL + BCE), seed 1 | 55 | 639646615 | `73b0acb176446877abfbfc7dd8c55473327787de9dc31699afb7ef1b32621318` | hash only (not uploaded) |
| `orig_s2_best.pt` | original model (KL + BCE), seed 2 | 55 | 639646615 | `d1ed01dc0259d81e249665147054e29975f5fa0b63fc659b52d568bc2969e86b` | hash only (not uploaded) |
| `bce_s0_best.pt` | ablation: BCE-only generator loss, seed 0 | 25 | 639646392 | `112fac6cc88b7b2f82bf6fefd689718dbd8881a55f1b673a287ad8f2f85548c2` | hash only (not uploaded) |
| `bce_s1_best.pt` | ablation: BCE-only generator loss, seed 1 | 10 | 639646392 | `eababc6c02ae43f15aacf32a0d1a5ec3399ff9c9c727e190e5631274b5d83533` | hash only (not uploaded) |
| `bce_s2_best.pt` | ablation: BCE-only generator loss, seed 2 | 95 | 639646392 | `cb5190f304cd325e1944e2b8be1962e0c4c8fcd799a3531c4e10f4d9b2a4900d` | hash only (not uploaded) |
| `orig_nz_s0_best.pt` | original loss, noise path repaired, seed 0 | 45 | 639647284 | `532b349669a5edc444fdd7df4adb9b2f4a66872110f7d1dc94d45a3ece7e8056` | hash only (not uploaded) |
| `orig_nz_s1_best.pt` | original loss, noise path repaired, seed 1 | 55 | 639647284 | `9f7ab74ad9f8c0d843cee1ddf4b798f98675b1a911a9784fd84b8629a9e34c4f` | hash only (not uploaded) |
| `orig_nz_s2_best.pt` | original loss, noise path repaired, seed 2 | 50 | 639647284 | `ab5c2afa70d83d5b58e0f3d652a88d98cfa61675845c81158b390d7a73919538` | hash only (not uploaded) |
| `std_s0_best.pt` | BCE-only, conventional GAN recipe (diverged), seed 0 | 20 | 639646456 | `7e8129ff9fa1cb1fe0aff7c26fb1018cc9282e8e1a760d86c31b0f86d36313dd` | hash only (not uploaded) |
| `std_s1_best.pt` | BCE-only, conventional GAN recipe (diverged), seed 1 | 20 | 639646456 | `5b73616b30a9739225838863de643bb27fd33129b5f77e42073179738a895e10` | hash only (not uploaded) |
| `std_s2_best.pt` | BCE-only, conventional GAN recipe (diverged), seed 2 | 50 | 639646456 | `7155516b116845943e4fbc02d7f59ef0b8a64a7e8bff9dee1a3e02b1276c8974` | hash only (not uploaded) |

`SHA256SUMS` holds the same hashes (`sha256sum -c SHA256SUMS` after download).

## Model card

* **Model**: text-conditioned DC-GAN generator, 100-d noise + 384-d sentence embedding -> 64x64 RGB flower image (about 151 M parameters).
  Text encoder (not included, downloaded automatically): `sentence-transformers/all-MiniLM-L6-v2`.
* **Training data**: Oxford 102 Flowers (62 train classes, 5,878 images) with Reed et al. captions (58,780). Research use only
  (see `docs/DATA_LICENCES.md`; neither source states a licence).
* **Intended use**: educational / baseline for text-to-image GANs. Not a good generator: FID about 300 on unseen classes (real
  images from other classes: about 48), no sample diversity in the `orig*` models, colour blobs only. Do not use it to
  produce realistic flower images or as evidence of text understanding beyond coarse colour.
* **Evaluation**: `python -m t2i.evaluate --ckpt checkpoints/orig_s0_best.pt --cache cache.pt --tag orig_s0 --out results/runs`
  (needs the data cache from `scripts/prepare_data.py`); protocol in `docs/PROTOCOL.md`.
* **Inference**: `python generate.py --text "..." --ckpt checkpoints/orig_s0_best.pt`.
* **Known issues**: the original architecture ignores the noise input (see README findings); `std_*` checkpoints are diverged models kept for completeness.
