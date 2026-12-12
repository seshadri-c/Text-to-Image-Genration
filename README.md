# Text-to-Image-Genration (v2): text-conditioned DC-GAN on Oxford 102 Flowers

A small text-conditioned DC-GAN (64x64 images, 384-d sentence embeddings, 10 captions per image), originally a 2021 computer-vision
course project, rebuilt as a reproducible, honestly evaluated release: pinned environment, class-disjoint train / val / test
split, FID / Inception Score / CLIP-based text-image consistency, three seeds, an ablation, and released checkpoints.
The original report was qualitative only; **this repo adds the first quantitative numbers, and they are poor**: the model is a
blurry-blob generator (FID about 300 on unseen classes, against about 48 for real images from other classes).
The old project files are untouched under `legacy/`. A short technical report is in [docs/REPORT.pdf](docs/REPORT.pdf).

![8x8 fixed-caption grid of the original model](docs/samples_orig_s0.png)

*Fixed-caption 8x8 grid of the original configuration (seed 0, selected epoch). Each **row** is one caption of an unseen test class
(`docs/samples_captions.txt`); each **column** uses a different noise seed. The columns are identical because the original
generator ignores its noise input (see "Findings").*

## Results (unseen-class test split, mean +- std over 3 seeds)

| metric | orig (n=3) | bce (n=3) | orig_nz (n=3) | std (n=3) |
|---|---|---|---|---|
| FID, 1 caption/image (n=1155) | 300.0 +- 6.1 | 447.3 +- 18.0 | 330.4 +- 26.0 | 404.7 +- 37.8 |
| FID, all test captions (n_fake=11550) | 294.9 +- 5.4 | 447.3 +- 18.0 | 329.5 +- 26.4 | 404.0 +- 37.7 |
| Inception Score | 1.84 +- 0.22 | 1.00 +- 0.00 | 1.21 +- 0.09 | 1.13 +- 0.06 |
| CLIP score matched | 20.80 +- 1.19 | 18.31 +- 0.55 | 17.96 +- 0.84 | 17.62 +- 1.44 |
| CLIP score mismatched | 19.14 +- 1.07 | 18.30 +- 0.55 | 17.22 +- 0.37 | 17.61 +- 1.44 |
| Retrieval R@1 (1 of 100) | 0.034 +- 0.003 | 0.010 +- 0.000 | 0.019 +- 0.006 | 0.010 +- 0.001 |
| Retrieval R@5 (1 of 100) | 0.149 +- 0.012 | 0.050 +- 0.001 | 0.087 +- 0.026 | 0.049 +- 0.001 |
| selected epoch (best val FID) | 70 +- 21 | 43 +- 37 | 50 +- 4 | 30 +- 14 |

Real-image reference (same extractor): IS real test = 3.80; CLIP matched score real = 27.77, mismatched = 24.75, R@1 = 0.133, R@5 = 0.359

Real-vs-real FID floor (same extractor, same n where stated): real train images (n=5878) vs real test (n=1155): 40.79; random 1,155-image subsets of real train vs real test: 47.56 +- 0.78 (5 draws); real val (n=1156) vs real test: 54.20.

Lower FID is better; higher IS / CLIP / retrieval is better. How the numbers are computed, and why they can be trusted (and
where they cannot), is in [docs/PROTOCOL.md](docs/PROTOCOL.md). Per-run JSON: `results/runs/` (test metrics) and `results/histories/` (per-epoch losses, validation FID).

Variants: `orig` = the original model and loss (generator loss = KL + BCE); `bce` = ablation, standard cGAN generator loss
(BCE only), everything else identical; `orig_nz` = original loss with the noise path repaired (extra experiment);
`std` = BCE-only with a conventional GAN recipe (Adam 2e-4, betas 0.5, working noise, generator in train mode in the
discriminator step; extra experiment). Checkpoint = epoch with the lowest validation FID within a fixed 100-epoch budget.

### Findings (all measured, see PROTOCOL.md for the caveats)

1. **The KL term carries the model; the adversarial part barely trains.** With the original optimiser settings (discriminator
   lr 1e-5) the discriminator loss sits at ln 2 = 0.693 for the whole run, i.e. the discriminator gives the generator almost no
   signal. Removing the KL term (`bce`) gives a collapsed generator (the same noise-texture image for every caption: IS 1.00, FID 447, retrieval at chance).
   "KL" here is `KLDiv(log_softmax(G(z,t)), log_softmax(x))` over the 12,288 flattened pixel values: a softmax-normalised
   image-regression loss. So the original model is, in effect, a text-to-image regressor with a weak GAN term.
2. **The original generator ignores its noise input.** The noise `Conv1d`s have kernel 1, stride 3, padding 1 on a length-1
   sequence, so they only ever see zero padding (`tests/test_basic.py::test_original_generator_ignores_noise_fixed_one_uses_it`).
   Every caption maps to exactly one image: the noise diversity (per-pixel std over 8 noise draws, 0-255 scale) is 0.0
   (identical columns in the grid, `docs/diversity.json`). Repairing the path (`orig_nz`) did not help: FID is worse
   (330 vs 300) and the trained generator still essentially ignores the noise (diversity 0.8 of 255), the KL/regression term
   rewards a deterministic output.
3. **The old split overstated generalisation.** The 2021 train / valid / test lists contain all 102 classes in every split
   (they are Oxford's image-level `setid.mat` lists with the roles swapped); here the 20 test classes are never seen.
4. **A conventional GAN recipe diverged with this architecture.** `std` (BCE only, Adam 2e-4 / betas 0.5 for both nets, working noise,
   generator in train mode in the D step) trained for a few epochs and then the discriminator saturated (BCE loss in the thousands
   in the logs for seed 1): FID 405 +- 38, outputs are noise textures. I did not tune it further; the discriminator (no normalisation,
   residual LeakyReLU stack, sigmoid + `BCELoss`) is probably the reason, this is a negative result, not a claim about cGANs.
5. **Real-vs-real floor:** real train images vs real test images give FID 41 to 54 (different flower classes, n = 1,155 to 5,878);
   a perfect generator for unseen classes would still sit in that range at this sample size. IS of real test images = 3.8 and
   CLIP retrieval R@1 of real images = 0.133 (chance 0.01): the metrics themselves are weak at 64x64.
6. Validation FID is still decreasing at epoch 100 for several runs (`docs/curves.png`); the models are under-trained relative to the
   original run of more than 380 epochs. The budget (100 epochs) was fixed in advance and not tuned on test.

## Failure cases

`results/runs/<run>_failures.png` shows the 16 test captions with the lowest CLIP score (generated | real image of that caption
for each pair), `..._failures.txt` lists the captions. Typical failures: multi-colour or structurally specific descriptions
(three drooping petals with veins, cone-shaped white petals) map to a generic colour blob of the dominant colour; the model
captures colour and rough blob layout but no petal shape or fine structure.

## Quickstart

Tested on Python 3.10, one NVIDIA GPU (training, FID and CLIP evaluation need CUDA; `generate.py` also runs on CPU).

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -c constraints.txt -r requirements.txt

bash scripts/download_data.sh data                 # Oxford 102 images + Reed et al. captions (not redistributed, see docs/DATA_LICENCES.md)
PYTHONPATH=. python scripts/prepare_data.py --data data --out cache.pt --splits_dir splits   # 64x64 cache + MiniLM embeddings
PYTHONPATH=. python -m t2i.reference --cache cache.pt                                        # real-vs-real FID/IS floor

# train + evaluate one configuration (3 seeds x {orig,bce} is what scripts/run_all.sh does)
python -m t2i.train    --loss orig --seed 0 --cache cache.pt --out runs/orig_s0          # 100 epochs, val FID every 5
python -m t2i.evaluate --ckpt runs/orig_s0/best.pt --cache cache.pt --tag orig_s0 --out results/runs
python scripts/aggregate.py                                                                 # -> results/RESULTS.md
python scripts/make_figures.py --cache cache.pt --runs runs --out docs                      # sample grids + curves
bash scripts/run_all.sh data work                                                           # everything, one command
```

Extra variants: `--noise_fix` (repaired noise path), `--recipe std --loss bce` (conventional GAN recipe).
`scripts/job_seed.sh` is the SLURM-style wrapper used for the reported runs (3 GPUs, one seed each).

**One-command inference** (after downloading a checkpoint, see `checkpoints/README.md`):

```bash
python generate.py --text "a flower with bright yellow petals and a dark centre" --ckpt checkpoints/orig_s0_best.pt --n 8 --out out.png
```

## Checkpoints

See [checkpoints/README.md](checkpoints/README.md) (sizes, sha256, model card, link placeholders hash only (not uploaded)).

## Repository layout

```
t2i/              models.py (G/D, identical architecture to the original), train.py, evaluate.py, reference.py, metrics.py, text.py, data.py
generate.py       one-command inference
scripts/          download_data.sh, prepare_data.py, run_all.sh, job_seed.sh (SLURM), aggregate.py, make_figures.py, analyze_legacy_splits.py, stage_checkpoints.sh
splits/           train/val/test image lists (class-disjoint, image id + class id; no pixels, no captions)
results/          runs/*.json (one per run), RESULTS.md (generated)
docs/             PROTOCOL.md, DATA_LICENCES.md, sample grids, curves
tests/            CPU unit tests (python -m pytest tests)
legacy/           the original 2021 code, report, slides, 100 sample figures and old split lists
```

## Limitations

* Quality is low (blurry colour blobs, no diversity in the original model); no human evaluation; FID at n = 1,155 reference images is
  noisy and biased; 20 test classes; a single 100-epoch budget; 3 seeds only.
* The sentence encoder is a documented choice (`all-MiniLM-L6-v2`): the original report only says "BERT, 384-d".
* CLIP score/retrieval on 64x64 images are weak proxies (real images only reach R@1 = 0.13).
* The original code's quirks (generator in `eval()` mode during the discriminator step, dead noise, 151 M-parameter output layer)
  are preserved in the `orig` configuration on purpose.

## Citation, data and licences

Code: the original repository shipped no licence file; none is added here (to be decided by the maintainer before publishing). Data are **not** included: Oxford 102
Flowers (Nilsback and Zisserman, ICVGIP 2008) and the captions of Reed et al. (CVPR 2016); see
[docs/DATA_LICENCES.md](docs/DATA_LICENCES.md). Method follows Reed et al., *Generative Adversarial Text to Image Synthesis*, ICML 2016.

Original authors: Seshadri Mazumder, Zeeshan Khan, K. N. Amruth Sagar (IIIT Hyderabad, course project CS7.505, instructor Prof. Anoop Namboodiri).
The previous README is kept at `legacy/README.md`.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Datasets and pretrained models used here keep their own licences; no dataset is redistributed. Trained weights follow the terms of the data they were trained on (see the checkpoint cards).
