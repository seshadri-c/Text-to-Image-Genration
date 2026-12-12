# Evaluation protocol, deviations and limitations

## What the original project did (and why its splits cannot support a quantitative claim)

* The 2021 course project evaluated **qualitatively only** (a handful of sentence / prediction / target triples).
* `legacy/splits/*.txt` (train 61,490 / valid 10,200 / test 10,200 image-caption pairs) are Oxford's official
  `setid.mat` image lists **with the roles swapped** (`scripts/analyze_legacy_splits.py`, output in `docs/legacy_split_analysis.json`): the large 6,149-image list
  (`tstid`) is "train", `valid` is "valid", and the small `trnid` list (1,020 images) is "test".
  The three lists are disjoint at image level, but **all 102 classes occur in all three lists** (6,149 / 1,020 / 1,020 images
  covering 102 / 102 / 102 classes). The model therefore saw the flower species of every "test" sentence in training, and the
  validation list was not used for model selection (`train.py` loops forever and checkpoints every epoch).
* Original losses (as coded): generator = `KLDiv(log_softmax(G(z,t)), log_softmax(x))` over the flattened 12,288 pixels
  (a softmax over pixel values, i.e. an image-reconstruction term, not a distribution of anything) + BCE adversarial loss;
  discriminator = BCE(real,1) + BCE(fake,0). LPIPS appears in the report slides but not in the code.

## Protocol used here

**Data.** Oxford 102 Flowers (8,189 images, 102 classes) with the Reed et al. captions (10 per image). Class split of the
text-to-image literature (Reed et al. 2016; also used by StackGAN, AttnGAN, ...): 62 *train* classes, 20 *val* classes
(= 82 "trainval" classes) and 20 *test* classes.

| split | classes | images | captions | role |
|---|---|---|---|---|
| train | 62 | 5,878 | 58,780 | fit the generator and discriminator |
| val | 20 | 1,156 | 11,560 | pick the checkpoint (best FID, 5,000 fixed val captions) |
| test | 20 | 1,155 | 11,550 | **final numbers only**, classes never seen in training or selection |

The test split is never used for anything but the final evaluation of the already selected checkpoints.

**Training budget stated in advance:** 100 epochs (11.5k iterations, batch 512, Adam 1e-4 G / 1e-5 D as in the original);
FID on validation captions every 5 epochs; the evaluated checkpoint is the epoch with the lowest validation FID
(`best.pt`). Three seeds (0, 1, 2) per configuration. The original ran for more than 380 epochs on a different split.

**Generation for evaluation.** One image is generated for **every test caption** (11,550 images), generator in `eval()`
mode, fixed noise seed. Images are 64x64 RGB, uint8 after rounding.

**FID.** `torchmetrics.image.fid.FrechetInceptionDistance(feature=2048, normalize=False)` (torch-fidelity's port of the
TF Inception-2015-12-05 FID weights, sha256 prefix 6726825d), 64x64 uint8 images, bilinear up-sampling to 299x299 inside the
extractor, 2048-d pool features. Reference set = all 1,155 real test images (resized to 64x64 exactly like the training
images). Reported two ways because FID depends on the sample sizes:
(i) `fid_all_captions`: 11,550 generated vs 1,155 real; (ii) `fid_one_caption_per_image`: 1,155 generated (one random
caption per test image, fixed) vs the same 1,155 real images. Only compare numbers with the same n. FID values at n = 1,155
are strongly biased upwards (the covariance estimate of a 2048-d feature from ~1k samples is rank-deficient).
**Floor:** `python -m t2i.reference` computes FID of *real* images against the real test images:
all 5,878 real train images vs test, five random 1,155-image subsets of train vs test, and the 1,156 real val images vs test
(these are different classes, so they also show how much FID is driven by class mix alone).

**Inception Score.** `torchmetrics.image.inception.InceptionScore(normalize=False)`, 10 splits, over the 11,550 generated
images; the IS of the 1,155 real test images with the same code is reported next to it (IS is a saturating, ImageNet-class
metric and is weakly informative for flowers).

**Text-image consistency (CLIP).** HF `openai/clip-vit-base-patch32`; images bicubically up-sampled 64 -> 224.
`clip_score` = 100 x cosine(image, own caption) averaged over the 11,550 pairs, reported next to the *mismatched* score
(same images, a caption of a different class), and *retrieval*: for each generated image, rank its caption among 99 captions
sampled from other classes (R@1 / R@5 / MRR; chance R@1 = 0.01). The same numbers are computed with the **real** test image
paired to its own captions as an upper bound. CLIP is not trained on 64x64 images, so absolute values are low even for real
images; use the real-image row and the matched-minus-mismatched gap as the yardstick.

**Aggregation.** `scripts/aggregate.py` -> `results/RESULTS.md` (mean +- std over the seeds; std is the population std,
n = 3).

## Deviations from the original (all intentional, all listed)

1. Splits: class-disjoint Reed split instead of Oxford image lists (above).
2. Text encoder: the report says "BERT ... 384 dimensional embedding" and nothing else (the encoding script is not in the
   repo; BERT-base would be 768-d). **Documented choice: `sentence-transformers/all-MiniLM-L6-v2`** (384-d, L2-normalised).
   The original embeddings cannot be recovered, so numbers are not comparable to the 2021 run even qualitatively.
3. Image resize: PIL antialiased bilinear squash to 64x64 (original: `cv2.resize`, squash, no antialias).
4. Noise is drawn with `torch.randn` (seedable) instead of `np.random.normal`; `nn.DataParallel` removed; the data are kept on the GPU.
5. Epoch budget (100) and validation-FID checkpoint selection instead of an endless loop.
6. **Dead noise path in the original generator (kept, and measured).** All nine noise `Conv1d` layers use kernel 1,
   stride 3, padding 1 on a length-1 sequence, so the only output position is a zero-padding position: the noise input is
   multiplied by nothing, and the original generator is a deterministic function of the sentence embedding
   (`tests/test_basic.py` asserts this). The faithful "original" configuration here keeps this behaviour. Variants with the
   suffix `_nz` set padding to 0 (the noise path then works); this is an *extra* experiment, not part of the original model.
7. Kept as in the original although questionable: the discriminator step runs the generator in `eval()` mode (BatchNorm running
   statistics), the generator step runs the discriminator in `eval()` mode, no label smoothing, 1:1 update ratio, fully-connected
   12288x12288 output layer (151 M parameters), sigmoid + `BCELoss`.

## Ablation

`orig`: generator loss = KL + BCE (as the original). `bce`: generator loss = BCE only (the standard non-saturating conditional-GAN
loss); everything else, including the seed-matched data order, is identical. The KL term is thus the only difference.

## Extra experiments (not part of the original model)

* `orig_nz`: original losses and optimiser, noise path repaired (padding 0). Selected-checkpoint noise diversity (mean per-pixel
  std over 8 noise draws, 0-255 scale): 0.0 for `orig`/`bce`, 0.8 for `orig_nz` (seed 0/1), i.e. the repaired model also learns to ignore
  the noise (`docs/diversity.json`, `scripts/make_figures.py`).
* `std`: BCE-only, Adam(2e-4, betas 0.5/0.999) for both nets, generator in `train()` mode in the discriminator step, repaired noise path.
  Unstable with this discriminator: in at least one seed the discriminator saturated after a few epochs (BCE loss of thousands in
  `history.json`); numbers are reported as they are. Not tuned (one configuration, three seeds).
* An `orig`-loss + `bce_nz` run was planned and cancelled to save GPU time; no results exist for it.

## Compute and reproducibility notes

Each run: one RTX 2080 Ti, about 1 to 2 h for 100 epochs (two jobs shared a node), torch 2.5.1 + cu121, cuDNN benchmark mode on
(non-deterministic kernels: reruns with the same seed reproduce the numbers only approximately). Training data order, noise and
initialisation are seeded; the evaluation noise seed is fixed (1234). Checkpoint selection used 5,000 fixed validation captions.
The reported checkpoints were produced by `scripts/job_seed.sh` (the same code as `t2i/`).

## Known limitations

* 20 test classes / 1,155 test images: FID has high variance and bias at this n; differences of a few FID points are not meaningful
  (compare against the seed std and the real-vs-real floor).
* No human evaluation. CLIP at 64x64 is a weak judge of fine flower attributes.
* Validation FID uses 5,000 captions of 20 val classes (also a small reference set) to choose the epoch.
* One noise draw per caption; diversity (multiple samples per caption) is not measured, and in the original configuration it is zero by construction.
