# Deep Conditional Text-to-Image Generation

A text-conditioned DC-GAN that generates 64x64 flower images from single-sentence descriptions. Each sentence is encoded into a 384-dimensional embedding, concatenated with noise and fed to a transposed-convolution generator; a discriminator that also sees the sentence embedding judges whether an image is real and matches the text. This was a course project for Computer Vision (CS7.505) at IIIT Hyderabad, following the setup of Reed et al., *Generative Adversarial Text to Image Synthesis* (ICML 2016).

![Predicted vs target images after epoch 380](docs/epoch380_samples.png)

*Predicted (left of each pair) vs. target (right) images saved at epoch 380. Samples are blurry; the model captures coarse colour and blob layout of the flower rather than fine detail.*

## Problem statement

Given a single human-written sentence describing a flower, learn a text feature representation that captures the visual attributes in the sentence and use it to synthesise a plausible image.

## Method

- **Text encoding:** each description is turned into a 384-dimensional sentence embedding with a BERT-style encoder (as stated in the report) and saved to disk beforehand.
- **Generator:** the embedding plus noise passes through dense layers and a stack of `ConvTranspose2d` blocks (BatchNorm + ReLU, 768 -> 512 -> 256 -> 128 -> 64 -> 32 -> 16 channels) to a 64x64x3 image with a Tanh output (`generator.py`).
- **Discriminator:** convolutional image encoder; the sentence embedding is concatenated in the last layers so the real/fake decision is conditioned on the text (`discriminator.py`).
- **Losses (as in `train.py`):** generator = KL divergence between the log-softmaxed generated and target image + adversarial binary cross-entropy from the discriminator; discriminator = BCE on real (label 1) and generated (label 0) images. Adam optimisers (generator lr 1e-4, discriminator lr 1e-5), batch size 512. The report additionally lists LPIPS as a perceptual loss option.

## Dataset

[Oxford 102 Category Flower dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/): 40 to 258 images per category, 10 text descriptions per image. Images are resized to 64x64. The train / validation / test file lists are in `splits/` (61,490 / 10,200 / 10,200 image-caption pairs). The images and sentence embeddings themselves are not stored in this repo.

## Results

The report evaluates the model qualitatively only; no quantitative metric is reported. Predicted images roughly match the colour scheme named in the sentence (for example orange/white or purple/blue petals) but lack sharp petal structure. See the "Qualitative Evaluation" slides in the report for sentence / prediction / target triples.

## Repository structure

```
train.py               GAN training loop (generator + discriminator, checkpointing, sample dumps)
generator.py           text-conditioned generator
discriminator.py       text-conditioned discriminator
dataloader.py          dataset + collate function (images and pre-computed sentence embeddings)
inference.py           sampling/visualisation helper (largely commented out)
Image_GAN_train.sh     job script used to launch train.py (add your own scheduler directives / environment)
splits/                train / valid / test file lists (tab-separated: image path, sentence-embedding .pt path)
Epoch_380/             100 saved predicted-vs-target sample figures
generator.png/.pdf     architecture graph of the generator
discriminator.png/.pdf architecture graph of the discriminator
Deep Conditional Text to Image Generation.pdf / .pptx   project report slides
docs/                  figures used in this README
```

## How to run

Commands below are inferred from the scripts; the repo has no requirements file.

```bash
pip install torch torchvision torchsummary numpy matplotlib tqdm
# 1. download the 102 Flowers images and captions, place images under data/102flowers/images
# 2. pre-compute 384-d sentence embeddings (.pt files) into data/sentence_embeddings/{train,val,test}/00000001.pt, ...
#    (these are the paths the second column of splits/*.txt expects, relative to the repo root)
python train.py        # checkpoints go to ./checkpoints and ./checkpoints_backup, samples to ./outputs
```

`train.py` resumes from checkpoints if present and writes predicted/target sample figures each epoch. All paths are relative to the repo root (run from there); change the directory variables in `train.py` if you want them elsewhere.

## Report and slides

- [Report (PDF)](https://github.com/seshadri-c/Text-to-Image-Genration/blob/main/Deep%20Conditional%20Text%20to%20Image%20Generation.pdf)
- [Slides (PPTX)](https://github.com/seshadri-c/Text-to-Image-Genration/blob/main/Deep%20Conditional%20Text%20to%20Image%20Generation.pptx)

## Authors

Seshadri Mazumder, IIIT Hyderabad, with Zeeshan Khan and K. N. Amruth Sagar (course project team, instructor Prof. Anoop Namboodiri).

More work: [seshadri-c.github.io](https://seshadri-c.github.io)
