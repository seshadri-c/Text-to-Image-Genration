# Data sources, licences and terms

This repository contains **no images and no captions**. `scripts/download_data.sh` fetches them from the original hosts.
Two small derived text files are committed: `splits/{train,val,test}_images.txt` (image id + class id, no pixel data),
and the class-split lists were taken from the Reed et al. archive (the lists themselves are just class numbers).

| Data | Source | Terms (as checked 11 Dec 2026) |
|---|---|---|
| Oxford 102 Category Flower images, `imagelabels.mat`, `setid.mat` | Nilsback & Zisserman, ICVGIP 2008. https://www.robots.ox.ac.uk/~vgg/data/flowers/102/ | The dataset page states **no explicit licence**; it asks users to cite the paper. Treated as research-use only; do not redistribute the images. |
| Flower captions (10 per image, `text_c10`) and the class split lists | Reed, Akata, Lee, Schiele, CVPR 2016 (`cvpr2016_flowers.tar.gz`, linked from https://github.com/reedscot/cvpr2016). Captions were collected on Amazon Mechanical Turk. | The code repository is MIT-licensed; the **data archive carries no separate licence text**. Treated as research-use only; do not redistribute. |
| Sentence encoder `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face | Apache-2.0 |
| CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) used only for evaluation | OpenAI / Hugging Face | MIT |
| Inception weights used for FID/IS | torch-fidelity release of the TF-Inception-2015-12-05 FID weights | Apache-2.0 (torch-fidelity) |

Please cite: Nilsback & Zisserman (2008); Reed et al., *Generative Adversarial Text to Image Synthesis* (ICML 2016) and
*Learning Deep Representations of Fine-Grained Visual Descriptions* (CVPR 2016).

Trained checkpoints are derived from these data; the checkpoint model card states research use only.
