#!/usr/bin/env bash
# Downloads Oxford 102 Flowers (images, labels) and the Reed et al. caption set into DATA_DIR. Data are NOT redistributed
# by this repo; see docs/DATA_LICENCES.md. Usage: bash scripts/download_data.sh DATA_DIR
set -euo pipefail
D="${1:?data dir}"; mkdir -p "$D/reed"; cd "$D"
BASE=https://thor.robots.ox.ac.uk/flowers/102   # (www.robots.ox.ac.uk/~vgg/data/flowers/102 redirects here)
for f in imagelabels.mat setid.mat; do [ -f $f ] || curl -fsSL -O "$BASE/$f"; done
# the image archive is ~330 MB and the server can be slow; -C - resumes an interrupted download
[ -f 102flowers.tgz ] || curl -fL -C - --retry 20 --retry-delay 5 -O "$BASE/102flowers.tgz"
[ -d jpg ] || tar xzf 102flowers.tgz
# Reed et al. caption data (Google Drive id of cvpr2016_flowers.tar.gz, ~590 MB; only the text/class lists are used)
ID=0B0ywwgffWnLLcms2WWJQRFNSWXM
if [ ! -f reed/cvpr2016_flowers.tar.gz ]; then
  curl -sL -c reed/cj.txt -o reed/first.html "https://drive.google.com/uc?export=download&id=$ID"
  curl -fL -b reed/cj.txt -o reed/cvpr2016_flowers.tar.gz "https://drive.usercontent.google.com/download?id=$ID&export=download&confirm=t"
fi
if [ ! -d reed/ex ]; then
  mkdir -p reed/ex
  tar xzf reed/cvpr2016_flowers.tar.gz -C reed/ex --wildcards "text_c10/class_*/*.txt" "*classes.txt" "*ids.txt" manifest.txt
fi
echo "jpg: $(ls jpg | wc -l) images; caption files: $(find reed/ex/text_c10 -name '*.txt' | wc -l)"
