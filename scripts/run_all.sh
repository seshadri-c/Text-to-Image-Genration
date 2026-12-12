#!/usr/bin/env bash
# Reproduce everything on a single machine with one GPU:  bash scripts/run_all.sh DATA_DIR WORK_DIR
set -euo pipefail
DATA="${1:?data dir}"; WORK="${2:?work dir}"; EPOCHS="${EPOCHS:-100}"; mkdir -p "$WORK"
export PYTHONPATH="$(pwd)"
bash scripts/download_data.sh "$DATA"
python scripts/prepare_data.py --data "$DATA" --out "$WORK/cache.pt" --splits_dir splits
python -m t2i.reference --cache "$WORK/cache.pt" --out results/runs/reference_real.json
for SEED in 0 1 2; do for LOSS in orig bce; do
  python -m t2i.train --loss $LOSS --seed $SEED --epochs "$EPOCHS" --cache "$WORK/cache.pt" --out "$WORK/runs/${LOSS}_s$SEED" --resume
  python -m t2i.evaluate --ckpt "$WORK/runs/${LOSS}_s$SEED/best.pt" --cache "$WORK/cache.pt" --tag ${LOSS}_s$SEED --out results/runs
done; done
python scripts/aggregate.py
