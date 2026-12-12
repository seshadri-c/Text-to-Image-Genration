#!/usr/bin/env bash
# Collect the selected (best-val-FID) generator of every run into checkpoints/ with SHA256SUMS.
# Usage: bash scripts/stage_checkpoints.sh RUNS_DIR OUT_DIR
set -euo pipefail
R="${1:?runs dir}"; O="${2:?out dir}"; mkdir -p "$O"
for d in "$R"/*_s[0-9]; do
  t=$(basename "$d"); [ -f "$d/best.pt" ] && cp "$d/best.pt" "$O/${t}_best.pt"
done
( cd "$O" && sha256sum *_best.pt > SHA256SUMS && ls -l *_best.pt | awk '{print $5, $9}' )
