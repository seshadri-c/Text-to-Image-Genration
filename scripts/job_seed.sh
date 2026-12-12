#!/usr/bin/env bash
# One SLURM job = one seed: trains the original loss and the BCE-only ablation sequentially on one GPU, evaluates both
# with the best-val-FID checkpoint. Cluster-specific staging (node-local scratch) is controlled by env vars:
#   STAGE_HOST (rsync source holding $W, empty = run in place), W (work dir, identical path on source and node).
# Usage: sbatch -t 10:00:00 --gres=gpu:1 scripts/job_seed.sh SEED [EPOCHS]
set -uo pipefail
SEED="${1:?seed}"; EPOCHS="${2:-100}"; VARIANTS="${3:-orig bce}"  # orig, bce, orig_nz, bce_nz (_nz = noise path fixed)
W="${W:?work dir}"; STAGE_HOST="${STAGE_HOST:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$W/torch_home" HF_HOME="$W/hf_home"
mkdir -p "$W"
if [ -n "$STAGE_HOST" ]; then
  for x in venv code cache.pt torch_home hf_home; do rsync -a "$STAGE_HOST:$W/$x" "$W/" < /dev/null || exit 3; done
fi
cd "$W/code"; PY="$W/venv/bin/python"
nvidia-smi --query-gpu=index,name --format=csv,noheader
"$PY" -c "import torch; torch.zeros(1).cuda(); print('cuda ok', torch.cuda.get_device_name(0))" || { echo "NO CUDA"; exit 4; }
if [ "$SEED" = 0 ] && [ -z "${SKIP_REF:-}" ]; then
  "$PY" -m t2i.reference --cache "$W/cache.pt" --out "$W/results_runs/reference_real.json" > "$W/reference.log" 2>&1
fi
for V in $VARIANTS; do
  LOSS="${V%%_*}"; FLAGS=""; [ "$V" != "$LOSS" ] && FLAGS="--noise_fix"
  [ "$V" = std ] && { LOSS=bce; FLAGS="--recipe std"; }
  T="${V}_s${SEED}"
  mkdir -p "$W/results_runs" "$W/runs"
  "$PY" -m t2i.train --loss "$LOSS" $FLAGS --seed "$SEED" --epochs "$EPOCHS" --cache "$W/cache.pt" --out "$W/runs/$T" --resume > "$W/runs_$T.log" 2>&1
  "$PY" -m t2i.evaluate --ckpt "$W/runs/$T/best.pt" --cache "$W/cache.pt" --tag "$T" --out "$W/results_runs" >> "$W/runs_$T.log" 2>&1
  if [ -n "$STAGE_HOST" ]; then
    ssh -n "$STAGE_HOST" "mkdir -p $W/runs $W/results_runs"
    rsync -a "$W/runs/$T" "$STAGE_HOST:$W/runs/" < /dev/null; rsync -a "$W/results_runs/" "$STAGE_HOST:$W/results_runs/" < /dev/null
    rsync -a "$W/runs_$T.log" "$STAGE_HOST:$W/logs/" < /dev/null
    [ -f "$W/reference.log" ] && rsync -a "$W/reference.log" "$STAGE_HOST:$W/logs/" < /dev/null
  fi
done
echo JOB_DONE
