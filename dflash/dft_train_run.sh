#!/usr/bin/env bash
# DFlash2 code fine-tune: full held-out baseline eval of the RadixArk weights, then training.
set -uo pipefail
H=/workspace/qwen4/dfft; R=/tmp/q4-dfft
export CARDLOCK=/tmp/gpu-card.lock
source /workspace/qwen4/tools/cardlock.sh
card_acquire q4-dfl-train 40 || exit 3
trap card_release EXIT INT TERM HUP
# the card is shared with other users who do not use the lock: wait until it is actually free (up to 24h)
for i in $(seq 1 2880); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "${u:-99999}" -lt 4096 ] && break; sleep 30
done
[ "${u:-99999}" -lt 4096 ] || { echo "card never freed"; exit 4; }
echo "card free at $(date -u +%FT%TZ)"
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH HF_HOME=$HOME/.cache/huggingface OMP_NUM_THREADS=8
cd $R
sfvenv/bin/python -c "import accelerate" 2>/dev/null || sfvenv/bin/python -m pip install -q --no-deps accelerate
sfvenv/bin/specforge train -c $H/train_q4_dflash2.yaml training.max_steps=1 training.eval_interval=1 \
  training.save_interval=100000 training.learning_rate=1e-12 output_dir=$R/runs/baseline run_id=baseline > $R/baseline.log 2>&1
echo "baseline rc=$? at $(date -u +%FT%TZ)"; grep -a "eval/" $R/baseline.log | tail -2
sfvenv/bin/specforge train -c $H/train_q4_dflash2.yaml > $R/train.log 2>&1
echo "train rc=$? at $(date -u +%FT%TZ)"; grep -a "eval/" $R/train.log | tail -8
