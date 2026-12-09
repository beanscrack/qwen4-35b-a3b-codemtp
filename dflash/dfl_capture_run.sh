#!/usr/bin/env bash
# Capture DFlash2 tap features (layers 20,24,28,32,36 block_input) for p2/gen.jsonl sequences.
# usage: dfl_capture_run.sh [client args...]   e.g. --limit 3
set -uo pipefail
H=/workspace/qwen4/dfft
OUT=${OUT:-/tmp/q4-dfft/feat}; CAP=/tmp/q4-dfft/cap
MODEL=/workspace/qwen4/nvfp4-vllm
export CARDLOCK=/tmp/gpu-card.lock FLASHINFER_WORKSPACE_BASE=/tmp/fi-ws
source /workspace/qwen4/tools/cardlock.sh
card_acquire q4-dfl-capture 40 || exit 3
SPID=""
cleanup() {
  if [ -n "$SPID" ]; then
    kill -TERM -- "-$SPID" 2>/dev/null; for _ in $(seq 1 30); do kill -0 -- "-$SPID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SPID" 2>/dev/null
  fi
  for _ in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${u:-99999}" -lt 2048 ] && break; sleep 2; done
  card_release
}
trap cleanup EXIT INT TERM HUP
mkdir -p /tmp/q4-dfft/hook $OUT $CAP; cp $H/dflash_aux_capture.py $H/sitecustomize.py /tmp/q4-dfft/hook/
rm -f $CAP/ARM $CAP/ARM.done
cd /tmp/qwen4-vllm/vllm-pr71659 && source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH HF_HOME=$HOME/.cache/huggingface OMP_NUM_THREADS=8
PYTHONPATH=/tmp/q4-dfft/hook:/tmp/q4-dflash/vllm DFLASH_CAPTURE_DIR=$CAP setsid vllm serve "$MODEL" --served-model-name qwen4 \
  --host 127.0.0.1 --port 8016 --tensor-parallel-size 1 --language-model-only --trust-remote-code \
  --max-model-len 4096 --max-num-seqs 1 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 --generation-config vllm --no-enable-prefix-caching --enforce-eager \
  > $OUT/server.log 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  curl -sf -m 2 http://127.0.0.1:8016/v1/models > /dev/null && break
  kill -0 "$SPID" 2>/dev/null || { echo "server died"; exit 1; }
  sleep 10
done
grep -a "dflash-aux-capture" $OUT/server.log | head -4
DFLASH_CAPTURE_DIR=$CAP python $H/dfl_capture_client.py $OUT --port 8016 "$@"
echo "capture rc=$? at $(date -u +%FT%TZ)"
