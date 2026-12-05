#!/usr/bin/env bash
# Functional test of the Qwen4-35B-A3B NVFP4 (ModelOpt) checkpoint on the vLLM PR #71659 build.
# usage: vllm_test.sh MODEL_DIR TAG [extra vllm serve args...]
# Holds the card lock for the whole run and tears the server's process group down on every exit path.
set -uo pipefail
MODEL=$1; TAG=$2; shift 2
OUT=/workspace/qwen4/eval/vllm-$TAG; mkdir -p "$OUT"
source /workspace/qwen4/tools/cardlock.sh
card_acquire "qwen4-vllm-$TAG" 40 || exit 3
SPID=""
cleanup() {
  if [ -n "$SPID" ]; then
    kill -TERM -- "-$SPID" 2>/dev/null; for _ in $(seq 1 30); do kill -0 -- "-$SPID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SPID" 2>/dev/null
  fi
  for _ in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${used:-99999}" -lt 2048 ] && break; sleep 2
  done
  card_release
}
trap cleanup EXIT INT TERM HUP
cd /tmp/qwen4-vllm/vllm-pr71659 && source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH HF_HOME=$HOME/.cache/huggingface
setsid vllm serve "$MODEL" --served-model-name qwen4 --host 127.0.0.1 --port 8011 \
  --tensor-parallel-size 1 --language-model-only --trust-remote-code \
  --max-model-len 32768 --gpu-memory-utilization 0.90 "$@" > "$OUT/server.log" 2>&1 &
SPID=$!
for i in $(seq 1 180); do
  curl -sf -m 2 http://127.0.0.1:8011/v1/models > /dev/null && break
  kill -0 "$SPID" 2>/dev/null || { echo "server died" >> "$OUT/result.txt"; exit 1; }
  sleep 10
done
curl -sf -m 2 http://127.0.0.1:8011/v1/models > /dev/null || { echo "server not ready" >> "$OUT/result.txt"; exit 1; }
HF_HOME=$HOME/.cache/huggingface /tmp/qwen4-quant/.venv/bin/python ${CLIENT:-/workspace/qwen4/eval/vllm_client_eval.py} --port 8011 --out "$OUT" ${CLIENT_ARGS:-} >> "$OUT/result.txt" 2>&1
grep -a -E "SpecDecoding metrics|Mean acceptance length|Avg Draft acceptance" "$OUT/server.log" | tail -3 >> "$OUT/result.txt"
echo "done" >> "$OUT/result.txt"
