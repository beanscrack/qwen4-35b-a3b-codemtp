#!/usr/bin/env bash
# Target (Qwen4 NVFP4) greedy answers to the general prompt pool (dfft/gen2/pool.jsonl) -> dfft/gen2/gen.jsonl.
# Same client as mtp/p2 (gen.py, port 8014). Holds the GPU card lock; tears the server down on every exit path.
set -uo pipefail
D=/workspace/qwen4/dfft/gen2
MODEL=/workspace/qwen4/nvfp4-vllm
export CARDLOCK=/tmp/gpu-card.lock FLASHINFER_WORKSPACE_BASE=/tmp/fi-ws
source /workspace/qwen4/tools/cardlock.sh
card_acquire q4-gen2 40 || exit 3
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
export OMP_NUM_THREADS=8 MAX_JOBS=4
[ -s "$D/pool.jsonl" ] || python "$D/build_pool.py" "$D/pool.jsonl" > "$D/pool.log" 2>&1 || { echo "pool failed" >> "$D/run.status"; exit 1; }
setsid vllm serve "$MODEL" --served-model-name qwen4 --host 127.0.0.1 --port 8014 \
  --tensor-parallel-size 1 --language-model-only --trust-remote-code \
  --max-model-len 4096 --max-num-seqs 48 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 --generation-config vllm --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,144]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' > "$D/server.log" 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  curl -sf -m 2 http://127.0.0.1:8014/v1/models > /dev/null && break
  kill -0 "$SPID" 2>/dev/null || { echo "server died" >> "$D/run.status"; exit 1; }
  sleep 10
done
python3 -I /workspace/qwen4/mtp/p2/gen.py --pool "$D/pool.jsonl" --out "$D/gen.jsonl" --drops "$D/drops.jsonl" \
  --errors "$D/errors.jsonl" --progress "$D/progress.jsonl" --deadline-s 5400 --concurrency 48 > "$D/gen.log" 2>&1
echo "gen rc=$? at $(date -u +%FT%TZ)" >> "$D/run.status"
