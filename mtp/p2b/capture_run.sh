#!/usr/bin/env bash
# P2b for Qwen4: capture the NVFP4 target's MTP-input hidden state ([T, 8192]) and its argmax labels for
# every sequence in p2/gen.jsonl. One request at a time, prefix caching off, eager (so the hook sees every
# prefill forward), MTP on (so the model allocates _mtp_hidden_buffer). Card lock held for the whole run.
# usage: capture_run.sh [main args...]   e.g. capture_run.sh --limit 5
set -uo pipefail
D=/workspace/qwen4/mtp/p2b
HID=/workspace/qwen4/mtp/hidden
MODEL=/workspace/qwen4/nvfp4-vllm
source /workspace/qwen4/tools/cardlock.sh
card_acquire q4-p2b-capture 40 || exit 3
SPID=""
cleanup() {
  if [ -n "$SPID" ]; then
    kill -TERM -- "-$SPID" 2>/dev/null; for _ in $(seq 1 30); do kill -0 -- "-$SPID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SPID" 2>/dev/null
  fi
  pkill -KILL -f "Q4ARM=p2bcap" 2>/dev/null
  for _ in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${used:-99999}" -lt 2048 ] && break; sleep 2
  done
  card_release
}
trap cleanup EXIT INT TERM HUP
mkdir -p "$HID"; rm -f "$HID/ARM" "$HID/ARM.done"
cd /tmp/qwen4-vllm/vllm-pr71659 && source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH HF_HOME=$HOME/.cache/huggingface
export OMP_NUM_THREADS=8 MAX_JOBS=4
Q4ARM=p2bcap PYTHONPATH=$D SWIFT_HIDDEN_CAPTURE_DIR=$HID setsid vllm serve "$MODEL" --served-model-name qwen4 \
  --host 127.0.0.1 --port 8015 --tensor-parallel-size 1 --language-model-only --trust-remote-code \
  --max-model-len 4096 --max-num-seqs 1 --max-num-batched-tokens 4096 --max-logprobs 1 \
  --gpu-memory-utilization 0.90 --generation-config vllm --no-enable-prefix-caching --enforce-eager \
  --compilation-config '{"mode":0}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' > "$D/server.log" 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  curl -sf -m 2 http://127.0.0.1:8015/v1/models > /dev/null && break
  kill -0 "$SPID" 2>/dev/null || { echo "server died" >> "$D/run.status"; exit 1; }
  sleep 10
done
grep -a "swift-hidden-capture" "$D/server.log" | head -3
/tmp/qwen4-vllm/vllm-pr71659/.venv/bin/python "$D/capture_client.py" main "$@" >> "$D/main.log" 2>&1
echo "capture rc=$? at $(date -u +%FT%TZ)" >> "$D/run.status"
