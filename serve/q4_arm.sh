#!/usr/bin/env bash
# One benchmark arm for the Qwen4-35B-A3B NVFP4 serving study (vLLM main build of PR #71659).
# usage: q4_arm.sh LABEL [extra vllm serve args...]
#   env: CONCS="1 4" (bench concurrencies), REPS=2, NSPEC=3 (set NSPEC=0 for no MTP),
#        MAXSEQS=4, CAPTURE (json list, default derived from CONCS x (1+NSPEC)), ARM_ENV="K=V K2=V2"
# Results: /workspace/qwen4/serve/runs/LABEL/{server.log,bench-c*-r*.txt,summary.txt}
set -uo pipefail
LABEL=$1; shift
R=/workspace/qwen4/serve; OUT=$R/runs/$LABEL; mkdir -p "$OUT"
MODEL=${MODEL:-/workspace/qwen4/nvfp4-vllm}
CONCS=${CONCS:-"1 4"}; REPS=${REPS:-2}; NSPEC=${NSPEC:-3}; MAXSEQS=${MAXSEQS:-4}
if [ -z "${CAPTURE:-}" ]; then
  CAPTURE=$(python3 -c "
k=$NSPEC+1; cs=sorted({c*k for c in range(1,$MAXSEQS+1)}|{1,2,4,8})
print('['+','.join(map(str,cs))+']')")
fi
source /workspace/qwen4/tools/cardlock.sh
card_acquire "q4-$LABEL" 40 || exit 3
SPID=""
cleanup() {
  if [ -n "$SPID" ]; then
    kill -TERM -- "-$SPID" 2>/dev/null; for _ in $(seq 1 30); do kill -0 -- "-$SPID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SPID" 2>/dev/null
  fi
  pkill -KILL -f "Q4ARM=$LABEL" 2>/dev/null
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
for kv in ${ARM_ENV:-}; do export "$kv"; done
SPEC=()
[ "$NSPEC" -gt 0 ] && SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$NSPEC${SPEC_EXTRA:-}}")
CMD=(vllm serve "$MODEL" --served-model-name qwen4 --host 127.0.0.1 --port 8013
  --tensor-parallel-size 1 --language-model-only --trust-remote-code
  --max-model-len 32768 --max-num-seqs "$MAXSEQS" --max-num-batched-tokens 2048
  --gpu-memory-utilization 0.90 --generation-config vllm
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":$CAPTURE}"
  "${SPEC[@]}" "$@")
printf '%q ' "${CMD[@]}" > "$OUT/cmd.txt"; echo >> "$OUT/cmd.txt"; env | grep -E "^(SWIFT|Q4|VLLM)_" >> "$OUT/cmd.txt"
Q4ARM=$LABEL setsid "${CMD[@]}" > "$OUT/server.log" 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  curl -sf -m 2 http://127.0.0.1:8013/v1/models > /dev/null && break
  kill -0 "$SPID" 2>/dev/null || { echo "ARM_FAILED server died" > "$OUT/summary.txt"; exit 1; }
  sleep 10
done
curl -sf -m 2 http://127.0.0.1:8013/v1/models > /dev/null || { echo "ARM_FAILED not ready" > "$OUT/summary.txt"; exit 1; }
# warm-up (not recorded)
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8013 \
  --model qwen4 --tokenizer "$MODEL" --trust-remote-code --dataset-name custom --dataset-path $R/code12.jsonl \
  --custom-output-len 128 --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' --num-prompts 4 \
  --max-concurrency 4 --ignore-eos --temperature 0 > "$OUT/warmup.txt" 2>&1
for r in $(seq 1 "$REPS"); do
  for c in $CONCS; do
    n=$(( c == 1 ? 12 : 4 * c ))
    vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8013 \
      --model qwen4 --tokenizer "$MODEL" --trust-remote-code --dataset-name custom --dataset-path $R/code12.jsonl \
      --custom-output-len 512 --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' --num-prompts $n \
      --max-concurrency $c --ignore-eos --temperature 0 > "$OUT/bench-c$c-r$r.txt" 2>&1
  done
done
{
  echo "LABEL $LABEL  NSPEC=$NSPEC CAPTURE=$CAPTURE  args: $*  env: ${ARM_ENV:-}"
  for f in "$OUT"/bench-c*-r*.txt; do
    b=$(basename "$f" .txt)
    awk -v b="$b" '/Output token throughput/{t=$NF} /Median ITL/{i=$NF} /Median TPOT/{p=$NF} /Acceptance length/{a=$NF} /Failed requests/{fl=$NF}
      END{printf "%s tok/s=%s medITL=%s medTPOT=%s acc_len=%s failed=%s\n", b,t,i,p,a,fl}' "$f"
  done
  grep -a -c -E "Traceback|ERROR" "$OUT/server.log" | sed 's/^/server_errors=/'
  echo ARM_DONE
} > "$OUT/summary.txt"
