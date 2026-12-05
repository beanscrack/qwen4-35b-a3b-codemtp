#!/usr/bin/env bash
# CuTe skinny-GEMM sweep (vLLM's own kernel vs cuBLAS) for the Qwen4-35B BF16 shapes on SM120. Card lock held.
cd /workspace/qwen4/skinny
source /workspace/qwen4/tools/cardlock.sh
card_acquire q4-skinny-bench 40 || exit 3
trap card_release EXIT INT TERM HUP
export TRITON_CACHE_DIR=/tmp/triton_$USER CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
/tmp/qwen4-vllm/vllm-pr71659/.venv/bin/python bench_skinny_q4.py --impls torch,cute --ms 1,2,3,4,8,12,16 \
  --budget std --json bench_std.json --plan-json plan_std.json > bench_std.log 2>&1
echo "bench rc=$? $(date -u +%FT%TZ)" >> run.status
