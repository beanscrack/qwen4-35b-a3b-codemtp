#!/usr/bin/env bash
# End-to-end: vLLM capture server -> prepare_hidden_states.py --capture-backend vllm -> specforge train (Qwen3-4B DFlash).
set -uo pipefail
M=/tmp/sfv/qwen3-4b
S=/tmp/sfv/SpecForge; W=/tmp/sfv/e2e
rm -rf $W /dev/shm/sfv-hs; mkdir -p $W /dev/shm/sfv-hs
curl -sf -m 2 http://127.0.0.1:8031/v1/models >/dev/null && { echo "port 8031 busy"; exit 1; }
cd /tmp/qwen4-vllm/vllm-pr71659 && source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH OMP_NUM_THREADS=8
HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 python - <<PY
import json
from datasets import load_dataset
d = load_dataset("openai/gsm8k", "main", split="train").select(range(64))
with open("$W/data.jsonl", "w") as f:
    for r in d:
        f.write(json.dumps({"conversations": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}]}) + "\n")
PY
sed -e "s#target_model_path: Qwen/Qwen3-8B#target_model_path: $M#" -e "s#qwen3-8b-dflash.yaml#qwen3-4b-dflash.yaml#" \
    -e "s#hidden_states_path: .*#hidden_states_path: $W/feat#" -e "s#cache_dir: ./cache#cache_dir: $W/cache#" \
    -e "s#max_length: 3072#max_length: 1024#" -e "s#max_steps: 10000#max_steps: 20#" -e "s#batch_size: 4#batch_size: 2#" \
    -e "s#log_interval: 50#log_interval: 5#" -e "s#save_interval: 1000#save_interval: 20#" -e "s#output_dir: .*#output_dir: $W/out#" \
    $S/examples/configs/offline/colocated/qwen3-8b-dflash.yaml > $W/train.yaml
FLAGS=$(cd $S && python -c "import shlex,sys; sys.path.insert(0,'.'); from specforge.offline_capture.vllm_client import vllm_server_args as a; print(' '.join(shlex.quote(x) for x in a([1,9,17,25,33],'/dev/shm/sfv-hs')))")
eval "setsid vllm serve $M --served-model-name $M --port 8031 --max-model-len 4096 --gpu-memory-utilization 0.5 $FLAGS" > $W/server.log 2>&1 &
SPID=$!
trap 'pkill -TERM -f "vllm serve /tmp/sfv/[q]wen3-4b"; sleep 8' EXIT
for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8031/v1/models >/dev/null && break; kill -0 $SPID 2>/dev/null || { echo died; tail -30 $W/server.log; exit 1; }; sleep 5; done
cd $S
PYTHONPATH=$S /tmp/q4-dfft/sfvenv/bin/python scripts/prepare_hidden_states.py -c $W/train.yaml --capture-backend vllm \
  --server-urls http://127.0.0.1:8031 --data-path $W/data.jsonl --output-path $W/feat --chat-template qwen \
  --max-length 1024 --batch-size 16 --num-workers 0 --cache-dir $W/cache > $W/prepare.log 2>&1
echo "prepare rc=$?"; grep -a -E "vLLM capture servers need|Resolved|Capturing|Error" $W/prepare.log | cut -c1-400 | tail -6
echo "files: $(find $W/feat -name 'data_*' | wc -l), shm left: $(ls /dev/shm/sfv-hs | wc -l)"
pkill -TERM -f "vllm serve /tmp/sfv/[q]wen3-4b"; sleep 15
PYTHONPATH=$S /tmp/q4-dfft/sfvenv/bin/python - <<PY
import torch, glob
f = sorted(glob.glob("$W/feat/**/data_*.ckpt", recursive=True))[0]
r = torch.load(f, weights_only=True); print(f, {k: (tuple(v.shape), str(v.dtype)) for k, v in r.items()})
PY
PYTHONPATH=$S /tmp/q4-dfft/sfvenv/bin/specforge train -c $W/train.yaml > $W/train.log 2>&1
echo "train rc=$?"; grep -a -E "^step" $W/train.log | sed -E "s/('dflash[^,]*, )+//g" | cut -c1-200 | tail -6
