#!/usr/bin/env bash
# DFlash2 code fine-tune, round 2: settings sweep on all 4.6M code tokens, a forgetting check on general-domain
# target generations, replay mixing, WiSE-FT interpolation, then live vLLM benchmarks (code12 / ml12 / gsm12, k3 + k7).
# Resumable: each finished step leaves a marker in $S. Results: $S/queue.log, $S/evals.txt, serve/runs/sw-*/summary.txt.
set -uo pipefail
H=/workspace/qwen4/dfft; S=$H/sweep; R=/tmp/q4-dfft; SHM=/dev/shm/q4-dfft
MODEL=/workspace/qwen4/nvfp4-vllm; CFG=$H/train_q4_dflash2.yaml; RADIX=/tmp/q4-dflash2
export CARDLOCK=/tmp/gpu-card.lock FLASHINFER_WORKSPACE_BASE=/tmp/fi-ws
source /workspace/qwen4/tools/cardlock.sh
trap card_release EXIT
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH HF_HOME=$HOME/.cache/huggingface OMP_NUM_THREADS=8
log() { echo "$(date -u +%FT%TZ) $*" >> $S/queue.log; }
wait_free() { local u; for _ in $(seq 1 2880); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${u:-99999}" -lt 4096 ] && return 0; sleep 30; done; return 1; }
score() { python3 -c "import json;print(round(json.load(open('$R/runs/$1/$1.best_meta.json'))['score'],4))" 2>/dev/null || echo 0; }
cd $R
log "queue start on $(hostname); /tmp $(df -h /tmp | awk 'NR==2{print $4}') free, shm $(df -h /dev/shm | awk 'NR==2{print $4}') free"

# ---- 0. space: the 1e-12 baseline-eval run and the optimizer states of the old run are not needed
rm -rf $R/runs/baseline
for s in 500 750 1020; do rm -f $R/runs/q4-dflash2-code-ft/q4-dflash2-code-ft-step$s/training_state_rank0.pt; done

# ---- 1. data: general-domain target generations, the remaining 2.0M code tokens, the general features
if ! grep -q "gen rc=0" $H/gen2/run.status 2>/dev/null; then bash $H/gen2/gen2_run.sh; log "gen2 $(tail -1 $H/gen2/run.status) $(wc -l < $H/gen2/gen.jsonl) seqs"; fi
grep -q "gen rc=0" $H/gen2/run.status || { log "gen2 failed"; exit 1; }
mkdir -p $SHM/code2/train $SHM/code2/heldout $SHM/gen/train $SHM/gen/heldout
[ -f $SHM/code2/status.jsonl ] || cp $R/feat/status.jsonl $SHM/code2/status.jsonl
if [ ! -f $S/cap_code2.done ]; then
  OUT=$SHM/code2 bash $H/dfl_capture_run.sh --train-tokens 5000000 > $S/cap_code2.log 2>&1 && grep -q "capture rc=0" $S/cap_code2.log && touch $S/cap_code2.done
  log "capture code2: $(tail -1 $S/cap_code2.log) files=$(ls $SHM/code2/train | wc -l) bad=$(grep -c '"ok": false' $SHM/code2/status.jsonl)"
fi
if [ ! -f $S/cap_gen.done ]; then
  OUT=$SHM/gen bash $H/dfl_capture_run.sh --gen $H/gen2/gen.jsonl --train-tokens 5000000 > $S/cap_gen.log 2>&1 && grep -q "capture rc=0" $S/cap_gen.log && touch $S/cap_gen.done
  log "capture gen: $(tail -1 $S/cap_gen.log) train=$(ls $SHM/gen/train | wc -l) heldout=$(ls $SHM/gen/heldout | wc -l) bad=$(grep -c '"ok": false' $SHM/gen/status.jsonl)"
fi
[ -f $S/cap_code2.done ] && [ -f $S/cap_gen.done ] || { log "capture failed"; exit 1; }
rm -rf $R/feat/train_full $R/feat/train_mix; mkdir -p $R/feat/train_full $R/feat/train_mix
for d in $R/feat/train $SHM/code2/train; do for f in $d/*.ckpt; do ln -s $f $R/feat/train_full/; ln -s $f $R/feat/train_mix/; done; done
for f in $SHM/gen/train/*.ckpt; do ln -s $f $R/feat/train_mix/; done
log "train_full=$(ls $R/feat/train_full | wc -l) train_mix=$(ls $R/feat/train_mix | wc -l) shm $(du -sh $SHM | cut -f1)"

# ---- helpers
canon() { # exported SGLang dir -> canonical dir (for initialization.checkpoint)
  [ -f $R/canon/$1/config.json ] || sfvenv/bin/python $H/import_radix.py $H/qwen4-35b-a3b-dflash2.yaml $R/exp/$1/model.safetensors $MODEL $R/canon/$1 >> $S/canon.log 2>&1; }
evalon() { # NAME CANON_DIR EVAL_DIR TAG
  local key="$1.$4"; grep -q "^$key " $S/evals.txt 2>/dev/null && return 0
  card_acquire "q4-ev-$key" 40 || return 1; wait_free
  sfvenv/bin/specforge train -c $CFG initialization.checkpoint=$2 data.eval_hidden_states_path=$3 training.max_steps=1 \
    training.eval_interval=1 training.save_interval=100000 training.learning_rate=1e-12 output_dir=$R/runs/ev-$key run_id=ev-$key > $S/ev-$key.log 2>&1
  local rc=$?; card_release
  echo "$key rc=$rc $(grep -a -o "'eval/avg_acc': [0-9.]*\|'eval/simulated_acc_len': [0-9.]*" $S/ev-$key.log | tail -2 | tr '\n' ' ')" >> $S/evals.txt
  rm -rf $R/runs/ev-$key; }
export_best() { # RUN -> $R/exp/RUN (SGLang format) and keep only the best checkpoint's model weights
  local best; best=$(readlink -f $R/runs/$1/$1-best)
  [ -f $R/exp/$1/model.safetensors ] || sfvenv/bin/specforge export --converter sglang --checkpoint $best --target-model $MODEL --output-dir $R/exp/$1 >> $S/export.log 2>&1
  python3 - $R/exp/$1/config.json <<'PY'
import json,sys; p=sys.argv[1]; c=json.load(open(p))
if c.get("quantization_config", 0) is None: c.pop("quantization_config"); json.dump(c, open(p, "w"), indent=2)
PY
  for d in $R/runs/$1/$1-step*; do if [ "$(readlink -f $d)" = "$best" ]; then rm -f $d/training_state_rank0.pt; else rm -rf $d; fi; done; }
train() { # RUN overrides...
  local n=$1; shift; [ -f $S/$n.done ] && return 0
  card_acquire "q4-sw-$n" 40 || return 1; wait_free
  sfvenv/bin/specforge train -c $CFG run_id=$n output_dir=$R/runs/$n training.max_checkpoints=2 "$@" > $S/$n.log 2>&1
  local rc=$?; card_release
  log "train $n rc=$rc best=$(score $n) evals: $(grep -a -o "'eval/simulated_acc_len': [0-9.]*" $S/$n.log | awk '{printf "%.3f ", $2}')"
  [ $rc -eq 0 ] && export_best $n && touch $S/$n.done; }

# ---- 2. reference points on both held-out sets (186 code, general held-out)
G=$SHM/gen/heldout; C=$R/feat/heldout
mkdir -p $R/exp; [ -e $R/exp/ft1 ] || ln -s $R/exp/ft1-step1000 $R/exp/ft1
python3 - $R/exp/ft1/config.json <<'PY'
import json,sys; p=sys.argv[1]; c=json.load(open(p))
if c.get("quantization_config", 0) is None: c.pop("quantization_config"); json.dump(c, open(p, "w"), indent=2)
PY
evalon radix $R/radix-canonical $G gen
canon ft1; evalon ft1 $R/canon/ft1 $G gen

# ---- 3. sweep (code only, all 4.6M tokens), then replay (code + general target generations)
FULL=data.hidden_states_path=$R/feat/train_full; MIX=data.hidden_states_path=$R/feat/train_mix
train full-lr1e4-e2 $FULL
train full-lr3e4-e2 $FULL training.learning_rate=3e-4
train full-lr1e4-e4 $FULL training.num_epochs=4
train mix-lr1e4-e2 $MIX
train mix-lr3e4-e2 $MIX training.learning_rate=3e-4
for n in full-lr1e4-e2 full-lr3e4-e2 full-lr1e4-e4 mix-lr1e4-e2 mix-lr3e4-e2; do
  [ -f $S/$n.done ] || continue; canon $n; evalon $n $R/canon/$n $G gen; done

# ---- 4. WiSE-FT of the best code-only model (by code held-out)
CB=ft1; CBS=3.9191
for n in full-lr1e4-e2 full-lr3e4-e2 full-lr1e4-e4; do s=$(score $n); python3 -c "import sys;sys.exit(0 if $s>$CBS else 1)" && { CB=$n; CBS=$s; }; done
MB=""; MBS=0
for n in mix-lr1e4-e2 mix-lr3e4-e2; do s=$(score $n); python3 -c "import sys;sys.exit(0 if $s>$MBS else 1)" && { MB=$n; MBS=$s; }; done
log "code-best=$CB ($CBS) mix-best=$MB ($MBS)"
for a in 0.5 0.75; do
  w=wise$a-$CB
  [ -f $R/exp/$w/model.safetensors ] || sfvenv/bin/python $S/wise.py $RADIX $R/exp/$CB $a $R/exp/$w >> $S/export.log 2>&1
  canon $w; evalon $w $R/canon/$w $C code; evalon $w $R/canon/$w $G gen
done
log "evals:"; cat $S/evals.txt >> $S/queue.log

# ---- 5. live vLLM (DFlash2 overlay), same session: RadixArk vs code-best vs mix-best vs WiSE 0.5; code12 x2, ml12, gsm12
cd /workspace/qwen4/serve
export DATASETS="code12 ml12 gsm12" REPS=2 ML_REPS=1
dfl() { echo "{\"method\":\"dflash\",\"model\":\"$1\",\"num_speculative_tokens\":$2}"; }
for k in 7 3; do
  for m in radix:$RADIX code:$R/exp/$CB ${MB:+mix:$R/exp/$MB} wise:$R/exp/wise0.5-$CB; do
    l=sw-${m%%:*}-k$k; [ -f runs/$l/summary.txt ] && grep -q ARM_DONE runs/$l/summary.txt && continue
    log "start $l (${m#*:})"
    ARM_ENV="PYTHONPATH=/tmp/q4-dflash/vllm" NSPEC=$k SPEC_JSON="$(dfl ${m#*:} $k)" bash q4_arm4.sh $l > runs/$l.run.log 2>&1
    log "end $l rc=$? $(tr '\n' ' ' < runs/$l/summary.txt | head -c 900)"
  done
done
log "QUEUE_DONE"
