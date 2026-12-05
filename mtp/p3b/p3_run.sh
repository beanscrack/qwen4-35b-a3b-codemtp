#!/usr/bin/env bash
# P3 for Qwen4 MTP: (1) TTT forward vs sequential reference, (2) offline sim of the ORIGINAL head on heldout,
# (3) write those numbers into common.ORIG_RT, (4) fine-tune (train.py). Card lock held throughout.
set -uo pipefail
Q=/workspace/qwen4/mtp
PY=/tmp/qwen4-vllm/vllm-pr71659/.venv/bin/python
source /workspace/qwen4/tools/cardlock.sh
card_acquire q4-p3-train 40 || exit 3
trap card_release EXIT INT TERM HUP
st() { echo "$(date -u +%FT%TZ) $*" >> $Q/p3b/run.status; }
cd $Q/p3
# Gate: TTT == sequential reference in fp32 (bf16 differs only by MoE routing near-ties; see diag_rows.json).
grep -q '"PASS": true' verify_ttt_fp32router.json || { st "fp32 verify did not PASS - stopping"; exit 4; }
if [ "${SKIP_SIM:-0}" != 1 ]; then
st "simulate start"; $PY simulate.py bf16 > simulate.log 2>&1; st "simulate rc=$?"
fi
$PY - <<'P' || { st "ORIG_RT patch failed"; exit 5; }
import json, re
r = json.load(open("/workspace/qwen4/mtp/p3/sim_results_bf16.json"))["round_end"]
p = "/workspace/qwen4/mtp/p3b/common.py"; s = open(p).read()
new = 'ORIG_RT = {\n    "acc": %r,\n    "tokens_per_cycle": %r,\n}' % (r["acc"], r["tokens_per_cycle"])
s, n = re.subn(r"ORIG_RT = \{.*?\n\}", new, s, count=1, flags=re.S); assert n == 1
s = s.replace("# simulate.py round-end numbers for the ORIGINAL weights (p3/sim_results_bf16.json)",
              "# simulate.py round-end numbers for the ORIGINAL Qwen4 MTP weights (p3/sim_results_bf16.json)")
open(p, "w").write(s); print(new)
P
[ "${SIM_ONLY:-0}" = 1 ] && { st "SIM_ONLY done"; exit 0; }
st "train start"; cd $Q/p3b; $PY train.py > train.log 2>&1; st "train rc=$?"
