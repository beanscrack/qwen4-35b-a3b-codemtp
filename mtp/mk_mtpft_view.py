"""Build a serving view of the NVFP4 checkpoint with fine-tuned MTP weights.

usage: python mk_mtpft_view.py CKPT.safetensors OUTDIR
Every file/dir is symlinked to nvfp4-vllm except model-00004 (the only shard with mtp.*), which is rewritten
with the 31 mtp.* tensors replaced (same names, shapes, dtypes; all other tensors byte-identical).
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/workspace/qwen4/nvfp4-vllm"
SHARD = "model-00004-of-00004.safetensors"
ckpt, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for name in os.listdir(SRC):
    if name in (SHARD, ".cache"):
        continue
    dst = os.path.join(out, name)
    if not os.path.lexists(dst):
        os.symlink(os.path.join(SRC, name), dst)

with safe_open(ckpt, "pt") as f:
    new = {k: f.get_tensor(k) for k in f.keys()}
assert len(new) == 31 and all(k.startswith("mtp.") for k in new), len(new)
with safe_open(os.path.join(SRC, SHARD), "pt") as f:
    meta = f.metadata()
    tensors = {}
    changed = 0
    for k in f.keys():
        t = f.get_tensor(k)
        if k in new:
            n = new.pop(k)
            assert n.shape == t.shape and n.dtype == t.dtype, (k, n.shape, t.shape, n.dtype, t.dtype)
            changed += int(not torch.equal(n, t))
            t = n
        tensors[k] = t
assert not new, f"mtp tensors not in shard: {sorted(new)}"
tmp = os.path.join(out, SHARD + ".tmp")
save_file(tensors, tmp, metadata=meta)
os.replace(tmp, os.path.join(out, SHARD))
print(json.dumps({"out": out, "mtp_tensors_changed": changed, "shard_tensors": len(tensors)}))
