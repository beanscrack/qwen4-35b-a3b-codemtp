"""WiSE-FT: interpolate two SGLang-format DFlash2 drafters. usage: wise.py BASE_DIR FT_DIR ALPHA OUT_DIR  (out = (1-a)*base + a*ft)"""
import json, os, shutil, sys

import torch
from safetensors.torch import load_file, save_file

base, ft, a, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
b, f = load_file(f"{base}/model.safetensors"), load_file(f"{ft}/model.safetensors")
assert set(b) == set(f)
sd = {k: ((1 - a) * b[k].float() + a * f[k].float()).to(b[k].dtype).contiguous() for k in b}
os.makedirs(out, exist_ok=True)
save_file(sd, f"{out}/model.safetensors", metadata={"format": "pt"})
shutil.copy(f"{ft}/config.json", f"{out}/config.json")
print("wrote", out, "alpha", a)
