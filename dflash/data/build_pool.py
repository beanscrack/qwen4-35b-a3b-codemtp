"""General-domain prompt pool for DFlash2 forgetting checks and replay (same record format as mtp/p2/pool.jsonl).

Sources (prompts only; responses come from the Qwen4 NVFP4 target itself):
  gsm8k (train split, local parquet), nvidia/Nemotron-Math-v2 'low', nvidia/Nemotron-SFT-Multilingual-v1 stem_*/math_*,
  Magpie-Align/Magpie-Pro-MT-300K-v0.1 first turns.
usage: build_pool.py OUT.jsonl
"""
import ast, glob, hashlib, itertools, json, os, random, sys

import datasets
import pandas as pd

out = sys.argv[1]
rng = random.Random(1234)
HELD = 0.15
recs = []


def add(source, origin, lic, text):
    text = (text or "").strip()
    if not text or len(text) > 1600:
        return False
    rid = "g-" + hashlib.sha1((source + text).encode()).hexdigest()[:16]
    recs.append({"id": rid, "source": source, "origin": origin, "tag": source, "license": lic,
                 "messages": [{"role": "user", "content": text}]})
    return True


def msgs(v):
    return ast.literal_eval(v) if isinstance(v, str) else v


hub = os.path.join(os.environ["HF_HOME"], "hub")
pq = glob.glob(f"{hub}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
g = pd.read_parquet(pq).sample(frac=1.0, random_state=0)
n = 0
for q in g["question"]:
    n += add("gsm8k", "openai/gsm8k train", "MIT", q)
    if n >= 260:
        break

n = 0
for r in datasets.load_dataset("nvidia/Nemotron-Math-v2", split="low", streaming=True):
    n += add("math", "nvidia/Nemotron-Math-v2 low", "cc-by-4.0", msgs(r["messages"])[0]["content"])
    if n >= 160:
        break

for lang in ("de", "es", "fr", "it", "ja", "zh"):
    for kind, cap in (("stem", 45), ("math", 15)):
        n = 0
        for r in datasets.load_dataset("nvidia/Nemotron-SFT-Multilingual-v1", split=f"{kind}_{lang}", streaming=True):
            m = msgs(r["messages"])
            u = next((x["content"] for x in m if x["role"] == "user"), None)
            n += add("multilingual", f"nvidia/Nemotron-SFT-Multilingual-v1 {kind}_{lang}", "cc-by-4.0", u)
            if n >= cap:
                break

n = 0
for r in datasets.load_dataset("Magpie-Align/Magpie-Pro-MT-300K-v0.1", split="train", streaming=True):
    n += add("chat", "Magpie-Align/Magpie-Pro-MT-300K-v0.1 input1", "llama3", r["input1"])
    if n >= 400:
        break

seen, uniq = set(), []
for r in recs:
    if r["id"] not in seen:
        seen.add(r["id"]); uniq.append(r)
rng.shuffle(uniq)
for r in uniq:
    r["split"] = "heldout" if rng.random() < HELD else "train"
    r["mode"] = "think" if rng.random() < 0.2 else "nothink"
with open(out, "w", encoding="utf-8") as f:
    for r in uniq:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
import collections
print(collections.Counter((r["source"], r["split"]) for r in uniq))
