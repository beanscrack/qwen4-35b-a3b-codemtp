"""Long-context coding prompts (~22K tokens of real source + a task) for draft-acceptance checks.

Sends 8 requests at concurrency 1 (thinking off, greedy). Acceptance is read from the server log afterwards.
"""
import argparse
import json
import os
import re
import time
import urllib.request

SRC = "/tmp/qwen4-vllm/vllm-pr71659/vllm"
FILES = [
    "v1/core/sched/scheduler.py",
    "v1/worker/gpu_model_runner.py",
    "config/speculative.py",
    "entrypoints/openai/serving_chat.py",
    "model_executor/layers/fused_moe/layer.py",
    "v1/engine/core.py",
    "model_executor/layers/linear.py",
    "v1/attention/backends/flashinfer.py",
]
CHARS = 75000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for rel in FILES:
        p = os.path.join(SRC, rel)
        if not os.path.exists(p):
            continue
        text = open(p).read()[:CHARS]
        fns = [m for m in re.findall(r"\n    def ([a-z_][a-z0-9_]{6,})\(", text) if not m.startswith("_")]
        fn = fns[len(fns) // 2] if fns else "the main class"
        q = (f"Here is the start of `{rel}`:\n\n```python\n{text}\n```\n\n"
             f"Write a pytest test module for `{fn}` covering its main branches. Use small fakes instead of real GPU objects. "
             "Only output the code.")
        body = {"model": "qwen4", "messages": [{"role": "user", "content": q}], "max_tokens": 1500,
                "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:
            out = json.load(r)
        u = out["usage"]
        res.append({"file": rel, "fn": fn, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                    "s": round(time.time() - t0, 2)})
        print(json.dumps(res[-1]), flush=True)
    pt = sum(r["prompt_tokens"] for r in res) / len(res)
    ct = sum(r["completion_tokens"] for r in res)
    tt = sum(r["s"] for r in res)
    print(f"longctx n={len(res)} mean_prompt_tokens={pt:.0f} completion_tokens={ct} decode_wall={tt:.1f}s")


if __name__ == "__main__":
    main()
