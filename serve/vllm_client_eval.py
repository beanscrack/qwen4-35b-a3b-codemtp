"""Client-side checks against a running vLLM server: a coding sanity sample and GSM8K accuracy."""

import argparse
import concurrent.futures as cf
import json
import re
import time
import urllib.request

from datasets import load_dataset


THINK = False


def chat(port, messages, max_tokens, temperature=0.0):
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        # thinking off keeps GSM8K short (the Qwen4 template maps enable_thinking=False to effort "off")
        "chat_template_kwargs": {"enable_thinking": THINK},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"] or "", out["usage"]["completion_tokens"]


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    global THINK
    THINK = a.thinking

    code, ntok = chat(
        a.port,
        [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number "
          "iteratively, with a docstring and two doctests. Only output the code."}],
        400,
    )
    open(f"{a.out}/coding_sample.txt", "w").write(code)
    print(f"coding sample: {ntok} tokens, contains 'def ': {'def ' in code}")

    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))

    def one(ex):
        q = ex["question"] + "\nSolve step by step, then give the final answer as a number on the last line."
        text, n = chat(a.port, [{"role": "user", "content": q}], a.max_tokens)
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        pred = last_number(text)
        ok = pred is not None and abs(float(pred) - float(gold)) < 1e-6
        return ok, n, {"q": ex["question"], "gold": gold, "pred": pred, "text": text}

    t0 = time.time()
    with cf.ThreadPoolExecutor(32) as pool:
        res = list(pool.map(one, ds))
    dt = time.time() - t0
    acc = sum(r[0] for r in res) / len(res)
    toks = sum(r[1] for r in res)
    with open(f"{a.out}/gsm8k.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r[2]) + "\n")
    print(f"gsm8k n={len(res)} acc={acc:.4f} ({sum(r[0] for r in res)}/{len(res)}) "
          f"thinking={'on' if THINK else 'off'} temp=0 output_tok={toks} wall={dt:.0f}s ({toks/dt:.0f} tok/s at conc 32)")


if __name__ == "__main__":
    main()
