"""Replay p2/gen.jsonl sequences through a target-only vLLM server armed with dflash_aux_capture.py.

usage: dfl_capture_client.py OUT_DIR [--train-tokens N] [--limit N] [--port 8016]
Writes OUT_DIR/{train,heldout}/data_<id>.ckpt (SpecForge offline DFlash records) and OUT_DIR/status.jsonl.
Resumable: sequences with a verified record are skipped.
"""
import argparse, http.client, json, os, random, sys, time

import torch

GEN = "/workspace/qwen4/mtp/p2/gen.jsonl"


def load(train_tokens, seed=0, gen=GEN):
    rows = [json.loads(l) for l in open(gen)]
    held = [r for r in rows if r["split"] == "heldout"]
    train = [r for r in rows if r["split"] == "train"]
    random.Random(seed).shuffle(train)
    picked, tot = [], 0
    for r in train:
        n = r["prompt_tokens"] + r["completion_tokens"]
        if tot + n > train_tokens:
            continue
        picked.append(r); tot += n
    return held + picked, tot


def post(port, seq):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    body = json.dumps({"model": "qwen4", "prompt": seq, "max_tokens": 1, "temperature": 0})
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse(); data = resp.read(); conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {data[:300]!r}")


def verify(path, seq, P):
    rec = torch.load(path, mmap=True, weights_only=True)
    ids = rec["input_ids"]
    ok = ids.tolist() == seq and rec["aux_hidden_state"].shape == (len(seq), 10240) \
        and int(rec["loss_mask"].sum()) == len(seq) - P
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--train-tokens", type=int, default=2_600_000)
    ap.add_argument("--gen", default=GEN); ap.add_argument("--limit", type=int); ap.add_argument("--port", type=int, default=8016)
    a = ap.parse_args()
    cap = os.environ["DFLASH_CAPTURE_DIR"]
    recs, tot = load(a.train_tokens, gen=a.gen)
    if a.limit:
        recs = recs[: a.limit]
    print(f"{len(recs)} sequences ({tot} train tokens selected)", flush=True)
    status = os.path.join(a.out, "status.jsonl")
    done = set()
    if os.path.exists(status):
        done = {json.loads(l)["id"] for l in open(status) if json.loads(l).get("ok")}
    t0 = time.time(); n = 0
    for r in recs:
        if r["id"] in done:
            continue
        seq = list(r["prompt_token_ids"]) + list(r["completion_token_ids"]); P = len(r["prompt_token_ids"])
        path = os.path.join(a.out, r["split"], f"data_{r['id']}.ckpt")
        for f in ("ARM", "ARM.done"):
            if os.path.exists(os.path.join(cap, f)):
                os.remove(os.path.join(cap, f))
        with open(os.path.join(cap, "ARM.tmp"), "w") as f:
            f.write(f"{path}\n{P}\n{len(seq)}\n")
        os.replace(os.path.join(cap, "ARM.tmp"), os.path.join(cap, "ARM"))
        err = None
        try:
            post(a.port, seq)
            ok = os.path.exists(os.path.join(cap, "ARM.done")) and verify(path, seq, P)
        except Exception as exc:
            ok, err = False, f"{type(exc).__name__}: {exc}"
        with open(status, "a") as f:
            f.write(json.dumps({"id": r["id"], "split": r["split"], "mode": r["mode"], "T": len(seq),
                                "P": P, "ok": ok, "err": err}) + "\n")
        n += 1
        if n % 50 == 0:
            print(f"{n} done, {time.time() - t0:.0f}s", flush=True)
    print(f"finished {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
