"""Aggregate vLLM SpecDecoding metric lines of a server log: mean acceptance length + per-position rates."""
import re, sys
acc = dr = 0; pos = None; w = 0
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens.*Per-position acceptance rate: ([\d., ]+?), Avg", line)
    if not m: continue
    a, d = int(m[1]), int(m[2]); p = [float(x) for x in m[3].split(",")]
    acc += a; dr += d; w += d
    pos = [x * d for x in p] if pos is None else [s + x * d for s, x in zip(pos, p)]
k = len(pos) if pos else 1
print(f"{sys.argv[1]}: mean_acc_len={1 + acc / (dr / k):.3f} per_pos={[round(s / w, 3) for s in pos] if pos else None} drafted={dr}")
