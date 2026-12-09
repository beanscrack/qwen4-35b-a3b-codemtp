"""Capture Qwen4 held-out records via VllmOfflineCaptureClient; compare with hook records; save records for eval."""
import glob, os, sys, torch
sys.path.insert(0, "/tmp/sfv/SpecForge")
from specforge.offline_capture import VllmOfflineCaptureClient
from tests.test_algorithms.fixtures import builtin_algorithm_registry
M, URL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
layout = builtin_algorithm_registry().resolve("dflash").providers.offline_for("text").capture_layout
files = sorted(glob.glob("/tmp/q4-dfft/feat/heldout/data_*.ckpt"))
recs = [torch.load(f, weights_only=True) for f in files]
ids = [r["input_ids"].tolist() for r in recs]
cs = torch.nn.functional.cosine_similarity
os.makedirs(OUT, exist_ok=True)
with VllmOfflineCaptureClient([URL], target_model_path=M, capture_layers=[19, 23, 27, 31, 35], layout=layout, target_hidden_size=2048) as c:
    with c.capture_rows(ids, sample_ids=list(range(len(ids)))) as rows:
        got = [r["aux_hidden_states"][0].clone() for r in rows]
pos, exact = [], 0
for f, g, r in zip(files, got, recs):
    exact += int(torch.equal(g, r["aux_hidden_state"]))
    pos.append(cs(g.float(), r["aux_hidden_state"].float(), dim=-1))
    torch.save({"input_ids": r["input_ids"], "loss_mask": r["loss_mask"], "aux_hidden_state": g}, os.path.join(OUT, os.path.basename(f)))
p = torch.cat(pos)
print(f"{OUT}: bit-identical {exact}/{len(got)}, cos mean {p.mean():.5f} min {p.min():.4f}")
