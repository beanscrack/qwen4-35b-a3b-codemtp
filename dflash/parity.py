"""Live parity: vLLM extract_hidden_states via VllmOfflineCaptureClient vs HF transformers output_hidden_states."""
import sys, torch
sys.path.insert(0, "/tmp/sfv/SpecForge")
from transformers import AutoModelForCausalLM, AutoTokenizer
from specforge.offline_capture import VllmOfflineCaptureClient
from tests.test_algorithms.fixtures import builtin_algorithm_registry

M = sys.argv[1]; URL = sys.argv[2]
LAYERS = [1, 9, 17, 25, 33]  # qwen3-4b-dflash preset target_layer_ids
layout = builtin_algorithm_registry().resolve("dflash").providers.offline_for("text").capture_layout
tok = AutoTokenizer.from_pretrained(M)
texts = ["def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n", "The capital of France is Paris. The capital of Japan is",
         "Explain speculative decoding in one paragraph. " * 20]
ids = [tok(t).input_ids for t in texts]
with VllmOfflineCaptureClient([URL], target_model_path=M, capture_layers=LAYERS, layout=layout, target_hidden_size=2560) as c:
    with c.capture_rows(ids, sample_ids=list(range(len(ids)))) as rows:
        got = [r["aux_hidden_states"].float() for r in rows]
hf = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16).cuda().eval()
for i, row in enumerate(ids):
    with torch.no_grad():
        out = hf(torch.tensor([row]).cuda(), output_hidden_states=True)
    # HF hidden_states[k + 1] is the output of layer k.
    ref = torch.cat([out.hidden_states[k + 1][0] for k in LAYERS], -1).float().cpu()
    g = got[i][0]
    cos = torch.nn.functional.cosine_similarity(g, ref, dim=-1)
    rel = ((g - ref).norm() / ref.norm()).item()
    # wrong-layer control: compare against the off-by-one convention
    ref_m1 = torch.cat([out.hidden_states[k][0] for k in LAYERS], -1).float().cpu()
    cos_m1 = torch.nn.functional.cosine_similarity(g, ref_m1, dim=-1)
    print(f"row {i}: T={len(row)} shape={tuple(got[i].shape)} cos min={cos.min():.5f} mean={cos.mean():.5f} rel_err={rel:.4f} | off-by-one cos mean={cos_m1.mean():.4f}")
    if cos.min() < 0.99:
        bad = (cos < 0.99).nonzero().flatten().tolist()
        per_layer = [torch.nn.functional.cosine_similarity(g.view(len(row),5,-1)[:, l], ref.view(len(row),5,-1)[:, l], dim=-1) for l in range(5)]
        print("  low-cos positions:", bad[:20], "of", len(row))
        for p in bad[:3]:
            print("  pos", p, "per-layer cos", [round(float(x[p]),4) for x in per_layer], "ref norm", round(float(ref[p].norm()),1))
        print("  per-layer mean cos", [round(float(x.mean()),5) for x in per_layer])
del hf; torch.cuda.empty_cache()
hf32 = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).cuda().eval()
hfb = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).cuda().eval()
row = ids[2]
with torch.no_grad():
    o32 = hf32(torch.tensor([row]).cuda(), output_hidden_states=True)
    ob = hfb(torch.tensor([row]).cuda(), output_hidden_states=True)
r32 = torch.cat([o32.hidden_states[k + 1][0] for k in LAYERS], -1).float().cpu()
rb = torch.cat([ob.hidden_states[k + 1][0] for k in LAYERS], -1).float().cpu()
cs = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
for name, x in (("vllm-bf16", got[2][0]), ("hf-bf16", rb)):
    c = cs(x, r32); print(f"fp32 ref vs {name}: cos min={c.min():.4f} mean={c.mean():.5f} rel_err={((x-r32).norm()/r32.norm()).item():.4f}")
