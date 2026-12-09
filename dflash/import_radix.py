"""Import RadixArk's SGLang-format DFlash2 checkpoint into a SpecForge canonical draft (exact copy, no casts)."""
import sys, yaml, torch
from safetensors.torch import load_file
from specforge.config.draft.codec.v1 import parse_draft
from specforge.loading import initialize_draft
from specforge.checkpoint import save_draft
cfg_path, src, target, out = sys.argv[1:5]
cfg = parse_draft(yaml.safe_load(open(cfg_path)), target_config=None)
m = initialize_draft(cfg, target=target, device="cpu", dtype=torch.bfloat16)
def rename(k):
    for a, b in (("layers.", "backbone.layers."), ("norm.", "backbone.final_norm."),
                 ("fc.", "fusion.fc."), ("hidden_norm.", "fusion.hidden_norm.")):
        if k.startswith(a):
            return b + k[len(a):]
    return k
sd = {rename(k): v for k, v in load_file(src).items()}
own = m.state_dict()
assert set(sd) == set(own), (set(sd) ^ set(own))
for k, v in sd.items():
    assert own[k].shape == v.shape and v.dtype == torch.bfloat16, k
missing, unexpected = m.load_state_dict(sd, strict=False)
assert not unexpected, unexpected
assert all(k not in own for k in missing), missing   # only target-bound tensors may be missing
for k, v in sd.items():
    assert torch.equal(m.state_dict()[k], v), k
save_draft(m, out)
print("saved", out, "tensors", len(sd), "missing(bound)", missing)
