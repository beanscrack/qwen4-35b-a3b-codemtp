# Qwen4Exp target: expose DFlash/EAGLE3 aux hidden states (the normalized HC mix that feeds
# attention in layer L, L = target_layer_id + 1), matching SGLang's Qwen4 day-0 taps (#55182).
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:60], n)
    s = s.replace(old, new)
rep("from vllm.model_executor.models.interfaces import (\n    HasInnerState,",
    "from vllm.model_executor.models.interfaces import (\n    EagleModelMixin,\n    HasInnerState,")
rep("class Qwen4ExpModel(nn.Module):", "class Qwen4ExpModel(nn.Module, EagleModelMixin):")
# layer forward: optional capture list
rep("""        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:
        if prev_block_output is None:""",
"""        ngram_context: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:
        if prev_block_output is None:""")
rep("""            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":""",
"""            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if aux_hidden_states is not None:
            # DFlash taps: the attention input (normalized gated HC mix) of this layer.
            aux_hidden_states.append(block_input.clone())
        if self.layer_type == "linear_attention":""")
rep("""        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None""",
"""        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []""")
rep("""                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(""",
"""                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                aux_hidden_states=(
                    aux_hidden_states
                    if layer_idx in self.aux_hidden_state_layers
                    else None
                ),
            )
            if deepstack_input_embeds is not None and layer_idx < len(""")
rep("""            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states""",
"""            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states""")
open(p, "w").write(s)
print("patched", p)
