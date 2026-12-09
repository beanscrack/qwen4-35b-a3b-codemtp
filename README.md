# Qwen4-35B-A3B: coding MTP head and vLLM serving notes

This repository has the code behind [beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP), which is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in NVFP4 with its MTP draft head fine-tuned for coding. The head was trained by self-distillation on the model's own outputs. It raises MTP acceptance length from 2.69 to 3.24 on coding and from 2.90 to 3.44 on GSM8K. On stock vLLM settings that is +14-15% decode throughput, with identical outputs, because the main model is unchanged.

It is the Qwen4 port of [swift-flashnext-inference](https://github.com/beanscrack/swift-flashnext-inference) (Qwen3.8 Flash-Next). Results and the model card are on the Hugging Face page.

## Layout

| path | what |
|---|---|
| `vllm-patches/0001-mtp-draft-vocab-ids.patch` | `draft_vocab_ids` speculative option: an MTP/EAGLE drafter that shares the target lm_head computes logits only for a token list, optionally on an FP8/NVFP4 copy. Against vLLM `ce124f7` ([#71659](https://github.com/vllm-project/vllm/pull/71659)). Upstream is getting the same idea through [#67897](https://github.com/vllm-project/vllm/pull/67897). |
| `vllm-patches/0002-sm120-skinny-gemm-plans.patch` | SM120 entries for vLLM's Qwen4 skinny-GEMM plan table. Neutral end to end; for reference only. |
| `mtp/p2/` | P2: greedy self-distillation generation against a local vLLM server (`gen.py`, `gen_run.sh`). |
| `mtp/p2b/` | P2b: capture of the main model's hidden states, a vLLM import hook loaded through `sitecustomize.py` (`swift_hidden_capture.py`) plus the client. FP8 row-scaled, 8 KB per token. |
| `mtp/p3/` | P3: offline simulator of vLLM's MTP recurrence (`simulate.py`), unrolled-training reference and its check against sequential decoding (`ttt.py`, `verify_ttt.py`). |
| `mtp/p3b/` | P3b: trainer (`train.py`, 4-step unroll, CE over the draft-vocabulary rows, held-out tokens-per-cycle model selection) and its runner. |
| `mtp/lib/` | Stand-alone PyTorch implementation of the Qwen4 MTP layer: QSA sparse attention, 256-expert MoE, hyper-connections. |
| `mtp/mk_mtpft_view.py` | Builds a serving checkpoint: the base release with the shard holding `mtp.*` rewritten. |
| `serve/` | Benchmark harness (`q4_arm.sh`, `vllm bench serve` on `code12.jsonl`), GSM8K/acceptance client, long-context client, spec-decode log summarizer. |
| `skinny/` | Skinny-GEMM micro-benchmark used for the SM120 plan table. |
| `tools/cardlock.sh` | A lock directory that lets queued GPU jobs share one card. |

Scripts assume a `/workspace/qwen4` working directory, the vLLM build in `/tmp/qwen4-vllm/vllm-pr71659/.venv` and CUDA 13.2. Adjust the paths at the top of each script. The training prompts come from CC BY 4.0 datasets (nvidia/OpenCodeReasoning, nvidia/Nemotron-SFT-OpenCode-v1, deepmind/code_contests). The prompt pool, generated data and hidden-state captures (38 GB) are not included.

## Pipeline

1. **Serve** the NVFP4 checkpoint and run `mtp/p2/gen_run.sh`. This writes greedy completions (`gen.jsonl`): prompts up to 400 tokens, sequences up to 2,048 tokens, thinking on and off.
2. **Capture** with `mtp/p2b/capture_run.sh`. It starts an eager vLLM server with the capture hook and replays every sequence. It stores the 4 × 2,048 hyper-connection hidden states and the target's argmax labels. Qwen4 uses M-RoPE positions `[3, T]`; text-only rows are `arange(T)`, and the client checks this.
3. **Check** with `mtp/p3/verify_ttt.py fp32`. The unrolled trainer must match sequential decoding (5e-6 in fp32; bf16 differs only through MoE routing near-ties). `simulate.py` gives the original head's offline acceptance, which should match live vLLM.
4. **Train** with `mtp/p3b/p3_run.sh`: 902 steps, about 5.5 s per step, 29.5 GiB peak on one RTX PRO 6000. The best checkpoint is chosen by held-out tokens per cycle.
5. **Build and benchmark** with `mtp/mk_mtpft_view.py best.safetensors OUT`, then `MODEL=OUT bash serve/q4_arm.sh LABEL`.

## Results (RTX PRO 6000 Blackwell, MTP k=3, thinking off)

The `vllm bench serve` numbers first published here were measured with thinking on by mistake: with `--backend openai-chat`, vLLM's benchmark client silently drops `--chat-template-kwargs` (fix in [vllm-project/vllm#72293](https://github.com/vllm-project/vllm/pull/72293)). `serve/q4_arm.sh` now passes the flag through `--extra-body`, and the rows below were rerun with thinking off. The GSM8K, long-context and llama.cpp numbers used other clients and were not affected.

| setting | head | 1 request tok/s | 4 requests tok/s | acceptance length |
|---|---|---|---|---|
| stock vLLM | original | 280.9 | 700.8 | 2.69 |
| stock vLLM | coding | **323.8** | **801.9** | 3.24 |
| + draft vocab 49K, FP8 draft head, Marlin MoE | original | 318.1 | 766.5 | 2.66 |
| + draft vocab 49K, FP8 draft head, Marlin MoE | coding | **394.6** | **852.7** | 3.18 |

Other settings, original head → coding head:

- **Long-context coding prompts** (mean 15.3K tokens, 1 request, stock settings): acceptance length 2.92 → 3.59, 291 → 354 tok/s.
- **GSM8K-200, thinking off:** acceptance length 2.90 → 3.44, accuracy unchanged.
- **GSM8K-200, thinking on** (32 requests): acceptance length 2.89 → 3.37, 2,004 → 2,254 tok/s.
- **Multilingual prompts** (zh, ja, ru, es, fr, ko, ar; vLLM with [#67897](https://github.com/vllm-project/vllm/pull/67897) 32K static + 16K dynamic draft rows, Marlin MoE): acceptance length 2.18 → 2.47, 259 → 292 tok/s at 1 request, 642 → 668 at 4.
- **Sampling at temperature 1.0** (top_p 0.95, top_k 20): acceptance length 2.60 → 3.10. At 1 request, 273 → 313 tok/s on stock settings (+15%) and 328 → 363 with the draft-vocab stack (+11%).
- **llama.cpp** (master `a105b19`, NVFP4 GGUF, `-md` draft GGUF, `--spec-type draft-mtp`, 3 drafts, 1 request): 52% → 73% of draft tokens accepted on code, 162 → 194 tok/s (+20%); 137 → 161 tok/s on multilingual prompts (+17%). The draft GGUF is `Qwen4-35B-A3B-MTP-coding-BF16.gguf` in [beanscrack/Qwen4-35B-A3B-NVFP4-GGUF](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-GGUF).

For comparison, the [RadixArk DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (vLLM support in review: [#66787](https://github.com/vllm-project/vllm/pull/66787)) was faster than this head on stock settings, on a second, faster card: about 10% with K=3, and 37% at 1 request with K=7. With the draft-vocab stack this head was fastest at 4 requests, but DFlash2 K=7 was still faster at 1 request. Details are in the Hugging Face card. A DFlash2 fine-tune on this head's coding data gave no live gain; its setup is in [dflash/](dflash/).

Held-out offline acceptance per draft step: 0.84 / 0.49 / 0.18 / 0.05 for the original head and 0.83 / 0.65 / 0.51 / 0.38 for the coding head (tokens per cycle 2.56 → 3.37).

## License

Apache 2.0.
