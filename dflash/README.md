# DFlash2 drafter fine-tune for Qwen4-35B-A3B

Fine-tunes of [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) on the target model's own greedy generations, with [SpecForge](https://github.com/sgl-project/SpecForge). The weights are at [beanscrack/Qwen4-35B-A3B-DFlash2-CodeFT](https://huggingface.co/beanscrack/Qwen4-35B-A3B-DFlash2-CodeFT): `code/` (coding data only) and `mix/` (coding plus general data).

**Result: no live gain.** Offline, the fine-tunes raise the simulated acceptance length on held-out coding sequences by about 5%. Live in vLLM they are within noise of the RadixArk weights on code and slower on math. The setup is kept here so the experiment can be reproduced or extended.

## Pipeline

1. `import_radix.py`: convert the RadixArk checkpoint to SpecForge's layout (round trip bit-identical; note `is_causal: true`).
2. Training data:
   - Coding: target greedy answers to the coding prompt pool (`../mtp`).
   - General (for `mix`): `data/build_pool.py` and `data/gen2_run.sh` (GSM8K, Nemotron math, multilingual STEM and math, Magpie prompts).
3. `dfl_capture_run.sh`, `dfl_capture_client.py`, `dflash_aux_capture.py` and `sitecustomize.py`: run the sequences through vLLM and record the DFlash2 tap features (block input of layers 20, 24, 28, 32, 36) in SpecForge's offline record format.
4. `train_q4_dflash2.yaml` and `dft_train_run.sh`: train (lk_lambda token loss + selector, dpace weighting, LR 1e-4, 2 epochs, 512 anchors).
5. `sweep/sweep_queue.sh`: the settings sweep, export and held-out evaluation. `sweep/wise.py` interpolates weights (WiSE-FT); `sweep/evals.txt` holds the raw evaluation lines.
6. `vllm-overlay/q4_aux_patch.py`: exposes Qwen4Exp's auxiliary hidden states so vLLM can serve DFlash2. vLLM PR [#66787](https://github.com/vllm-project/vllm/pull/66787) adds the same thing upstream.

`parity.py`, `q4_equiv.py` and `e2e_run.sh` check that captured features and the imported checkpoint match the reference.

## Results

Simulated acceptance length on held-out sequences (SpecForge evaluation):

| drafter | code | general |
|---|---:|---:|
| RadixArk | 3.771 | 3.100 |
| code (`full-lr1e4-e2`) | **3.951** | 3.137 |
| full, LR 3e-4 | 3.938 | 3.089 |
| full, 4 epochs | 3.948 | 3.112 |
| mix (`mix-lr1e4-e2`) | 3.948 | **3.197** |
| WiSE 0.5 of code | 3.912 | 3.135 |

Live vLLM, K=7, greedy, thinking off, 512 output tokens, output tok/s at 1 / 4 concurrent requests (acceptance length in brackets):

| drafter | code12 | gsm12 (1 run) |
|---|---|---|
| RadixArk | 479 / 962 (4.39 / 4.29) | 419 / 938 |
| code | 494 / 960 (4.56 / 4.40) | 363 / 904 |
| mix | 484 / 950 (4.44 / 4.35) | 375 / 862 |

On SpecForge's own tasks with thinking on (HumanEval / MBPP / GSM8K / MATH500), `mix` and RadixArk tie: 4.86 / 4.87 / 5.78 / 5.34 against 4.85 / 4.83 / 5.79 / 5.34.

Paths in the scripts point at `/workspace/qwen4` (this repository's working directory) and need adjusting for another machine.
