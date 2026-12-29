# Synthetic optimizer benchmark

[Experiment log](../EXPERIMENTS.md)

This repository contains a small Windows-friendly benchmark for real optimizer steps with the text-only causal language model loaded through `AutoModelForCausalLM`. The default Hub model is `Qwen/Qwen3.5-0.8B`; a local model directory can be passed with `--model`.

Each method and requested sequence budget runs in its own Python subprocess. The run uses BF16, LoRA, gradient checkpointing, one CUDA device, synthetic in-memory examples, and TRL's actual `SFTTrainer`, `DPOTrainer`, or `GRPOTrainer`. The parent process continues after a child OOM or other failure and records the outcome in JSON.

## Run the benchmark

Download the pinned model first ([install steps](../../README.md#install)). For an offline run, pass `--local-files-only`.

```powershell
.\.venv\Scripts\python.exe gsm8k/benchmark.py `
  --model .models\Qwen3.5-0.8B `
  --revision 2fc06364715b967f1860aea9cf38778875588b17 `
  --methods sft,dpo,grpo `
  --lengths 128,256,512 `
  --steps 3 `
  --warmup-steps 1 `
  --seed 42 `
  --output results\rtx5060-lora.json
```

To run one method or budget, reduce `--methods` or `--lengths`. `--steps` is the number of measured optimizer steps; `--warmup-steps` adds extra optimizer steps whose timings are omitted. Defaults are 3 measured steps and 1 warmup step. SFT/DPO default to one example per device step. GRPO's `--batch-size` is prompt groups per step, so its effective policy batch is `batch-size × grpo-generations` completions (2 by default); generation is aligned to one optimizer step with `steps_per_generation=1`. All settings are configurable from the CLI.

`--lengths` accepts comma-separated or whitespace-separated positive integers of at least 8 tokens. The values are requested budgets, not a promise that each trainer sees exactly that many non-padding tokens. SFT and DPO apply their configured maximum length. GRPO splits a requested budget roughly between prompt tokens and `max_completion_length`; the model may stop before the completion cap. The JSON stores pre-collation token estimates and observed non-padding trainer-input tokens per measured optimizer step.

The output file contains run configuration, package versions, model commit when available, device details, status, errors, step timings, training-token throughput, and CUDA peak allocated/reserved memory in bytes. Allocated-memory delta is measured against the CUDA allocation baseline before trainer construction. Reserved memory includes caching-allocator effects. Per-run stdout/stderr logs are stored beside the JSON file.

## Measured snapshot (2026-12-16)

These short runs used the RTX 5060 Laptop GPU (8,518,041,600 bytes reported), BF16, LoRA r=8/alpha=16, SDPA, seed 42, batch size 1, gradient accumulation 1, one warmup step, and two measured optimizer steps. Times are mean seconds per measured optimizer step. Token counts are observed non-padding policy-training input tokens per step. Memory is CUDA peak allocated / reserved in decimal GB.

| Method | Requested budget / GRPO group | Seconds per step | Training tokens per step | Peak allocated / reserved (GB) |
| --- | ---: | ---: | ---: | ---: |
| SFT | 128 | 1.416 | 128 | 1.75 / 1.88 |
| DPO | 128 | 1.753 | 256 | 1.89 / 2.00 |
| GRPO | 128 / G=2 | 15.044 | 256 | 1.89 / 2.01 |
| GRPO | 256 / G=4 | 28.175 | 1,024 | 2.71 / 2.90 |
| SFT | 1,024 | 3.054 | 1,024 | 2.71 / 2.95 |
| DPO | 1,024 | 4.012 | 2,048 | 3.82 / 4.21 |
| SFT | 2,048 | 4.788 | 2,048 | 3.82 / 4.28 |
| DPO | 2,048 | 6.513 | 4,096 | 6.02 / 6.80 |

The GRPO 128/G=2 and 256/G=4 completions were all clipped at `max_completion_length` (`clipped_ratio=1.0`), with no EOS-terminated completions in those runs. Their times include rollout generation within the installed TRL callback interval and are not decode-only throughput. These samples establish that these exact short runs completed; they do not establish stable limits or repeatability. The run JSONs were `results/pilot.json`, `results/group4.json`, `results/context.json`, and `results/context2048.json`. They were launched from a local model directory; the JSON did not record a resolved commit. The download command in the [install steps](../../README.md#install) pins the snapshot for future runs.

Reproduce the configurations (timings may differ with GPU thermal/power state and CUDA nondeterminism):

```powershell
.\.venv\Scripts\python.exe gsm8k/benchmark.py --model .models\Qwen3.5-0.8B --local-files-only --methods sft,dpo --lengths 128,1024,2048 --steps 2 --warmup-steps 1 --seed 42 --output results\reproduce-sft-dpo.json
.\.venv\Scripts\python.exe gsm8k/benchmark.py --model .models\Qwen3.5-0.8B --local-files-only --methods grpo --lengths 128 --grpo-generations 2 --batch-size 1 --steps 2 --warmup-steps 1 --seed 42 --output results\reproduce-grpo-g2.json
.\.venv\Scripts\python.exe gsm8k/benchmark.py --model .models\Qwen3.5-0.8B --local-files-only --methods grpo --lengths 256 --grpo-generations 4 --batch-size 1 --steps 2 --warmup-steps 1 --seed 42 --output results\reproduce-grpo-g4.json
```

## Interpreting benchmark results

- Throughput is derived from `TrainerCallback`'s `on_step_begin` to `on_step_end` interval. Model/tokenizer loading, dataset construction, and preprocessing are excluded. GRPO generation time is included only if the installed TRL version performs rollout generation within that interval; the JSON records this caveat.
- Training-token throughput counts non-padding masks passed to policy training. DPO counts chosen and rejected sequences. GRPO counts the prompt/completion masks in the policy batch. It is not decode-only generation throughput.
- SFT and DPO examples are synthetic. GRPO uses a deterministic position-based reward that creates within-group reward variation; it does not measure reward quality or learning quality.
- A short run is a systems probe, not a stable performance benchmark or a recommendation that a particular sequence length will fit. Results depend on the exact model revision, TRL/Transformers/PyTorch builds, GPU power and thermal state, background GPU use, and Windows driver behavior.
- Loading uses `AutoModelForCausalLM` with PyTorch SDPA by default and `use_kernels=False`, so the run does not fetch optional optimized kernels. To use eager attention, pass `--attention-implementation eager`.
- CUDA operations can remain nondeterministic despite recording and applying the seed.
