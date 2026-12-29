# E0 and E1 | Prompt, scorer and supervised fine-tuning

[Experiment log](../EXPERIMENTS.md) · Next: [DPO and GRPO](E2_E3_DPO_GRPO.md). Statements here that the official test split is unused were true when this was written. It was [used once](OFFICIAL_TEST_RESULTS.md), after E10.

## E0 · Development baseline

After following the [install steps](../../README.md#install), run these commands from the repository root.

```powershell
.\.venv\Scripts\python.exe src/fetch_gsm8k.py
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --limit 64 --batch-size 32 --max-new-tokens 384 --output results/gsm8k-dev
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --limit 64 --batch-size 32 --max-new-tokens 384 --prompt-version v2 --output results/gsm8k-dev-v2
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --limit 64 --batch-size 32 --max-new-tokens 384 --prompt-version v3 --output results/gsm8k-v3
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --limit 64 --batch-size 32 --max-new-tokens 384 --prompt-version v3 --thinking --output results/gsm8k-v3-thinking
.\.venv\Scripts\python.exe src/audit_gsm8k.py --paired results/gsm8k-dev results/gsm8k-dev-v2 results/gsm8k-v3 results/gsm8k-v3-thinking
```

The download helper verifies the SHA-256 of the [pinned OpenAI training split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl). The official test split stays untouched. Sort the 7,473 unique questions by the SHA-256 of the UTF-8 string `42:` followed by the original question. Reserve the first 256 for development. The initial run uses the first 64 of these in order.

For future SFT examples, DPO pairs and GRPO prompts, exclude **all 256** held-out questions before generating training data. This leaves 7,217 eligible questions. Preserve the same evaluation order, prompt, decoding settings and answer parser across checkpoints. The split controls overlap with this project's training data. Public benchmark questions may already have appeared during model pretraining.

Each run requires a fresh output directory. The manifest lists all 256 question hashes. Batch JSONL files contain prompts, continuations, parsed answers and per-question flags. A completed run adds `summary.json` with metrics, versions, model weight hashes and settings. These local artifacts are ignored by Git.

All four runs use the original Qwen3.5-0.8B text model with BF16, greedy decoding, no examples and a 384-token generation cap. Only E0.4 enables native thinking. Thinking and the final answer share the budget. In that mode the evaluator saves and scores only the answer after the closing thinking marker. An unclosed block counts as an unanswered question. The primary score requires a standalone final line of `#### number` and exact decimal equality. Invalid outputs and capped generations remain in the denominator. The audit also accepts a single trailing period as a separate diagnostic. The last-number fallback in the JSON can incorrectly credit intermediate calculations, especially for truncated responses.

### Baseline results on the same 64 development questions

| Prompt | Strict correct | Valid final line | Correct allowing a period | Hit token cap | Mean new tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0.1 · v1 | 5/64 (7.8%) | 14/64 | 13/64 (20.3%) | 10/64 | 178.5 |
| E0.2 · v2 | 7/64 (10.9%) | 48/64 | 7/64 (10.9%) | 3/64 | 51.1 |
| E0.3 · v3 | 25/64 (39.1%) | 54/64 | 25/64 (39.1%) | 8/64 | 138.8 |
| E0.4 · v3 with thinking | 0/64 (0%) | 0/64 | 0/64 (0%) | 64/64 | 384.0 |

The v1 prompt showed the format inline before a sentence-ending period. After observing frequent trailing periods, we tried v2 with the format on a separate line and explicit instructions to omit units and punctuation. This exploratory change increased format compliance and shortened responses. The ranking reversed when the scorer allowed a period. The small sample and multiple wording changes prevent attributing a reasoning improvement to the revised prompt. Freeze the prompt and scorer before comparing trained checkpoints.

E0.3 changed the v2 instruction to request one short equation per step. This recovered 20 previously missed questions and lost two previously correct ones. Allowing a trailing period gave the same scores for v2 and v3. The gain therefore survives that parser change. These exploratory results reuse the same 64 development questions and cannot establish held-out performance.

E0.4 kept the v3 user message and enabled native thinking. All 64 generations reached the cap before the closing thinking marker. The zero score measures failure to produce answers within this budget. It cannot establish how often completed answers would be correct.

### Thinking budget diagnostic

The follow-up uses the first 16 questions in the same fixed order. The long run processes a single partial batch of 16. The original runs used batches of 32, so batch composition also differs.

```powershell
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --limit 16 --batch-size 32 --max-new-tokens 2048 --prompt-version v3 --output results/gsm8k-v3-thinking-2048 --thinking
.\.venv\Scripts\python.exe src/audit_gsm8k.py --paired --limit 16 results/gsm8k-v3 results/gsm8k-v3-thinking results/gsm8k-v3-thinking-2048
```

On this prefix, v3 without thinking scored 4/16 at 384 tokens. With thinking enabled, all 16 generations exhausted both the 384-token and 2,048-token budgets without emitting the closing marker. Increasing the budget alone did not recover a final answer in this greedy decoding probe. The cause remains open. Use E0.3 as the reference for the first SFT comparison and keep the other 192 development questions separate for a fresh check.

## E1 · Completion-only supervised fine-tuning

How does the E0.3 score change during one pass over 7,217 GSM8K solutions? The run saves five nested LoRA checkpoints. Each uses the same initial weights, shuffle and learning rate. More examples also mean more optimizer updates, so the experiment cannot isolate the effect of dataset size at fixed compute.

1. Exclude all 256 development questions, then sort by SHA-256 of UTF-8 `sft:42:` plus the question. Each checkpoint has seen a prefix of that order exactly once.
2. Render the E0.3 user prompt with thinking disabled. Remove inline calculator annotations such as `<<3*4=12>>` from the expert solution, keep the written explanation and final answer, then append the end-of-turn token. No sample is truncated.
3. Train rank-8 LoRA with alpha 16 on all linear layers except the output head. Keep the BF16 base frozen. Use AdamW with constant learning rate 0.0001, zero weight decay and gradient clipping at norm 1. Each update covers 20 questions except the final 17. Length bucketing and a 4,608 padded-token target split each update into smaller batches.
4. Compute next-token cross-entropy only over assistant tokens, including the end-of-turn token. Divide the summed loss by the number of answer tokens across the entire update. The output projection operates in chunks of 256 supervised positions to reduce memory use.
5. Reload each adapter against the original model. Keep the same 64 questions, prompts, batch size, 384-token cap and scoring rules as E0.3. Compare each checkpoint directly with E0.3.

Run after staging the dataset, model and E0.3 baseline. Use a fresh training directory. The default training limit is 100 examples for a short exercise. The full sweep requires the explicit `--until 7217` below.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe src/train_gsm8k.py --until 7217
foreach ($size in 100,500,1000,3000,7217) {
    .\.venv\Scripts\python.exe src/evaluate_gsm8k.py --adapter "results/sft/$size" --prompt-version v3 --batch-size 32 --limit 64 --max-new-tokens 384 --output "results/sft/eval-$size"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $size" }
}
.\.venv\Scripts\python.exe src/report_sft.py --output results/sft/report.json
```

The report verifies the training split, model and adapter checksums, rendered prompts, question order, decoding settings and strict scores. The local `steps.jsonl` log records training loss and gradient norm for each update. The adapter folders contain inference weights and progress metadata. They do not include optimizer state for resuming training.

### SFT results

The RTX 5060 Laptop GPU completed 361 updates on 672,712 target tokens in 26 min 10 s, excluding setup and evaluation. Peak PyTorch allocation was 3.03 GiB. The adapter trained 5,411,328 parameters. [Aggregate results and hashes](../../reports/sft_results.json) record each checkpoint. Gains and losses compare strict correctness on the same questions against E0.3.

| Examples | Updates | Strict correct | Valid final line | Capped | Gains / losses | Mean new tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 25/64 (39.1%) | 54 | 8 | — | 138.8 |
| 100 | 5 | 15/64 (23.4%) | 47 | 11 | 3 / 13 | 144.3 |
| 500 | 25 | 22/64 (34.4%) | 57 | 7 | 5 / 8 | 123.4 |
| 1,000 | 50 | 26/64 (40.6%) | 60 | 4 | 9 / 8 | 101.1 |
| 3,000 | 150 | 32/64 (50.0%) | 60 | 3 | 13 / 6 | 105.0 |
| 7,217 | 361 | 29/64 (45.3%) | 61 | 3 | 12 / 8 | 106.5 |

At 3,000 examples, ten of the 13 newly correct answers had previously been valid but numerically wrong. Three had invalid baseline formatting. All six regressions still had valid final lines. Allowing a trailing period leaves every checkpoint's correct count unchanged.

The final checkpoint recovered five questions that the 3,000-example checkpoint missed and lost eight it had solved. A three-question gap on a reused development sample from one training run is insufficient evidence of overfitting or an optimal data size.

### Validation on 192 additional questions

The follow-up evaluates the original model and the two selected checkpoints on development IDs 065–256. They were excluded from training and from the initial 64-question sweep. The prompt, scoring, greedy decoding, batch size and generation cap stay fixed. The primary comparison pairs SFT-3000 with SFT-7217 by question. The two comparisons with the original model are exploratory. The official test split remains unused.

| Checkpoint | Strict correct | Valid final line | Hit token cap | Mean new tokens |
| --- | ---: | ---: | ---: | ---: |
| Original | 66/192 (34.4%) | 150 | 38 | 154.4 |
| SFT-3000 | 86/192 (44.8%) | 183 | 9 | 105.2 |
| SFT-7217 | 86/192 (44.8%) | 183 | 9 | 106.1 |

Both adapters solved 68 questions in common, each solved 18 the other missed, and both missed 88. The exact two-sided McNemar test gives p = 1.0 for the 18 versus 18 discordant pairs. This tie does not establish equivalence or an optimal training size. Both checkpoints come from one training trajectory.

Against the original model, SFT-3000 gained 41 and lost 21 correct answers. SFT-7217 gained 39 and lost 19. The corresponding exploratory p-values are 0.015 and 0.012, unadjusted for multiple comparisons. Allowing a trailing period left all three scores unchanged. See [validation results and hashes](../../reports/validation_results.json). Keep these development results separate from the earlier checkpoint selection scores.

Run after the E1 sweep. The offset skips the first 64 questions without changing their order or IDs.

```powershell
foreach ($size in 0,3000,7217) {
    $extra = @()
    if ($size) { $extra = @('--adapter', "results/sft/$size") }
    .\.venv\Scripts\python.exe src/evaluate_gsm8k.py --offset 64 --limit 192 --batch-size 32 --prompt-version v3 --max-new-tokens 384 --output "results/validation/$size" @extra
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $size" }
}
.\.venv\Scripts\python.exe src/report_validation.py --output results/validation/report.json
```
