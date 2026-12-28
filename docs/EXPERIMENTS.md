# Experiment log

The full account of experiments E0 to E6, a summary of E7 to E9, the E10 replication, the official test evaluation, and the synthetic optimizer benchmark. E11 to E14 and the main SQL experiment have their own pages, linked in the table below. Start with the [README](../README.md) for the question, the headline results and installation. The [E7-E9 report](gsm8k/OVERNIGHT.md) covers the overnight run in detail, and the [roadmap](../ROADMAP.md) lists the decisions and the next experiments.

**Data.** Scores for E0 to E10 are on questions held out from the GSM8K train file. Both development slices were reused many times. E10 adds 2,048 fresh questions from the same file. The [official test split](#official-gsm8k-test-split) was used once, after E10. Statements in earlier sections that it was unused were true at that time.

**Reproducibility.** Raw predictions and training logs are not published, and only [some adapters](../README.md#published-models) are. Files under `results/` in the commands below exist only after you generate them. See [what a clean clone can reproduce](../README.md#what-a-clean-clone-can-reproduce).

| Experiment | Question | Outcome |
| --- | --- | --- |
| [E0](#gsm8k-development-baseline) | Which prompt and scoring rules should stay fixed? | Prompt v3 without thinking, 25/64 |
| [E1](#e1--completion-only-supervised-fine-tuning) | How does the score change over one SFT pass? | 66 to 86 of 192 at 3,000 examples, and still 86 at 7,217 |
| [E2](#e2--offline-preference-optimization) | Does DPO on 65 pairs add accuracy? | No net gain: 86 of 192 |
| [E3](#e3--online-group-relative-policy-optimization) | Do eight GRPO updates add accuracy? | No measured gain: 83 of 192 |
| [E4](#e4--group-size-under-a-fixed-sampling-budget) | How does group size affect the reward signal? | Uniform groups fall from 51.2% at G=4 to 20.3% at G=16 |
| [E5](#e5--offline-sampling-strategies) | Can past rewards pick more useful questions? | 39.84 mixed questions versus 31.27, but it skips all 49 questions with no earlier success |
| [E6](#e6--does-sampling-improve-online-grpo) | Does better sampling improve online GRPO? | 41 mixed groups versus 33, but 85 versus 84 of 192 |
| [E7-E9](#e7-e9--cold-start-extended-grpo-and-kl) | What do a longer run and a KL penalty change? | 93 of 192 after 64 updates (p = .248), and no established KL benefit |
| [E10](#e10--does-the-grpo-gain-replicate) | Does the 64-update GRPO gain hold up in new runs? | Replicated: +6.09 points on 2,048 fresh questions, 95% interval +4.56 to +7.62, with 11% longer answers |
| [Official test](#official-gsm8k-test-split) | Does the gain hold on the official test split? | Replicated: +6.34 points on 1,319 questions, 95% interval +4.12 to +8.55, with 9% longer answers |
| [E11](gsm8k/E11_ANALYSIS.md) | Why are answers longer after GRPO? | Qwen3.5-0.8B, exploratory analysis of the E10 answers: +11.1 tokens (11.2%), 95% interval +6.7 to +15.5. Mostly extra calculation steps, not repetition. No length or repetition penalty |
| [E12](calculator/E12_RESULTS.md) | What do a calculator, supervised traces and GRPO each add? | Qwen3.5-0.8B on generated word problems: GRPO improves on the traces, +13.6 points on hard tasks, 95% interval +0.5 to +26.6. Not clearly more than 64 further supervised updates: +3.1 points, -16.4 to +22.6 |
| [E13](sql-generated/E13_RESULTS.md) | Is online GRPO better than learning only from correct samples? | Qwen3.5-2B at a shared rate of 3e-5: inconclusive, +1.5 points on new SQL structures, 95% interval -3.3 to +6.2 |
| [E14](sql-generated/E14_RESULTS.md) | More query structures, or more examples of the same ones? | Qwen3.5-0.8B: structures help more, +14.4 points on unseen SQL structures, 95% interval +7.5 to +21.3 |
| [Main SQL experiment](sql-spider/SQL_MAIN_RESULTS.md) | Does GRPO with a real database tool add more than supervised training on the same questions? | Qwen3.5-2B-Base on public Spider data: inconclusive, -2.6 points on Spider dev, 95% interval -5.8 to +0.7, with about five times the T4 time |

## First runs side by side

One training run per method, all on Qwen3.5-0.8B. The sections below describe each run.

![Correct answers out of 192: original 66, SFT-3000 86, SFT-7217 86, DPO 86, GRPO with 8 updates 83, GRPO with 64 updates 93](../reports/results_summary.svg)

| Model | Primary slice (192) | Secondary slice (64) | Gains / losses vs SFT-3000 (192) | Exact paired p | Tokens generated (192) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 66 (34.4%) | 25 | 21 / 41 | .015 | 29,654 |
| **SFT, 3,000 examples** | **86 (44.8%)** | 32 | reference | | 20,199 |
| SFT, 7,217 examples | 86 (44.8%) | 29 | 18 / 18 | 1.0 | 20,367 |
| SFT-3000, then DPO on 65 pairs | 86 (44.8%) | 32 | 9 / 9 | 1.0 | 19,736 |
| SFT-3000, then GRPO, 8 updates | 83 (43.2%) | 28 | 6 / 9 | .607 | 21,422 |
| SFT-3000, then GRPO, 64 updates | 93 (48.4%) | 33 | 17 / 10 | .248 | 23,572 |

Scores count exactly correct final answers with greedy decoding. Gains are questions a model solves and SFT-3000 misses. The p-values are exact McNemar tests, not adjusted for multiple comparisons.

A short SFT run gave the clearest gain here: 41 questions gained and 21 lost against the original model. The 93 from GRPO (E8) was one training run, was not statistically significant, and used 16.7% more generated tokens. That is why [E10](#e10--does-the-grpo-gain-replicate) repeated it.

- Both slices were reused many times, and the methods saw different amounts of data and compute. The table does not rank the algorithms.
- A correct final number does not show that the reasoning is correct.
- Scores from the A10 and the laptop are not mixed. SFT-3000 scored 86 of 192 on the laptop and 85 on the A10.

## GSM8K development baseline

After following the [install steps](../README.md#install), run these commands from the repository root.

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

The RTX 5060 Laptop GPU completed 361 updates on 672,712 target tokens in 26 min 10 s, excluding setup and evaluation. Peak PyTorch allocation was 3.03 GiB. The adapter trained 5,411,328 parameters. [Aggregate results and hashes](../reports/sft_results.json) record each checkpoint. Gains and losses compare strict correctness on the same questions against E0.3.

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

Against the original model, SFT-3000 gained 41 and lost 21 correct answers. SFT-7217 gained 39 and lost 19. The corresponding exploratory p-values are 0.015 and 0.012, unadjusted for multiple comparisons. Allowing a trailing period left all three scores unchanged. See [validation results and hashes](../reports/validation_results.json). Keep these development results separate from the earlier checkpoint selection scores.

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

## E2 · Offline preference optimization

The DPO pilot starts from SFT-3000. The next 128 questions in the fixed training order (positions 3,001–3,128) were unseen by this checkpoint. SFT-7217 saw these questions later in the original sweep and supplies no labels or weights to DPO. The development questions are excluded. For a future GRPO comparison, preserve the full candidate pool and distinguish it from the subset eligible for DPO.

### From rollouts to preferences

Sample four responses per question using v3, native thinking off, seed 42, temperature 0.8, top-p 0.95, top-k disabled and a 256-token generation cap. Require an end-of-turn token and a parseable final line on both sides of a preference pair. Label by exact numeric agreement with the training answer. Select at most one pair per question, minimizing the absolute token-length gap and breaking ties by sampling order. This reduces a potential length cue but cannot eliminate length bias. A correct final number does not certify the intermediate reasoning.

### Training objective

The policy and reference both start from the same SFT-3000 adapter. Cache the reference log probabilities on every pair before the first optimizer update. Sum log probabilities over the sampled completion tokens including EOS, masking prompt and padding positions. For each answer let `r = log p_policy - log p_reference`. Minimize `-log sigmoid(0.1 × (r_chosen - r_rejected))` over one pass of the preference pairs. Update the existing LoRA parameters with AdamW, learning rate 0.00001, no weight decay, gradient clipping at 1 and up to four pairs per update. The saved adapter can be loaded directly on the frozen base.

Run after E1 and its validation. Each stage expects a fresh output directory. The two development slices reuse the prior E0.3 settings and SFT-3000 predictions. Neither slice is an untouched test set.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe src/preference_data.py
.\.venv\Scripts\python.exe gsm8k/train_dpo.py
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --adapter results/dpo/adapter --batch-size 32 --prompt-version v3 --max-new-tokens 384 --limit 64 --output results/dpo/eval64
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --adapter results/dpo/adapter --batch-size 32 --prompt-version v3 --max-new-tokens 384 --offset 64 --limit 192 --output results/dpo/eval192
.\.venv\Scripts\python.exe gsm8k/report_dpo.py --output results/dpo/report.json
```

### Preference coverage

| Outcome across four samples | Questions |
| --- | ---: |
| At least one valid correct and one valid wrong answer | 65 |
| All four valid and wrong | 45 |
| All four valid and correct | 13 |
| Only wrong answers among valid responses, with invalid or capped responses | 4 |
| Only correct answers among valid responses, with invalid or capped responses | 1 |

Sampling produced 173 correct, 328 wrong, seven capped and four malformed completions. The 65 eligible questions cover 50.8% of the pool. Chosen responses averaged 88.15 tokens and rejected responses 88.08, including EOS. The mean absolute within-pair gap was 13.8 tokens. Chosen responses were longer in 32 pairs, shorter in 31 and equal in two.

The 17 optimizer updates moved 62 of 65 training margins above zero relative to the SFT reference. Mean training loss on these same pairs fell from log(2) to 0.582. Sampling took 460 seconds, while reference scoring, training and rescoring took about 57 seconds. These timings exclude model loading. Training fit alone cannot establish improved problem solving.

### DPO results

| Development IDs | SFT-3000 correct | DPO correct | Gains / losses | SFT → DPO capped |
| --- | ---: | ---: | ---: | ---: |
| 001–064 | 32/64 (50.0%) | 32/64 (50.0%) | 3 / 3 | 3 → 3 |
| 065–256 | 86/192 (44.8%) | 86/192 (44.8%) | 9 / 9 | 9 → 6 |

The DPO pilot showed no net accuracy gain on either development slice. Both paired comparisons have equal numbers of gains and losses. On IDs 065–256 the number of valid final lines increased from 183 to 186. These results describe one seed, 65 pairs and 17 updates. They do not establish equivalence or isolate the effects of sampling, data volume or DPO hyperparameters. See the [aggregate report](../reports/dpo_results.json) for paired counts, training settings and weight hashes.

## E3 · Online group relative policy optimization

Start from the same SFT-3000 adapter as DPO. Use the same 128 training questions in the same order, with v3, thinking disabled, four samples per question, temperature 0.8 and a 256-token cap per response. Each step samples fresh completions from the current policy on 16 questions. A response earns 1 only if it ends with EOS and passes the strict numeric check. All other outcomes earn 0, including malformed and capped responses.

### What a GRPO update measures

Subtract the mean reward within each question and divide by the sample standard deviation plus 0.0001. Uniform groups contribute zero policy gradient. All 64 responses count in the update denominator. Average the surrogate across each response's completion tokens including EOS, then average across responses. Log probabilities use temperature 0.8. With one update per fresh batch the old log probability is the detached current value. The ratio starts at one, so clipping is inactive. The centered scalar objective can be zero while its gradient is nonzero.

Update the existing LoRA weights with AdamW, learning rate 0.00001, zero weight decay and gradient norm clipping at 1. The frozen SFT-3000 reference shares the base model through a second adapter. Report full-vocabulary entropy and forward KL from policy to reference in nats, weighted by generated token count. Both are computed before each update on that batch's sampled prefixes. KL is diagnostic only (beta = 0). These measurements do not estimate the final checkpoint's KL on a fixed dataset.

### Reproduction

Run after E2. Training writes per-batch tokens, outcomes, metrics and a separate adapter under `results/grpo`. The report checks the rollout hashes, decodes and re-scores the samples, verifies candidate question order against E2, and compares all three checkpoints on each development slice.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe src/train_grpo.py
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --adapter results/grpo/adapter --batch-size 32 --prompt-version v3 --max-new-tokens 384 --limit 64 --output results/grpo/eval64
.\.venv\Scripts\python.exe src/evaluate_gsm8k.py --adapter results/grpo/adapter --batch-size 32 --prompt-version v3 --max-new-tokens 384 --offset 64 --limit 192 --output results/grpo/eval192
.\.venv\Scripts\python.exe gsm8k/report_grpo.py --output results/grpo/report.json
```

### Comparison limits

GRPO samples from the full temperature-scaled distribution to match the probability used for training. DPO used top-p 0.95. GRPO updates online after each batch, while DPO sampled all candidates before training. DPO discarded invalid responses and trained on one length-matched pair per eligible question. GRPO includes invalid responses as zero-reward samples. Equal candidate counts do not imply equal effective data, update counts or compute. Both development slices have been used before.

### Online training results

The eight updates generated 50,138 tokens across 512 completions (97.9 tokens per completion). Of those completions, 147 were correct, 355 were numerically wrong, seven hit the cap and three had invalid formatting. Mean reward was 0.287. Mean token entropy was 0.432 nats and mean forward KL was 0.000854 nats. Rollout generation took 484 seconds and updates including diagnostics took 147 seconds. Peak PyTorch allocation was 4.77 GiB on the RTX 5060 Laptop GPU.

| Correct responses out of four | Questions | Nonzero advantages |
| ---: | ---: | --- |
| 0 | 53 | No |
| 1 | 31 | Yes |
| 2 | 25 | Yes |
| 3 | 10 | Yes |
| 4 | 9 | No |

Of 128 questions, 62 (48.4%) produced uniform rewards. Only 47 questions were shared between the 66 mixed GRPO groups and 65 DPO pairs. Comparing these runs measures two end-to-end recipes. The overlap is too limited to attribute a difference solely to the learning objective.

### Development results

| Model | IDs 001–064 | IDs 065–256 | Capped on IDs 065–256 |
| --- | ---: | ---: | ---: |
| SFT-3000 | 32/64 (50.0%) | 86/192 (44.8%) | 9 |
| SFT-3000 → DPO | 32/64 (50.0%) | 86/192 (44.8%) | 6 |
| SFT-3000 → GRPO | 28/64 (43.8%) | 83/192 (43.2%) | 12 |

On the 192-question slice, GRPO gained six correct answers and lost nine against SFT-3000 (two-sided exact McNemar p = 0.607). Against DPO it gained five and lost eight (p = 0.581). On the first 64 questions, it gained zero and lost four against SFT-3000. These exploratory comparisons show no measured gain for this single eight-update run. They cannot establish that GRPO is generally worse. The [aggregate report](../reports/grpo_results.json) includes per-step diagnostics, training configuration, hashes and paired outcomes. The official GSM8K test split remains unused.

## E4 · Group size under a fixed sampling budget

How much of the rollout budget can provide a relative reward signal? A **mixed group** contains at least one reward of each kind. With binary rewards and no KL penalty, a uniform group contributes zero policy gradient. A mixed group gives nonzero advantages, without guaranteeing that an update improves accuracy.

### Existing online samples

E3 used four responses on each of 128 questions as the policy changed. Of 128 groups, 62 were uniform (48.44%). Enumerating all six unordered pairs per question gives an expected G=2 uniform rate of 70.96%. These overlapping pairs are dependent. Four observations per question cannot support an empirical G=8 or G=16 comparison.

### Frozen-policy experiment

Freeze SFT-3000 and generate 16 fresh responses on each of the same 128 training questions. Keep the E3 prompt, reward, temperature, full sampling distribution and 256-token cap. Batch four questions at a time for 64 concurrent responses. No optimizer steps run during collection. E3 and E4 have different policy schedules and sampling layouts, so compare group sizes within E4.

For each G in 2, 4, 8 and 16, split each question's responses into consecutive, non-overlapping groups in generation order. Each setting uses every response exactly once and has the same total generated tokens. Count both mixed groups and the share of generated tokens in them. Multiple groups can refer to the same question. Counting distinct questions with at least one mixed group makes this reuse visible.

The report also averages over all possible orderings without generating more samples. Given k correct responses among n on one question, the probability that a random group drawn without replacement is uniform is

$$
P_{0}(G\mid k,n)=\frac{\binom{k}{G}+\binom{n-k}{G}}{\binom{n}{G}}.
$$

Average this probability over questions. For a separate budget of 256 completions and one group per distinct question, the expected count of mixed questions is `(256 / G) × (1 − mean uniform probability)` when sampling questions uniformly. This is an estimate from the existing pool. The report compares it with the naive common-success-probability model and uses 5,000 paired question-level bootstrap resamples for differences in expected uniform rates relative to G=4. Intervals describe question variation conditional on this pool and checkpoint.

Run after the SFT sweep. The report uses the checked-in E3 aggregate for the historical comparison. E4 sampling requires the original SFT training manifest, local model and SFT-3000 adapter.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe gsm8k/sample_groups.py
.\.venv\Scripts\python.exe gsm8k/report_groups.py --output results/group-size/report.json
```

### E4 results

The local GPU generated 202,063 tokens in 28 min 1 s, excluding setup, with 4.68 GiB peak PyTorch allocation. Of 2,048 responses, 606 were correct, 1,403 were numerically wrong, 32 hit the cap and seven failed the format check. The [aggregate report](../reports/group_size_results.json) contains the full reward histogram, sampling settings, checksums and paired intervals.

| G | Mixed / total groups | Uniform, observed | Uniform, random grouping expectation | Tokens in mixed groups | Distinct questions with mixed rewards |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 260 / 1,024 | 74.6% | 73.0% | 23.6% | 100 |
| 4 | 250 / 512 | 51.2% | 51.0% | 46.3% | 102 |
| 8 | 168 / 256 | 34.4% | 33.7% | 62.7% | 102 |
| 16 | 102 / 128 | 20.3% | 20.3% | 77.0% | 102 |

Larger groups placed more tokens in mixed groups but produced fewer separate comparisons. Relative to G=4, the expected uniform rate fell by 17.3 percentage points at G=8 (paired 95% bootstrap interval for the reduction, 15.3–19.3 points). With a separate 256-completion budget and one group per distinct question, the estimated counts of mixed questions are 34.6, 31.4, 21.2 and 12.8 for G=2, 4, 8 and 16 respectively. This second calculation lets smaller groups spend their budget on more questions.

Assuming a common success probability of 606/2,048 gives a theoretical G=16 uniform rate of only 0.36% under independent sampling. In the observed pool, 23 questions had no correct responses and three had only correct responses. A single pooled probability misses this variation across questions. The experiment measures reward coverage at a fixed policy. It does not rank downstream accuracy, GPU throughput at each G or convergence after training.

## E5 · Offline sampling strategies

How many distinct training questions yield at least one correct and one unsuccessful response under a 256-completion cap? Each of 2,000 paired replays draws a random question order and shuffles the 16 E4 responses within each question. All policies see the same shuffled pool in each replay. They visit each question at most once. Discarded responses, incomplete attempts at expansion and capped generations all count toward cost. Token totals count generated tokens including EOS when present.

- **Fixed** draws G responses per question in random order.
- **Adaptive** starts at two and expands the same group to 4, 8 and 16 only while rewards are uniform. It stops on the first mixed group. If the next increment cannot fit, it moves to another question.
- **Dynamic refill** uses G=4, discards uniform groups and draws new questions until 32 mixed groups or budget exhaustion. The target equals the number of groups available in 128 initial completions at G=4. Discarded samples still cost tokens.
- **History** ranks questions by how close their E2 success count was to two out of four. Random order breaks ties. It uses no E4 rewards to select questions. E2 used the same SFT checkpoint with top-p 0.95 versus 1.0 in E4. The historical data cost 512 completions (47,934 tokens), excluded from the per-replay budget. These numbers describe reuse of existing history.
- **History + exploration** reserves 16 of 64 slots uniformly before ranking the other questions. This exploratory variant was added after observing the history-only selection bias.

### E5 results

| Policy | Mean completions | Mean mixed questions | Mixed per 10k generated tokens | Tokens in mixed groups | Reached 32 mixed | Previously zero among attempted questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed G=2 | 256 | 34.49 | 13.65 | 25.7% | 74.8% | 38.3% |
| Fixed G=4 | 256 | 31.27 | 12.38 | 46.4% | 48.2% | 38.3% |
| Fixed G=8 | 256 | 21.16 | 8.39 | 63.3% | 0.0% | 38.4% |
| Adaptive 2→16 | 256 | 24.89 | 9.44 | 56.0% | 7.8% | 38.5% |
| Dynamic refill G=4 | 246.89 | 30.21 | 12.40 | 46.5% | 48.2% | 38.3% |
| History G=4 | 256 | 39.84 | 16.65 | 59.6% | 99.5% | 0.0% |
| History + exploration G=4 | 256 | 38.15 | 15.72 | 57.0% | 98.2% | 9.6% |

**Coverage versus efficiency.** Adaptive expansion spent more responses on each question, averaging 32.20 attempted questions versus 64 for fixed G=4. Dynamic refill has the same chance of reaching 32 as fixed G=4 because both inspect the same groups until the target. Its savings come from stopping early. In a separate run allowing up to 512 completions, refill reached 32 in all 2,000 replays and cost 260.79 completions on average.

**Selection bias.** History-only ranking gained 8.57 mixed questions over fixed G=4. The central 95% of paired differences ranged from +1 to +15. The exploratory variant gained 6.88 (range 0 to +13). Of 49 questions with no success in E2, 33 yielded at least one success in E4. Even with exploration, these questions account for just 4.8% of retained mixed groups, versus 23.4% with fixed G=4.

These are randomization ranges conditional on one frozen rollout pool. They do not quantify uncertainty across models or training runs. No weights were updated, no new completions generated and no development or official test questions scored in E5. The results cannot establish a downstream accuracy or wall-clock advantage.

Run after E2 and E4 with their original local artifacts. The [aggregate report](../reports/sampling_results.json) includes both input hashes, paired comparisons, token costs and the analytic fixed-size expectations.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe gsm8k/replay_sampling.py --output results/group-size/replay.json
```

## E6 · Does sampling improve online GRPO?

E5 measured coverage under a frozen policy. E6 trains three fresh SFT-3000 copies to check whether more mixed groups translate into more correct answers. Each run selects 64 of the same 128 training questions before training, samples four fresh answers per question and performs four online GRPO updates. Each step uses 16 questions. The runs share seed 42, learning rate 0.00001, temperature 0.8, top-p 1, a 256-token generation cap, zero KL penalty and E3's binary reward. The budget fixes the number of completions and optimizer updates. Token counts and elapsed time can differ.

**Selection.** The random arm takes a uniform sample. The history arm prioritizes questions with two successes among four E2 samples, breaking ties randomly. The exploration arm reserves 16 random slots and ranks the remaining candidates for 48 slots. A second shared permutation determines training order after selection. The history and exploration sets overlap on 59 questions. Neither selection nor training uses E4 responses. History is reused from E2, so the costs below exclude its 512 completions.

### Training signals

| Selection | Mixed groups / 64 | Generated tokens | Mixed per 10k tokens | Previously zero, selected / mixed | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 33 | 25,474 | 12.95 | 26 / 8 | 280 |
| History | 35 | 23,517 | 14.88 | 0 / 0 | 273 |
| History + 25% exploration | 41 | 23,904 | 17.15 | 5 / 2 | 294 |

Previously zero refers to questions with zero correct responses in E2. Mixed means at least one success and one failure in the new group. The three arms sample different questions, so their mean training rewards cannot establish which policy solves more problems. Each elapsed time includes generation and optimization and excludes model setup and evaluation.

### E6 results

| Model | Primary development IDs 065–256 | Secondary IDs 001–064 | Primary capped |
| --- | ---: | ---: | ---: |
| SFT-3000 | 86/192 (44.8%) | 32/64 (50.0%) | 9 |
| Random | 84/192 (43.8%) | 31/64 (48.4%) | 10 |
| History | 84/192 (43.8%) | 30/64 (46.9%) | 12 |
| History + 25% exploration | 85/192 (44.3%) | 28/64 (43.8%) | 7 |

Relative to random selection, exploration produced eight more mixed groups and 32.4% more mixed groups per 10,000 generated tokens. On the primary slice it gained six correct answers and lost five (two-sided exact McNemar p = 1.0). Two gains came from previously invalid final lines. History alone gained eight and lost eight. On the secondary slice, exploration gained two and lost five against random. No arm exceeded SFT-3000 on either slice.

The [aggregate report](../reports/e6_results.json) records one seed and four updates per arm. The observed coverage advantage did not translate into a consistent accuracy gain. The two development slices were used in earlier experiments. The official test split remains unused. Selection, rollout randomness and changing policies can all affect the observed training signals.

### Reproduce E6

Use the original E2 sampling artifacts, SFT-3000 adapter, training manifest and prior SFT development predictions. The runner creates a fresh directory, records the selection plan before training, then runs each training and evaluation job in a separate process. The report recomputes the plan and verifies rollout checksums, token-level decoding, rewards, optimizer steps, adapter identities, evaluation settings and paired scores.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe gsm8k/run_e6.py
.\.venv\Scripts\python.exe gsm8k/report_e6.py --output results/e6/report.json
```

## E7-E9 | Cold start, extended GRPO and KL

The [morning report](gsm8k/OVERNIGHT.md) links [aggregate results](../reports/night_results.json) and [learning curves](../reports/night_curves.svg). All measurements use train-derived development data.

| Question | Observation |
|---|---|
| E7. Does SFT create a relative reward signal? | The original model produced 29 mixed groups out of 64. SFT-3000 produced 33, even as sampled reward rose from 20.3% to 34.4%. |
| E8. What changes after 64 updates? | Strict scores at 8, 16, 32 and 64 updates were 88, 85, 83 and 93 out of 192. The final comparison with SFT-3000 (86) had 17 gains and 10 losses, exact McNemar p = .248. |
| E9. Does KL help at 16 updates? | Positive coefficients scored 87-88 versus 85 for beta zero. A supplemental same-seed zero-penalty repeat also scored 88. These differences do not establish a KL benefit. |

### What changed at step 64?

The rows follow SFT-3000 predictions into E8, on the 192 primary questions. They come from raw predictions that stay local. To rebuild them, match the six batch files in each of `results/validation/3000` and `results/overnight/20261218T0610Z/control/eval192-64-1` by question SHA-256. Classify strict correctness first, then a parsed wrong answer, then missing predictions by cap status.

| SFT outcome | E8 correct | E8 valid wrong | E8 capped invalid | E8 other invalid | Total |
|---|---:|---:|---:|---:|---:|
| Correct | 76 | 9 | 1 | 0 | 86 |
| Valid wrong | 17 | 71 | 9 | 0 | 97 |
| Capped invalid | 0 | 3 | 5 | 1 | 9 |
| Total | 93 | 83 | 15 | 1 | 192 |

All 17 gains came from valid wrong answers. Only one of ten losses hit the cap. Fixing formatting alone would leave nine regressions unexplained.

Generated tokens rose from 20,199 to 23,572 (+16.7%) at the same 384-token cap. That is 4.26 and 3.95 correct answers per 1,000 generated tokens, so the higher score came with lower token efficiency.

### Reproduce the overnight run

Use the [Windows environment](../README.md#install) with the pinned local model, train file, E1 adapters, v3 manifest and both SFT-3000 greedy baselines. The supervisor restricts execution to GPU 0 on an RTX 5060 Laptop. Start in a fresh run directory. The same command resumes interrupted work within its original eight-hour window. Check for surviving workers before resuming. The last 30 minutes are reserved for verification. Source or input changes invalidate the frozen plan.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$python = '.\.venv\Scripts\python.exe'
$run = 'results/overnight/my-reproduction'
& $python -m unittest -q
Copy-Item reports/sft_results.json .   # night_worker.py reads it from the current folder. Delete the copy afterwards.
& $python gsm8k/run_night.py $run
# Supplemental same-seed repeat after a complete queue, within the same deadline.
& $python gsm8k/repeat_control.py $run
& $python gsm8k/audit_states.py $run control 64
foreach ($arm in 'kl01','kl04','kl001') { & $python gsm8k/audit_states.py $run $arm 16 }
& $python gsm8k/audit_states.py "$run/repeat" control 16
& $python gsm8k/report_night.py $run "$run/aggregate.json"
& $python gsm8k/plot_night.py "$run/aggregate.json" "$run/curves.svg"
```

The audit and plot commands above assume all arms and the repeat completed. To re-audit the recorded run alone, use `results/overnight/20261218T0610Z` and start at the audit commands. The JSON writer requires a new output file. See `results/overnight/latest.json` for the last run directory and its `status.json`, `events.jsonl` and `summary.json` for job evidence. Keep local states and raw generations under ignored `results/`.

## E10 · Does the GRPO gain replicate?

E8 took SFT-3000 from 86 to 93 of 192 in one training run (p = .248). E10 repeated the recipe with five new training seeds and scored step 64 on 2,048 questions that no compared model had used. The [plan](gsm8k/E10_PLAN.md) fixed the seeds, questions and decision rule before any run. The aggregate results are in [e10_results.json](../reports/e10_results.json).

### Primary result

**Verdict: replicated.** The mean change in accuracy is +6.09 percentage points, 95% interval +4.56 to +7.62. The rule asked for an interval entirely above zero.

| Model | Correct (of 2,048) | Change | Gains / losses | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT-3000 | 928 (45.3%) | reference | | 1,977 | 69 | 99.1 | 4.57 |
| GRPO, seed 43 | 1,056 (51.6%) | +6.25 | 256 / 128 | 1,986 | 61 | 110.0 | 4.69 |
| GRPO, seed 44 | 1,063 (51.9%) | +6.59 | 240 / 105 | 1,993 | 52 | 106.3 | 4.88 |
| GRPO, seed 45 | 1,048 (51.2%) | +5.86 | 234 / 114 | 1,981 | 66 | 109.2 | 4.69 |
| GRPO, seed 46 | 1,039 (50.7%) | +5.42 | 238 / 127 | 1,953 | 94 | 116.0 | 4.38 |
| GRPO, seed 47 | 1,058 (51.7%) | +6.35 | 257 / 127 | 1,965 | 82 | 109.5 | 4.72 |
| **Mean of five runs** | **1,052.8 (51.4%)** | **+6.09** | | 1,975.6 | 71.0 | 110.2 | 4.67 |

Change is in percentage points. The mean row divides total correct answers by total tokens. The standard error is 0.75 points from questions and 0.21 points from training seeds. The five changes have a standard deviation of 0.46 points.

**Longer answers.** Every run generated more tokens than SFT-3000, by 7% to 17% and 11% on average. Seeds 46 and 47 had more capped answers and fewer valid final lines than SFT-3000. Seeds 43, 44 and 45 had fewer capped answers and more valid lines. Seed 46 solved fewer questions per token than SFT-3000. The mean number of valid final lines is almost unchanged (1,975.6 against 1,977), so more valid lines do not explain the net gain. Correct answers per token were slightly higher on average.

### Secondary sets

These are the old development questions. They are descriptive and cannot change the verdict.

| Set | SFT-3000 | Seeds 43 / 44 / 45 / 46 / 47 | Mean change (95% interval) | Valid, SFT / mean GRPO | Capped, SFT / mean GRPO | Mean tokens, SFT / GRPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 questions | 85 | 96 / 87 / 90 / 94 / 92 | +3.54 (-1.37 to +8.46) | 181 / 181.6 | 11 / 9.4 | 109.3 / 117.4 |
| 64 questions | 27 | 32 / 32 / 32 / 30 / 30 | +6.56 (-1.04 to +14.16) | 61 / 59.6 | 3 / 3.6 | 102.2 / 121.0 |

Both intervals include zero, so neither old set would have settled the question. SFT-3000 scored 86 and 32 on the laptop, against 85 and 27 here with the same weights. The plan expected such differences and scores the reference again on the A10 for that reason.

### Training, time and cost

| Seed | Sampled tokens | Mixed groups (of 1,024) | Mean reward | Final KL to SFT-3000 | Training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 | 429,054 | 499 | 0.363 | 0.0094 | 31 min |
| 44 | 423,549 | 507 | 0.359 | 0.0098 | 31 min |
| 45 | 426,183 | 526 | 0.355 | 0.0077 | 31 min |
| 46 | 447,291 | 521 | 0.349 | 0.0081 | 31 min |
| 47 | 412,313 | 507 | 0.352 | 0.0091 | 31 min |

Peak allocated memory was 5.2 GB in training and 5.5 GB in scoring. The six jobs used 4.1 hours of A10 job time and took 2 h 21 min with two jobs at once. The run cost $4.78, against an estimate of about $5 and an approved ceiling of $13.72. The earlier smoke run and data preparation cost $0.10.

### Checks and deviations

- **No early looks.** Only job states and timings were read until all six jobs had finished. All six finished on the first attempt, without a restart after a failure.
- **Independent check.** Separate code that imports nothing from this repository rescored every answer from the raw text. It found no score differences and the same estimate, interval and verdict. It also confirmed the question lists, their order, the seeds and the adapter hashes.
- **The seeds, questions, recipe and decision rule did not change.** The job time and cost limits were lowered after the smoke run and before this run, as the [plan](gsm8k/E10_PLAN.md#spending-limits) records.
- **Seed 46 made 63 weight updates, not 64.** At step 44 all 16 groups had four equal rewards, so there was no gradient. The E8 code skips the weight update in that case. `updates` in the result file counts steps.
- **Predictions changed more than the plan assumed.** Each run changed the outcome of 17% to 19% of questions, against 14% in the power simulation. Two runs disagreed on 14% to 16%, against 12%. This makes the simulated detection rates somewhat too optimistic. The interval uses the measured variation, so it is not affected.

### Limits

The verdict covers this recipe and this one SFT-3000 checkpoint. All questions come from the GSM8K train file, and the base model may have seen them during pretraining. The official test split stays unread. The original model was not scored on the fresh questions, so E10 does not measure the SFT gain. The five new adapters are not published.

The [plan](gsm8k/E10_PLAN.md#full-run) has the commands. The run needs the original SFT-3000 adapter and a paid Modal account. The report step needs the raw predictions, which stay local:

```powershell
.\.venv\Scripts\python.exe src/e10_report.py results/e10-1 --output reports/e10_results.json
```

## Official GSM8K test split

This evaluation asked whether the five E10 models still beat SFT-3000 on the official test questions. The [plan](gsm8k/OFFICIAL_TEST_PLAN.md) fixed the models, data, scoring and decision rule before anyone opened the test file. It ran once, on 21 December 2026, with no new training. The aggregate results are in [official_test_results.json](../reports/official_test_results.json).

### Results

**Verdict: replicated.** The mean change is +6.34 percentage points, 95% interval +4.12 to +8.55.

| Model | Correct (of 1,319) | Change | Gains / losses | Lenient score | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 426 (32.3%) | -11.52 | 139 / 291 | 446 | 1,063 | 220 | 146.8 | 2.20 |
| SFT-3000 | 578 (43.8%) | reference |  | 579 | 1,263 | 51 | 101.4 | 4.32 |
| GRPO, seed 43 | 657 (49.8%) | +5.99 | 166 / 87 | 658 | 1,278 | 40 | 111.5 | 4.47 |
| GRPO, seed 44 | 689 (52.2%) | +8.42 | 181 / 70 | 689 | 1,283 | 34 | 108.0 | 4.84 |
| GRPO, seed 45 | 647 (49.1%) | +5.23 | 151 / 82 | 647 | 1,280 | 36 | 109.0 | 4.50 |
| GRPO, seed 46 | 652 (49.4%) | +5.61 | 165 / 91 | 653 | 1,271 | 47 | 114.2 | 4.33 |
| GRPO, seed 47 | 663 (50.3%) | +6.44 | 162 / 77 | 666 | 1,264 | 51 | 109.2 | 4.60 |
| **Mean of the five E10 runs** | **661.6 (50.2%)** | **+6.34** | | 662.6 | 1,275.2 | 41.6 | 110.4 | 4.54 |
| Published GRPO adapter (E8, seed 42) | 641 (48.6%) | +4.78 | 147 / 84 | 643 | 1,276 | 38 | 107.5 | 4.52 |

Change is in percentage points against SFT-3000. The lenient score accepts the last number anywhere in the answer. The mean row divides total correct answers by total tokens. The published adapter is descriptive and is not in the mean.

| Comparison | Strict change (interval) | Reading | Lenient change (95% interval, descriptive) |
| --- | ---: | --- | ---: |
| **Primary:** mean of five GRPO runs minus SFT-3000 | **+6.34** (95%: +4.12 to +8.55) | Replicated | +6.34 (+4.13 to +8.55) |
| Secondary: SFT-3000 minus original | +11.52 (97.5%: +8.07 to +14.98) | Higher | +10.08 (+7.04 to +13.13) |
| Secondary: mean of five GRPO runs minus original | +17.86 (97.5%: +14.51 to +21.22) | Higher | +16.42 (+13.49 to +19.35) |

The interval for one comparison decides the verdict. The two secondary intervals are 97.5% each, a Bonferroni correction. The interval for SFT-3000 against the original covers questions only, because SFT was trained once. Everything else is descriptive.

**Close to E10, with more spread between runs.** The gain is +6.34 points here and +6.09 in E10. The five changes range from +5.23 to +8.42, with a standard deviation of 1.25 points against 0.46 in E10. That makes the interval ±2.2 points wide instead of the expected ±1.9.

**Format.** The GRPO gain is +6.34 points under both scores, so it does not come from cleaner final lines. The SFT gain falls from 11.52 to 10.08 points under the lenient score, so a small part of it is format.

**Length.** GRPO answers were 7% to 13% longer than SFT-3000 answers, 9% on average. All five runs still solved slightly more questions per token. The original model wrote the longest answers and hit the cap on 220 questions. A longer cap could raise its score and narrow the SFT gain. This was not tested.

### Overlap with the train file

No test question matches a train question exactly. Two closely reword a train question that these models trained on (word-trigram similarity of at least 0.5, ignoring numbers). SFT-3000 solved both, and each GRPO model solved one. All rows count in the scores. Without these two rows the primary change is +6.42 points.

### Checks

- **Data.** The file matched its pinned Git blob hash. It has 1,319 rows, all different, and every reference answer was readable.
- **No early looks.** Jobs stored answers without scores. One report scored all eight models after the last one finished. Nobody has read the test questions or the model answers.
- **Independent check.** Separate code that imports nothing from this repository recomputed every count, interval and McNemar test and the verdict from the per-question flags. It found no differences beyond rounding. It did not rescore the answer texts, because they stay on the private cloud volume.
- **Time and cost.** The run took 33 minutes with two A10 jobs at once, 1.06 hours of job time in total. All eight models finished on the first attempt. It cost $1.26, with a $4.80 approved ceiling. The two rehearsals cost $0.34 together.

### Deviations

The machine-readable plan did not change. Its hash is the same in both rehearsals and the final run. Four things did not go as first planned, all before the test file was opened:

1. **Two rehearsals instead of one.** Both used 128 old training questions. All 1,024 answers were identical between them, and the SFT-3000 answers were identical to those of the E10 smoke run.
2. **Packaging bug.** In the first rehearsal all models finished, but the report could not start because the container lacked four Python files. The fix added the files and a test.
3. **Rounding bug.** In the second rehearsal the report finished, but the local check rejected it because Linux and Windows rounded two values differently, by less than 1e-16. The check now allows rounding differences. The code that generates, scores and writes the report did not change.
4. **Launch command.** The first documented command ran in an environment without PyTorch and could not start. The plan now has the command that was used.

### Limits

- The base model may have seen GSM8K test questions during pretraining. This could raise every score, and the overlap check cannot detect it.
- The scores use one prompt, a strict final line, a 384-token cap and greedy decoding without worked examples. They are not directly comparable with published GSM8K numbers.
- The verdict covers this recipe and one SFT-3000 checkpoint. These are the E10 models, so this is a second set of questions, not a second set of training runs.
- The test split will not be used again in this project. Nothing was trained, selected or changed because of these results.

## Synthetic optimizer benchmark

This repository contains a small Windows-friendly benchmark for real optimizer steps with the text-only causal language model loaded through `AutoModelForCausalLM`. The default Hub model is `Qwen/Qwen3.5-0.8B`; a local model directory can be passed with `--model`.

Each method and requested sequence budget runs in its own Python subprocess. The run uses BF16, LoRA, gradient checkpointing, one CUDA device, synthetic in-memory examples, and TRL's actual `SFTTrainer`, `DPOTrainer`, or `GRPOTrainer`. The parent process continues after a child OOM or other failure and records the outcome in JSON.

### Run the benchmark

Download the pinned model first ([install steps](../README.md#install)). For an offline run, pass `--local-files-only`.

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

### Measured snapshot (2026-12-16)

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

The GRPO 128/G=2 and 256/G=4 completions were all clipped at `max_completion_length` (`clipped_ratio=1.0`), with no EOS-terminated completions in those runs. Their times include rollout generation within the installed TRL callback interval and are not decode-only throughput. These samples establish that these exact short runs completed; they do not establish stable limits or repeatability. The run JSONs were `results/pilot.json`, `results/group4.json`, `results/context.json`, and `results/context2048.json`. They were launched from a local model directory; the JSON did not record a resolved commit. The download command in the [install steps](../README.md#install) pins the snapshot for future runs.

Reproduce the configurations (timings may differ with GPU thermal/power state and CUDA nondeterminism):

```powershell
.\.venv\Scripts\python.exe gsm8k/benchmark.py --model .models\Qwen3.5-0.8B --local-files-only --methods sft,dpo --lengths 128,1024,2048 --steps 2 --warmup-steps 1 --seed 42 --output results\reproduce-sft-dpo.json
.\.venv\Scripts\python.exe gsm8k/benchmark.py --model .models\Qwen3.5-0.8B --local-files-only --methods grpo --lengths 128 --grpo-generations 2 --batch-size 1 --steps 2 --warmup-steps 1 --seed 42 --output results\reproduce-grpo-g2.json
.\.venv\Scripts\python.exe gsm8k/benchmark.py --model .models\Qwen3.5-0.8B --local-files-only --methods grpo --lengths 256 --grpo-generations 4 --batch-size 1 --steps 2 --warmup-steps 1 --seed 42 --output results\reproduce-grpo-g4.json
```

### Interpreting benchmark results

- Throughput is derived from `TrainerCallback`'s `on_step_begin` to `on_step_end` interval. Model/tokenizer loading, dataset construction, and preprocessing are excluded. GRPO generation time is included only if the installed TRL version performs rollout generation within that interval; the JSON records this caveat.
- Training-token throughput counts non-padding masks passed to policy training. DPO counts chosen and rejected sequences. GRPO counts the prompt/completion masks in the policy batch. It is not decode-only generation throughput.
- SFT and DPO examples are synthetic. GRPO uses a deterministic position-based reward that creates within-group reward variation; it does not measure reward quality or learning quality.
- A short run is a systems probe, not a stable performance benchmark or a recommendation that a particular sequence length will fit. Results depend on the exact model revision, TRL/Transformers/PyTorch builds, GPU power and thermal state, background GPU use, and Windows driver behavior.
- Loading uses `AutoModelForCausalLM` with PyTorch SDPA by default and `use_kernels=False`, so the run does not fetch optional optimized kernels. To use eager attention, pass `--attention-implementation eager`.
- CUDA operations can remain nondeterministic despite recording and applying the seed.
