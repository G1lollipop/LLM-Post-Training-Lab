# E2 and E3 | First DPO and GRPO runs

[Experiment log](../EXPERIMENTS.md) · Before: [SFT](E0_E1_SFT.md) · Next: [sampling](E4_E6_SAMPLING.md). Statements here that the official test split is unused were true when this was written. It was [used once](OFFICIAL_TEST_RESULTS.md), after E10.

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

The DPO pilot showed no net accuracy gain on either development slice. Both paired comparisons have equal numbers of gains and losses. On IDs 065–256 the number of valid final lines increased from 183 to 186. These results describe one seed, 65 pairs and 17 updates. They do not establish equivalence or isolate the effects of sampling, data volume or DPO hyperparameters. See the [aggregate report](../../reports/dpo_results.json) for paired counts, training settings and weight hashes.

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

On the 192-question slice, GRPO gained six correct answers and lost nine against SFT-3000 (two-sided exact McNemar p = 0.607). Against DPO it gained five and lost eight (p = 0.581). On the first 64 questions, it gained zero and lost four against SFT-3000. These exploratory comparisons show no measured gain for this single eight-update run. They cannot establish that GRPO is generally worse. The [aggregate report](../../reports/grpo_results.json) includes per-step diagnostics, training configuration, hashes and paired outcomes. The official GSM8K test split remains unused.
