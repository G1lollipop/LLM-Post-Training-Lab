# E7 to E9 | Cold start, longer GRPO and a KL penalty

[Experiment log](../EXPERIMENTS.md) · Before: [sampling](E4_E6_SAMPLING.md) · Next: [E10](E10_PLAN.md), which repeated the 64-update run

Run `20261218T0610Z` on 18 December 2026. [Aggregate evidence](../../reports/night_results.json) includes all batch measurements and paired counts. Raw completions, optimizer states, model weights and logs stay under the ignored run directory.

**Main finding.** After 64 GRPO updates the model solved 93/192 development questions, up from 86 at SFT-3000. The paired difference was +3.65 percentage points with 17 gains and 10 losses (two-sided exact McNemar p = 0.248). At 32 updates it solved only 83. This single trajectory provides a reason to replicate the final checkpoint comparison. It does not establish a reliable benefit.

![Training and development curves](../../reports/night_curves.svg)

## Protocol and isolation

The pinned GSM8K training file supplied all 7,473 questions. Hash ordering with prefix `42:` reserved 256 development rows. The other 7,217 followed the original `sft:42:` ordering. The runner matched every ID against the E1 training order and v3 development manifest, verified the base shard and five adapter hashes against E1, and froze training selection before E7. The official test split remained untouched.

All arms used the local post-trained Qwen3.5-0.8B text model, BF16, SDPA, kernels disabled, v3 chat prompts and thinking off. Sampling used seed 42, batches of 16 prompts, four completions per prompt, temperature 0.8, top-p 1, top-k 0 and a cap of 256 new tokens. A reward of one required EOS and an exactly correct strict final line. Format validity counts parseable responses independently of EOS. Counts and lengths include EOS when generated and exclude padding. Entropy and KL use full-vocabulary softmax at temperature 0.8, recomputed on sampled prefixes and weighted by completion tokens.

Greedy evaluation used the existing 384-token, batch-32 v3 scorer. Primary IDs 065-256 and secondary IDs 001-064 were scored separately against stored SFT-3000 predictions. Both slices have been reused. All tests are exploratory, paired by question, two-sided and unadjusted for multiple comparisons. They quantify discordant predictions conditional on these checkpoints. They cannot estimate variation across training seeds.

## E7 | How much reward signal exists before GRPO?

Inference only on the same 64 secondary questions. Each row has 256 sampled responses. Zero, mixed and one count groups by reward composition. A uniform group yields zero relative reward gradient. Intervals are percentile estimates for the reward difference in percentage points versus the original, resampling 64 paired question groups 5,000 times with seed 42. They condition on the observed samples.

| SFT examples | Hits | Reward | Zero / mixed / one | Uniform | Valid | Capped | Tokens | Mean length | Entropy (nats) | Seconds | Paired 95% interval (pp) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 52 | 20.3% | 33 / 29 / 2 | 54.7% | 181 | 39 | 30,543 | 119.3 | .436 | 178 | reference |
| 100 | 44 | 17.2% | 38 / 24 / 2 | 62.5% | 189 | 35 | 29,009 | 113.3 | .497 | 356 | -9.4 to +3.1 |
| 500 | 76 | 29.7% | 28 / 32 / 4 | 50.0% | 247 | 8 | 25,450 | 99.4 | .501 | 286 | +0.4 to +18.4 |
| 1,000 | 71 | 27.7% | 32 / 30 / 2 | 53.1% | 249 | 6 | 23,822 | 93.1 | .492 | 280 | 0.0 to +14.8 |
| 3,000 | 88 | 34.4% | 26 / 33 / 5 | 48.4% | 244 | 11 | 26,473 | 103.4 | .456 | 290 | +6.6 to +21.5 |
| 7,217 | 90 | 35.2% | 25 / 32 / 7 | 50.0% | 253 | 2 | 24,527 | 95.8 | .449 | 324 | +7.0 to +23.0 |

Peak allocated GPU memory was 4.56-4.58 GB. Times sum in-batch work and exclude startup and checkpoint persistence throughout this report. At SFT-500 format validity reached 247/256 while reward was still below SFT-3000. From original to SFT-7217, 38 more samples earned reward but only three more questions yielded mixed groups. Some groups became uniformly successful. The original already produced mixed groups on 29/64 prompts. This probes task-specific cold start in an already post-trained model. It cannot establish how a raw base model would behave or which starting point learns fastest.

## E8 | Does a longer trajectory help?

A fresh SFT-3000 adapter and frozen SFT-3000 reference used the first 1,024 draws of `random.Random(42).sample(training_pool(rows)[3128:], 1024)`. Sampling excluded the SFT-3000 prefix and the 128 E2-E6 candidates. Each batch supplied one on-policy E3 update with sample-standardized group advantages, per-completion mean policy loss, rank-8 LoRA, AdamW at 1e-5, no weight decay, gradient norm clipping at 1 and beta zero. Microbatches contained eight responses. The 64 batches produced 64 updates and zero skipped gradients.

| Steps | Mixed / 256 | Rewarded / 1,024 | Capped | Tokens | Entropy | Forward KL |
|---|---:|---:|---:|---:|---:|---:|
| 1-16 | 132 | 339 | 20 | 99,899 | .4289 | .000975 |
| 17-32 | 142 | 359 | 29 | 103,676 | .4061 | .002872 |
| 33-48 | 127 | 379 | 27 | 102,016 | .3847 | .006435 |
| 49-64 | 126 | 379 | 23 | 103,611 | .3888 | .008912 |

Total 409,202 generated tokens in 5,244 in-step seconds (78.0 tokens/s including updates), 5.18 GB peak allocated, 527 mixed groups, 382 all-zero and 115 all-one. Pre-clip gradient norms ranged from 0.137 to 0.666. The growing KL and lower late entropy are consistent with policy drift. Question difficulty also varies across batches, so these windows cannot isolate learning.

| Step | Correct / 192 | Valid | Capped | Gains / losses vs SFT | p | Correct / 64 | Gains / losses vs SFT | p |
|---:|---:|---:|---:|:---:|---:|---:|:---:|---:|
| SFT | 86 | 183 | 9 | - | - | 32 | - | - |
| 8 | 88 | 183 | 8 | 8 / 6 | .791 | 28 | 0 / 4 | .125 |
| 16 | 85 | 185 | 7 | 12 / 13 | 1 | 30 | 1 / 3 | .625 |
| 32 | 83 | 180 | 11 | 10 / 13 | .678 | 30 | 1 / 3 | .625 |
| 64 | 93 | 176 | 15 | 17 / 10 | .248 | 33 | 5 / 4 | 1 |

None of the 17 primary gains at step 64 came from repairing a malformed SFT final line. One loss became malformed. Validity fell and truncation increased despite higher accuracy. Keep these as separate regression measures.

## E9 | Does a differentiable KL penalty constrain drift?

Each positive-beta arm restarted from SFT-3000 and reused the first 256 E8 questions in order, with 16 updates and 1,024 samples. The designated control is E8 step 16. Total tokens vary. For each sampled completion position, compute the exact categorical sum over vocabulary of `p * (log p - log q)`, with current policy p and detached frozen reference q. Add beta times the sum over positions divided by the full batch completion token count. Gradients flow through p at fixed sampled prefixes. This is a conditional distribution penalty without a gradient through prefix sampling. The E3 diagnostic remains detached. Uniform groups participate in KL even with zero advantages. A zero total gradient skips AdamW.

| Beta | Mixed | Hits | Tokens | Mean KL | Step 16 KL | Seconds | Correct / 192 | Gains / losses vs control | p | Correct / 64 | Gains / losses | p |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|---:|
| 0 | 132 | 339 | 99,899 | .000975 | .001655 | 1,326 | 85 | - | - | 30 | - | - |
| .01 | 123 | 329 | 103,453 | .001001 | .001534 | 1,371 | 88 | 12 / 9 | .664 | 30 | 3 / 3 | 1 |
| .04 | 126 | 346 | 101,854 | .000919 | .001309 | 1,378 | 88 | 12 / 9 | .664 | 29 | 3 / 4 | 1 |
| .001 | 131 | 338 | 103,825 | .001105 | .001895 | 1,441 | 87 | 10 / 8 | .815 | 26 | 0 / 4 | .125 |

Step 16 KL describes sampled prefixes before the sixteenth update. Beta .04 had the lowest observed mean KL and four capped primary predictions versus seven for control. Beta .01 tied its primary score with nine capped predictions. No positive beta improved secondary accuracy. The effect on mean KL was small and non-monotonic. These data give little basis for choosing a coefficient.

### Supplemental same-seed control

The first rollout file matched byte-for-byte across the four planned arms, and initial KL was zero. First-step gradient norms nevertheless differed slightly (.378366, .378112, .378237 and .378276 in table order). After observing this, I added one uninterrupted 16-step beta-zero run with the same seed and question order. This post hoc diagnostic used a separate directory and the original deadline. E8 remains the planned control.

The repeat matched the first rollout and had a first gradient norm of .378183. Its second rollout already differed, before E8's first process restart at step 8. It produced 132 mixed groups, 334 hits, 103,834 tokens, mean KL .000981 and **88/192** (11 gains, 8 losses versus E8 step 16, p = .648). It scored 29/64 (1 gain, 2 losses, p = 1). The same-seed change of three primary answers equals the largest observed KL-arm improvement. This single repeat cannot estimate a noise distribution. Numerical variation in GPU execution is a possible contributor. The exact source was not isolated. Restoring sampler and RNG state alone cannot guarantee identical training trajectories.

## Execution and evidence checks

- The original UTC window was 06:10-14:10 with a 13:40 experiment cutoff. All 27 scheduled units and three supplemental units finished by 11:18 UTC. No retries, OOM reductions, timeouts, nonfinite updates or skipped jobs occurred. Training and scoring ran sequentially on the local RTX 5060 Laptop GPU. The installed stack used PyTorch fallback implementations for recurrent and convolution operations. A gradient checkpointing deprecation warning remains in this pinned environment.
- The run manifest records versions, input and source hashes, ordered question hashes, seed and budgets. The main supervisor records commands, per-attempt logs, events and status. It checks time before each job, uses observed step and evaluation timings, enforces child timeouts and reserves reporting time. Workers also check the deadline between batches. A CUDA OOM in a main sampling or training worker halves microbatch size down to one, with at most four attempts. Smaller rollout batches can change random draws. The effective prompt count, G and cap stay fixed. Greedy evaluation keeps batch 32. Other failed jobs are recorded and dependent work may be skipped. The supplemental script permits two invocations per incomplete job.
- Each optimizer boundary saves named trainable weights, AdamW state, history, ordered selection and cursor, configuration, Python, NumPy and Torch CPU/CUDA RNG state. No scheduler was used. A flushed temporary file is atomically renamed. Only trusted local snapshots should be loaded. E8 resumed in new processes at steps 8, 16 and 32. A synthetic interruption test recovered the exact next update with no missing or repeated indices. Probe and greedy jobs restart at job granularity. No OS sleep, logout or power-loss survival was tested.
- CPU inspection checked all 128 full snapshots, including cursor, optimizer counts and finite tensors. Every milestone export matched all 372 trainable tensors in its snapshot. Offline auditing verified prompt hashes, decoded and re-scored 9,728 sampled completions, checked rollouts against the planned question order, and re-scored greedy predictions against ordered gold labels. Evaluation adapters, reference hashes, settings, prompts, IDs and denominators matched. Entropy, KL and timing are logged measurements. The offline audit does not recompute logits.
- The full 58-test suite passed. Tests include independent categorical KL gradients, a frozen reference, equality to the E3 update at beta zero on a toy model, KL-only updates with uniform rewards and microbatch normalization. No official test data, cloud execution or external spending was used.

## Next experiment

Predeclare step 64 versus SFT-3000 across several seeds, with the same sampling budget and explicit formatting and truncation outcomes. Repeat beta zero under identical process boundaries before expanding KL sweeps. Compare KL on shared fixed training prefixes as a separate diagnostic to reduce the changing-prefix confound. Keep all development data excluded from training. Record variation across training runs separately from question-level uncertainty.

## What changed at step 64?

The rows follow SFT-3000 predictions into E8, on the 192 primary questions. They come from raw predictions that stay local. To rebuild them, match the six batch files in each of `results/validation/3000` and `results/overnight/20261218T0610Z/control/eval192-64-1` by question SHA-256. Classify strict correctness first, then a parsed wrong answer, then missing predictions by cap status.

| SFT outcome | E8 correct | E8 valid wrong | E8 capped invalid | E8 other invalid | Total |
|---|---:|---:|---:|---:|---:|
| Correct | 76 | 9 | 1 | 0 | 86 |
| Valid wrong | 17 | 71 | 9 | 0 | 97 |
| Capped invalid | 0 | 3 | 5 | 1 | 9 |
| Total | 93 | 83 | 15 | 1 | 192 |

All 17 gains came from valid wrong answers. Only one of ten losses hit the cap. Fixing formatting alone would leave nine regressions unexplained.

Generated tokens rose from 20,199 to 23,572 (+16.7%) at the same 384-token cap. That is 4.26 and 3.95 correct answers per 1,000 generated tokens, so the higher score came with lower token efficiency.

## Reproduce the overnight run

Use the [Windows environment](../../README.md#install) with the pinned local model, train file, E1 adapters, v3 manifest and both SFT-3000 greedy baselines. The supervisor restricts execution to GPU 0 on an RTX 5060 Laptop. Start in a fresh run directory. The same command resumes interrupted work within its original eight-hour window. Check for surviving workers before resuming. The last 30 minutes are reserved for verification. Source or input changes invalidate the frozen plan.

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
