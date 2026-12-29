# E4 to E6 | Group size and choice of questions

[Experiment log](../EXPERIMENTS.md) · Before: [DPO and GRPO](E2_E3_DPO_GRPO.md) · Next: [E7 to E9](E7_E9_RESULTS.md). Statements here that the official test split is unused were true when this was written. It was [used once](OFFICIAL_TEST_RESULTS.md), after E10.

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

The local GPU generated 202,063 tokens in 28 min 1 s, excluding setup, with 4.68 GiB peak PyTorch allocation. Of 2,048 responses, 606 were correct, 1,403 were numerically wrong, 32 hit the cap and seven failed the format check. The [aggregate report](../../reports/group_size_results.json) contains the full reward histogram, sampling settings, checksums and paired intervals.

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

Run after E2 and E4 with their original local artifacts. The [aggregate report](../../reports/sampling_results.json) includes both input hashes, paired comparisons, token costs and the analytic fixed-size expectations.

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

The [aggregate report](../../reports/e6_results.json) records one seed and four updates per arm. The observed coverage advantage did not translate into a consistent accuracy gain. The two development slices were used in earlier experiments. The official test split remains unused. Selection, rollout randomness and changing policies can all affect the observed training signals.

### Reproduce E6

Use the original E2 sampling artifacts, SFT-3000 adapter, training manifest and prior SFT development predictions. The runner creates a fresh directory, records the selection plan before training, then runs each training and evaluation job in a separate process. The report recomputes the plan and verifies rollout checksums, token-level decoding, rewards, optimizer steps, adapter identities, evaluation settings and paired scores.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe gsm8k/run_e6.py
.\.venv\Scripts\python.exe gsm8k/report_e6.py --output results/e6/report.json
```
