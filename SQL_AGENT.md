# Multi-turn SQL on Spider | Environment, traces, trainer and T4 check

25 December 2026. **Code only. No real model was run, and the check needs the owner's yes.** Data: [SPIDER_CHECK.md](SPIDER_CHECK.md). Files: `sql_agent.py` (environment, traces), `sql_agent_train.py` (rollout, updates), `sql_agent_check.py` with `sql_agent_plan.json` (the check), `test_sql_agent.py`.

## Design

- **An episode:** the prompt has the tables and the question. The model may call `execute_sql` up to 3 times, one call in each reply, in Qwen's own format. It finishes with a reply that has no call and exactly one SQL code block. Only that query is scored. All replies together have at most 512 tokens.
- **The schema is in the prompt, the contents are not.** So the tool has a use: it shows values and mistakes. Hiding the schema too is the fallback if the check finds too few useful second queries.
- **Observation:** row and column count, then at most 10 rows as JSON, 800 bytes in all, and how many rows are missing. `<` is always written as `\u003c`, so no value, alias or error text can contain a chat marker.
- **Reward:** 1 if the final query reads a table and gives the right result on the original database, by `spider_sql.compare`. Otherwise 0. The prompt says that the query must read a table (7 tokens, the same text for all models).
- **Traces:** the correct query as a call, its real output, then the same query as the answer. Nothing else is added. Only the two replies and their end tokens are trained.

| The model writes | Result |
|---|---|
| Malformed call, other tool, several calls, text after a call | Nothing runs. An error text says why, and one of the 3 calls is used |
| `<tool_response>` or a chat token inside a reply | `forged`: the episode ends with 0 |
| A reply without end token, even if it looks complete | `out_of_tokens`: 0 |
| A call after the third one | `out_of_turns`: 0 |
| No call and not exactly one SQL block | `no_answer`: 0 |
| A final query that fails or is stopped | `sql_error`: 0 |
| A final query that reads no table of the database, like `SELECT 41` | `no_table`: 0, even if the result is right |

| Tokens: median / 95% / longest | Supervised | RL | Held out |
|---|---:|---:|---:|
| Prompt (389 are fixed text) | 574 / 1,684 / 1,696 | 644 / 1,102 / 1,375 | 545 / 2,156 / 2,180 |
| Whole trace | 735 / 1,774 / 2,210 | 810 / 1,359 / 1,761 | 702 / 2,305 / 2,565 |
| Questions with a prompt of at most 1,280 tokens, the limit | 1,425 of 1,506 | 3,569 of 3,637 | 1,057 of 1,133 |

The limit removes one database from each part.

**How `no_table` is decided:** SQLite's authorizer must report a read of a table of the schema, and the program of the query (`EXPLAIN`) must open a table or an index. The authorizer alone is not enough: for `WITH singer AS (SELECT 41) SELECT count(*) FROM singer` it reports the real `singer`. All 6,276 usable training queries pass.

## TRL or our own loop: our own

TRL 1.20 with `environment_factory` works on the CPU with a tiny Qwen3.5 model. On valid episodes its tokens and masks are identical to ours, and so is its gradient, apart from one choice: TRL weights an episode by its length, we weight all equally. Resuming gave identical weights. Reasons against it here:

1. **It accepts what our rules forbid.** It ran both calls of a double call, a call followed by text, a call without end token, and a call followed by an invented tool output. The environment cannot see or stop this.
2. **Memory.** It computes the logits of every token after the prompt, also of tool output, at about 1 MB each (248,320 values in float32). We compute them only for trained tokens, in small pieces.
3. The environment never sees the final reply, so the reward must be parsed again elsewhere, and its tool description differs from ours by 11 tokens.

A test compares our masks and gradient with TRL in every CI run.

## Known limits

- **Some wrong queries are rewarded.** On dev, one database accepted about 14% of the simple wrong changes that the official test suites reject. Train has no test suites.
- **Several turns make this worse: a model can copy the output it saw.** `SELECT 41` now gets 0, but after `SELECT count(*) ...` shows 41, `SELECT 41 FROM singer LIMIT 1` is still rewarded, and so is a value copied into `WHERE`. For 35% to 40% of the questions the right result is a single value. The report has the share of rewarded queries with a literal that is in the output but not in the question (`right_copied`). Correct queries set it in 1.2% of cases. **Limit, fixed now: above 5% of the rewarded sampled episodes, we decide on a further rule before a long run.**
- Traces never show a correction. Any correction must come from RL.
- `random()` is allowed in queries, so an episode with it cannot be replayed exactly.

## Padding and cache

Rollouts pad on the left and use a cache; updates pad on the right and use none. On the CPU, random models with Qwen3.5's mix of linear and full attention gave the same greedy tokens and log-probabilities alone, in a batch, and with a cache over two turns, within float32 rounding. **The rounding is not always tiny:** the linear attention works in blocks of 64 tokens, always in float32, and padding on the left moves the blocks. A very sensitive random model differed by up to 0.002. With all of its arithmetic in float64 the largest difference was 0.000000000003, so nothing is wrong in the code. The real 2B could still behave differently on a GPU, so the check compares it first and stops above 0.001.

## The check on one Kaggle T4

Steps, the most important first: memory limit of the query process, padding and cache on 4 real traces, 32 supervised updates of 32 traces, then 1 greedy and 8 sampled episodes on 100 held-out questions, one GRPO update with the longest 32 of them, then greedy scores on 300 held-out questions for 2B-Base with 0 and 3 examples and for the official 2B without thinking. All in float32.

| Go only if | Limit |
|---|---|
| The 512 MB limit of the query process holds. Only a refused allocation counts, not a killed process | yes |
| Padding and cache change no log-probability by more than 0.001 | yes |
| Greedy score after the supervised part (100 questions, so about ±10 points) | 25% to 70% |
| Questions with right and wrong samples | at least 25% |
| Episodes where the final query gives another result than the first one | at least 10% |
| Peak memory that PyTorch reserved, for traces, sampling and update. Allocated memory is reported next to it | at most 14 GiB |
| Projected time of a run with 64 updates of 32 episodes | at most 8 h |

If one of the first two fails, the session ends at once. It also ends when a step runs out of time; no later step runs then.

**Expected: 3.9 hours, range 2.5 to 5.5. Hard stop: 6 hours over all sessions.** Measured: all token counts, and 200 tokens per second for supervised updates of 2B on a T4. Assumed: the speed of sampling, the number of turns, and that untrained models often write up to the limit. Every batch and update is saved, and a unit starts only if there is time for it.

**Only a real GPU run can show** the scores, the signal for GRPO, the seconds, the peak memory (8.9 GiB calculated for the largest pass; the same method gave 5.9 where 6.6 were measured), and whether the setup works on Kaggle. The memory limit of the query process held on Ubuntu under WSL, but was not tried on Kaggle.

```text
python -m unittest test_sql_agent                                          # no data needed
python sql_agent_check.py show                                             # estimate and plan hash
python sql_agent_check.py build FOLDER --owner NAME --approve PLAN_HASH    # writes a private kernel, uploads nothing
python sql_agent_check.py report FOLDER/sql-agent-check                    # after downloading the output
```

`build` prints the push command, which **only the owner runs**. If a session stops early, build again with `--part 2`: it continues from the output of part 1. The kernel downloads both pinned models and the public copy of Spider, and checks every hash. It unpacks no dev or test file. Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0. Published traces need the same credit and license.
