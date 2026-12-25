# Multi-turn SQL on Spider | Environment, traces, trainer and T4 check

25 December 2026. **Code only. No real model was run, and the check needs the owner's yes.** Data: [SPIDER_CHECK.md](SPIDER_CHECK.md). Files: `sql_agent.py` (environment, traces), `sql_agent_train.py` (rollout, updates), `sql_agent_check.py` with `sql_agent_plan.json` (the check), `test_sql_agent.py`.

## Design

- **An episode:** the prompt has the tables and the question. The model may call `execute_sql` up to 3 times, one call in each reply, in Qwen's own format. It finishes with a reply that has no call and exactly one SQL code block. Only that query is scored. All replies together have at most 512 tokens.
- **The schema is in the prompt, the contents are not.** So the tool has a use: it shows values and mistakes. Hiding the schema too is the fallback if the check finds too few useful second queries.
- **Observation:** row and column count, then at most 10 rows as JSON, 800 bytes in all, and how many rows are missing. `<` is always written as `\u003c`, so no value, alias or error text can contain a chat marker.
- **Reward:** 1 if the final query gives the right result on the original database, by `spider_sql.compare`. Otherwise 0.
- **Traces:** the correct query as a call, its real output, then the same query as the answer. Nothing else is added. Only the two replies and their end tokens are trained.

| The model writes | Result |
|---|---|
| Malformed call, other tool, several calls, text after a call | Nothing runs. An error text says why, and one of the 3 calls is used |
| `<tool_response>` or a chat token inside a reply | `forged`: the episode ends with 0 |
| A reply without end token, even if it looks complete | `out_of_tokens`: 0 |
| A call after the third one | `out_of_turns`: 0 |
| No call and not exactly one SQL block | `no_answer`: 0 |
| A final query that fails or is stopped | `sql_error`: 0 |

| Tokens: median / 95% / longest | Supervised | RL | Held out |
|---|---:|---:|---:|
| Prompt (382 are fixed text) | 567 / 1,677 / 1,689 | 637 / 1,095 / 1,368 | 538 / 2,149 / 2,173 |
| Whole trace | 728 / 1,767 / 2,203 | 803 / 1,352 / 1,754 | 695 / 2,298 / 2,558 |
| Questions with a prompt of at most 1,280 tokens, the limit | 1,425 of 1,506 | 3,569 of 3,637 | 1,057 of 1,133 |

The limit removes one database from each part.

## TRL or our own loop: our own

TRL 1.20 with `environment_factory` works on the CPU with a tiny Qwen3.5 model. On valid episodes its tokens and masks are identical to ours, and so is its gradient, apart from one choice: TRL weights an episode by its length, we weight all equally. Resuming gave identical weights. Reasons against it here:

1. **It accepts what our rules forbid.** It ran both calls of a double call, a call followed by text, a call without end token, and a call followed by an invented tool output. The environment cannot see or stop this.
2. **Memory.** It computes the logits of every token after the prompt, also of tool output, at about 1 MB each (248,320 values in float32). We compute them only for trained tokens, in small pieces.
3. The environment never sees the final reply, so the reward must be parsed again elsewhere, and its tool description differs from ours by 11 tokens.

A test compares our masks and gradient with TRL in every CI run.

## Known limits

- **Some wrong queries are rewarded.** On dev, one database accepted about 14% of the simple wrong changes that the official test suites reject. Train has no test suites.
- **Several turns make this worse: a model can copy the output it saw.** After `SELECT count(*) ...` shows 41, the answer `SELECT 41` is rewarded. For 35% to 40% of the questions the right result is a single value. The rule is not changed, but every report has the share of rewarded queries with one row, with one value, without a table (`right_no_table`) and with a literal that is in the output but not in the question (`right_copied`). Correct queries set the last flag in 1.2% of cases. **If `right_no_table` is above zero, decide on a rule before a long run.**
- Traces never show a correction. Any correction must come from RL.
- `random()` is allowed in queries, so an episode with it cannot be replayed exactly.

## The check on one Kaggle T4

Steps, the most important first: memory limit of the query process, 32 supervised updates of 32 traces, then 1 greedy and 8 sampled episodes on 100 held-out questions, one GRPO update with the longest 32 of them, then greedy scores on 300 held-out questions for 2B-Base with 0 and 3 examples and for the official 2B without thinking. All in float32.

| Go only if | Limit |
|---|---|
| The 512 MB limit of the query process holds | yes |
| Greedy score after the supervised part (100 questions, so about ±10 points) | 25% to 70% |
| Questions with right and wrong samples | at least 25% |
| Episodes where the final query gives another result than the first one | at least 10% |
| Peak memory | at most 14 GiB |
| Projected time of a run with 64 updates of 32 episodes | at most 8 h |

**Expected: 3.8 hours, range 2.5 to 5.5. Hard stop: 6 hours over all sessions.** Measured: all token counts, and 200 tokens per second for supervised updates of 2B on a T4. Assumed: the speed of sampling, the number of turns, and that untrained models often write up to the limit. Every batch and update is saved, and a unit starts only if there is time for it.

**Only a real GPU run can show** the scores, the signal for GRPO, the seconds, the peak memory (8.9 GiB calculated for the largest pass; the same method gave 5.9 where 6.6 were measured), and whether the setup works on Kaggle. The memory limit of the query process held on Ubuntu under WSL, but was not tried on Kaggle.

```text
python -m unittest test_sql_agent                                          # no data needed
python sql_agent_check.py show                                             # estimate and plan hash
python sql_agent_check.py build FOLDER --owner NAME --approve PLAN_HASH    # writes a private kernel, uploads nothing
python sql_agent_check.py report FOLDER/sql-agent-check                    # after downloading the output
```

`build` prints the push command, which **only the owner runs**. If a session stops early, build again with `--part 2`: it continues from the output of part 1. The kernel downloads both pinned models and the public copy of Spider, and checks every hash. It unpacks no dev or test file. Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0. Published traces need the same credit and license.
