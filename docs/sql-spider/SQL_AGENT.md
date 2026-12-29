# Multi-turn SQL on Spider | Environment, traces, trainer and T4 check

> **The first check has run,** and the agent was used in the [main SQL experiment](SQL_MAIN_RESULTS.md). The status lines below are from the time of writing.

25 December 2026. **Code only. No real model was run, and the check needs the owner's yes.** Data: [SPIDER_CHECK.md](SPIDER_CHECK.md). Files: `sql_agent.py` (environment, traces), `sql_agent_train.py` (rollout, updates), `sql_agent_check.py` with `sql_agent_plan.json` (the check), `sql_agent_modal.py`, `sql_agent_modal_app.py` and `sql_agent_modal.json` (the same check on Modal), `test_sql_agent.py`, `test_sql_agent_modal.py`.

> **The rule for the answer changed on 26 December 2026.** The answer is now the last query that ran. The first check still used a final reply with one SQL block, and that measured the format more than the SQL. **Do not run its plan (`b3694cf0…`) again with this code,** because prompt, traces and reward are different. The code refuses it now.

| Greedy, 300 questions, old prompt | Old rule | **New rule** | Last query right, however the episode ended |
|---|---:|---:|---:|
| 2B-Base, 0 examples | 5% | **8%** | 20% |
| 2B-Base, 3 examples | 49% | **49%** | 49% |
| Official 2B, 0 examples | 3% | **53%** | 53% |
| 2B-Base after 32 supervised updates (100 questions) | 44% | **44%** | 44% |

The raw answers of the first check, judged again. The official model ran the right query and then answered in plain words.

## Design

- **An episode:** the prompt has the tables and the question. The model may call `execute_sql` up to 3 times, one call in each reply, in Qwen's own format. It finishes with a reply without a call. **The answer is the last query that ran.** The text of the last reply is not scored. All replies together have at most 512 tokens.
- **The schema is in the prompt, the contents are not.** So the tool has a use: it shows values and mistakes. Hiding the schema too is the fallback if the check finds too few useful second queries.
- **Observation:** row and column count, then at most 10 rows as JSON, 800 bytes in all, and how many rows are missing. `<` is always written as `\u003c`, so no value, alias or error text can contain a chat marker.
- **Reward:** 1 if the last query reads a table and gives the right result on the original database, by `spider_sql.compare`. Otherwise 0. The prompt says that the query must read a table (7 tokens, the same text for all models).
- **Traces:** the correct query as a call, its real output, then "Done." The query is not repeated, because repeating is the habit that hurts after an error. Only the two replies and their end tokens are trained.

| The model writes | Result |
|---|---|
| Malformed call, other tool, several calls, text after a call | Nothing runs. An error text says why, and one of the 3 calls is used |
| `<tool_response>` or a chat token inside a reply | `forged`: the episode ends with 0 |
| A reply without end token, even if it looks complete | `out_of_tokens`: 0 |
| A call after the third one | `out_of_turns`: 0 |
| A reply without a call before any query ran | `no_query`: 0, also with SQL in the reply |
| A last query that fails or is stopped | `sql_error`: 0, also after a right one |
| A last query that reads no table of the database, like `SELECT 41` | `no_table`: 0, even if the result is right |

**Ways to use the rule without solving the task:**
- **Several guesses:** only the last one counts, and the model must choose without knowing which is right. The old rule allowed 4 queries, this one 3.
- **An exploring query at the end** earns 0. The prompt says so to every model. In the first check 6 of 300 episodes of the official model began with the right query and earned 0. **Five of them made a fourth call and never finished** (`out_of_turns`: the last query of one was still right, two ended with failed SQL), and one ended with a reply after a wrong query.
- **Copying a shown value** into a last query is still possible, as before, and is still counted (`right_copied`).
- **Never finishing:** a fourth call or a reply without an end earns 0. This is the one point where format still matters, and mostly for 2B-Base without examples. So the reports also show `last_query_right`, which ignores how the episode ended, and `block_right`, the old rule. The old rule says nothing about trained models, because their traces end with "Done."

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
- **Several turns make this worse: a model can copy the output it saw.** `SELECT 41` now gets 0, but after `SELECT count(*) ...` shows 41, `SELECT 41 FROM singer LIMIT 1` is still rewarded, and so is a value copied into `WHERE`. For 35% to 40% of the questions the right result is a single value. The report has the share of rewarded queries with a literal that is in the output but not in the question (`right_copied`). Correct queries set it in 1.2% of cases. **Limit, fixed now: above 5% of the rewarded sampled episodes, we decide on a further rule before a long run.** The first test of [SQL_MAIN_PLAN.md](SQL_MAIN_PLAN.md) checks it (first check: 0 of 314).
- Ordinary traces show no correction, and the owner decided against traces that do. So little is expected for second queries.
- `repaired` in the reports counts right episodes after a first query with an error or a wrong result. The numbers about second queries count only first queries with an error.
- The base and the official model have different `tokenizer.json`, `tokenizer_config.json` and chat template files. The pins cover both.
- `random()` is allowed in queries, so an episode with it cannot be replayed exactly.

## Padding and cache

Rollouts pad on the left and use a cache; updates pad on the right and use none. On the CPU, random models with Qwen3.5's mix of linear and full attention gave the same greedy tokens and log-probabilities alone, in a batch, and with a cache over two turns, within float32 rounding. **The rounding is not always tiny:** the linear attention works in blocks of 64 tokens, always in float32, and padding on the left moves the blocks. A very sensitive random model differed by up to 0.002. With all of its arithmetic in float64 the largest difference was 0.000000000003, so nothing is wrong in the code. The real 2B could still behave differently on a GPU, so the check compares it first and stops above 0.001.

## The check on one T4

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
python -m unittest tests.test_sql_agent                                          # no data needed
python src/sql_agent_check.py show                                             # estimate and plan hash
python src/sql_agent_check.py build FOLDER --owner NAME --approve PLAN_HASH    # writes a private kernel, uploads nothing
python src/sql_agent_check.py report FOLDER/sql-agent-check                    # after downloading the output
```

`build` prints the push command, which **only the owner runs**. If a session stops early, build again with `--part 2`: it continues from the output of part 1. The kernel downloads both pinned models and the public copy of Spider, and checks every hash. It unpacks no dev or test file. Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0. Published traces need the same credit and license.

### The same check on Modal

Written on 25 December 2026. **The first start stopped after 22 seconds in `prepare`, on the CPU.** One pin of the plan was wrong: the hash of `model.safetensors.index.json` of 2B-Base was that of a redirect message, because it was downloaded without following the redirect. Only this value was changed, and the plan hash is now `b3694cf0…`. All 16 pins were then compared with Hugging Face. `sql_agent_check.py pins` does this without downloading the weights, and a start on Modal now does it first. Steps, sizes, seeds, float32, pins and go limits are those of the plan, and the Kaggle way still works. The same bundle runs. Only these things differ: the packages are in the image, the pinned models and the Spider archive are on a volume, and a ledger counts the time.

| | Expected | Most |
|---|---|---|
| `prepare`: downloads and hashes, CPU only | 7 min, $0.03 | 20 min, $0.10 |
| `check`: one T4, 2 CPU cores, 8 to 20 GiB of memory | 3.75 h, $2.62 to $2.98 | 5.9 h, $4.71 |
| **All attempts together** | **about $2.90** | **$5.00** |

Rates from [modal.com/pricing](https://modal.com/pricing), read on 25 December 2026, per second: T4 $0.000150, CPU core $0.0000131, GiB of memory $0.00000222. That is $0.70 to $0.79 per hour. No region is chosen, so no multiplier applies. The expected time is the 3.9 hours above without the installation and downloads. For the range of 2.5 to 5.5 hours the check costs $1.75 to $4.37.

- **The $5 limit is in the code.** Before each start, on the owner's computer and again in the container, all earlier attempts are charged at the highest rate, each with a full start-up of 120 s and 60 s at the end. The new attempt gets only the time that the rest pays for, and never more than 6 hours over all attempts. **At the highest rate the money ends first, after 5.8 to 5.9 hours.** A new run ID resets neither. `--approve-usd` can lower the limit.
- **Two starts cannot overlap,** also not with different run IDs: both would need the same number of the next attempt. If a container dies in the moment between this claim and the first saved ledger, the number stays taken and later starts are refused. Then, and only when `modal app list` shows no running `llm-lab-sql-agent`, `modal dict clear llm-lab-sql-agent-claims` frees it.
- **No step starts before its attempt is saved on the volume,** and no result is returned before its end is saved.
- **$0.25 of the $5 is kept free and not enforced:** building the image, and containers that start only to be refused. No code can count these.
- **What ends an attempt:** the session stops its steps, the ledger ends the session, a watchdog ends the process, also when saving hangs, and the function timeout is last.
- **No automatic retries.** Modal can still move a call to another container, and this cannot be switched off for GPUs. The call then goes on as a new attempt, and the lost one is charged first. At most 4 attempts.
- **Nothing finished is lost:** the volume is saved every 30 seconds, and a batch or an update is a file.
- **The command waits for `prepare`, about 7 minutes.** After "Submitted" the computer may sleep. Repeating the command continues a stopped check, and does nothing for a finished one.
- **A pass of the memory test on Modal does not prove it for Kaggle.** Modal runs containers in gVisor, which has its own `RLIMIT_AS`. gVisor also reports no `VmPeak`, so the test would always have failed there. It now reads `VmSize` every 2 ms where `VmPeak` is missing. With gVisor on this computer the limit held, with at most 512 MB. The versions and settings of Modal may differ.
- **Not proven:** anything on a real T4, the time, that 20 GiB of host memory are enough. By calculation: 7.6 GiB for the weights in float32, about 2 for the libraries, and 8.5 if gVisor keeps both model files in memory and counts them, so 18 at most, and that Modal restarts a moved call as described.

```text
python src/sql_agent_check.py pins                                             # compares all pins with Hugging Face, about 20 MB
python src/sql_agent_modal.py                                                  # rates and limits, contacts nothing
uvx --python 3.12 modal@1.7.1 run --detach src/sql_agent_modal_app.py::main --approve PLAN_HASH --approve-usd 5
uvx --python 3.12 modal@1.7.1 volume get llm-lab-sql-agent-runs check-1/check results/sql-agent-check
python src/sql_agent_check.py report results/sql-agent-check/check/sql-agent-check
```

`uvx` is part of [uv](https://docs.astral.sh/uv/), which must be installed and on the PATH. **Only the owner decides about the start with `modal run`.** It needs a clean checkout of the merged commit. App `llm-lab-sql-agent`, volumes `llm-lab-sql-agent-inputs` and `llm-lab-sql-agent-runs`, Dict `llm-lab-sql-agent-claims`: all new, and nothing else in the account is touched. Uploaded: this repository's code. The models and Spider go from Hugging Face directly to Modal.
