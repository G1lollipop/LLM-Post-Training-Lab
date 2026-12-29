# E12 | Can online RL improve calculator use beyond supervised examples?

> **Done.** Results: [E12_RESULTS.md](E12_RESULTS.md), and a later [diagnosis](E12_DIAGNOSIS.md).

Fixed on 21 December 2026, before any E12 training. [`e12_plan.json`](../../src/e12_plan.json) holds the same choices in machine-readable form. Every result records its hash and the hashes of the code, so changing either after the start makes the run unusable.

**Question.** On word problems with large numbers, how much does Qwen3.5-0.8B gain from (1) having a calculator, (2) seeing supervised examples of its use and (3) practising with online GRPO?

| Choice | Value |
|---|---|
| Starting model | The original Qwen3.5-0.8B, not SFT-3000. [The probe](#probe) shows why |
| Training seeds | 51, 52, 53. Each seed gets its own examples, practice tasks and samples |
| Evaluation | 704 tasks from 22 story templates never used in training: 528 hard, 176 easy |
| Budget | 256 generated tokens per task in every arm, shared by both turns |
| Primary outcome | Success on hard tasks: online GRPO minus supervised traces, both with the tool |
| Success | The 95% interval for that change lies above zero |

## Arms

| Arm | Tool | Training |
|---|---|---|
| Original, tool off | No | None |
| Original, tool on | Yes | None |
| Traces | Yes | 8 to 64 updates on supervised examples |
| **Online** | Yes | Traces, then 64 GRPO updates |
| More traces | Yes | Traces, then 64 more supervised updates on the tasks that Online practises on |
| SFT-3000, tool off and on | Both | Reference only |

Each step adds one thing, so the differences answer the three questions in order. "More traces" answers the follow-up question: would extra supervised examples have done the same job as RL? It matches GRPO in tasks and number of updates, not in compute.

## Environment

The model sees the calculator through its own tool-call chat format. It may answer directly, or make one call, read the result and answer. [`e12_env.py`](../../src/e12_env.py) defines the rules:

- **Calculator.** A small parser for numbers, `+ - * /` and brackets, with exact fractions. It never uses `eval`. Limits on length, nesting and number size bound the work, so no timeout is needed.
- **Observations.** `{"type": "result", ...}` or `{"type": "error", "code": ...}`. A badly formed call gets an error and uses up the one call.
- **Stops without reward.** A second call, an attempt to write a tool result, or running out of tokens.
- **Reward.** 1 for a correct final `#### number` line, otherwise 0. There is no penalty for an unnecessary call, so overuse can appear and is measured.
- **Replay.** Saved model turns reproduce every observation, status and reward. The report replays all of them.

Only tokens written by the model enter the GRPO loss. Prompt and calculator output are masked. Tests check this at the level of single gradient positions.

## Tasks

There are 54 handwritten story templates, assigned to splits by a hash of their text before any model run: 24 for training, 8 for checks during development and 22 for the final evaluation. Every template appears with small numbers (easy) and large numbers (hard), so an easy and a hard task differ only in arithmetic.

No final template closely rewords another split's template (word-trigram similarity below 0.5, numbers ignored). No hard evaluation task shares its expression with a training task. 18 of the 22 final templates also need a calculation structure that no training template has.

## Probe

Inference only, on 21 December 2026, local RTX 5060, train-split templates with separate numbers. Greedy rows use 72 hard and 48 easy tasks. Sampled rows use 48 hard tasks with 4 samples each. [`e12_probe.json`](../../reports/e12_probe.json) has the full counts.

| Measurement | Original | SFT-3000 |
|---|---:|---:|
| Hard success, tool off | 0.0% | 16.7% |
| Hard success, tool on | 12.5% | 18.1% |
| Easy success, tool off / on | 25.0% / 50.0% | 77.1% / 83.3% |
| Valid calls on hard tasks | 20.8% | 0.0% |
| Calls on easy tasks (unnecessary) | 4.2% | 0.0% |
| Sampled groups with both outcomes | 31.3% | 20.8% |
| Hard success when the call is opened for the model | 41.1% | 33.3% |
| Groups with both outcomes, call opened | 64.6% | 41.7% |

The last two rows start the reply with the opening of a tool call. They estimate, without training, a model that has learned to call.

**What this decided**

- **Start from the original model.** SFT-3000 never called the tool, not even with worked examples in the prompt (72 tasks), so tool access alone could not help it. The original model calls sometimes, and writes better expressions once a call is open.
- **Use supervised traces.** Valid calls are rare, but calls that happen succeed about half the time.
- **Use larger numbers.** With numbers up to 9,800 and multipliers up to 480, SFT-3000 already solved 39% of hard tasks without the tool. The final range is 12,000 to 98,000 and 103 to 980.
- **Keep the prompt.** Two more directive prompts gave no calls from the original model on 64 tasks.

After the probe, one line changed in how an episode that spends its whole budget on a call is saved. Scores are not affected.

## Training

| Setting | Traces | GRPO |
|---|---|---|
| Tasks per update | 16 | 16, with 4 samples each |
| Learning rate | 1e-4 | 1e-5 |
| Updates | 8, 16, 32 or 64 | 64 |
| Mix | 74% hard, 26% easy | The same |

An example shows a call on hard tasks and a direct answer on easy tasks. Trace training stops at the first of 8, 16, 32 or 64 updates where at least 80% of 32 hard development tasks get a valid call. GRPO uses the E8 loss and settings (LoRA rank 8, temperature 0.8, one update per batch).

**Gate.** GRPO needs groups with both a success and a failure. After the traces, at least 80% valid calls and 25% mixed groups are required for every seed. Otherwise the run stops, after the first 15 to 65 minutes, and that is the result.

## Decision rule

Tasks from one template are not independent, so templates count as the sample, not tasks. The interval combines the variation between the 22 templates with the variation between the 3 seeds, using the E10 formula.

| 95% interval | Verdict |
|---|---|
| Entirely above 0 | GRPO improves on supervised traces |
| Entirely below 0 | GRPO hurts |
| Includes 0, upper end below +3 points | A useful gain is ruled out |
| Anything else | Inconclusive |

All other comparisons are reported with intervals but cannot change the verdict. No verdict is given until every arm is finished, and jobs log timing only.

**Power** ([`e12_simulation.json`](../../reports/e12_simulation.json)). With a 2-point spread between seeds and a 6-point spread between templates, both assumed:

| True gain | Chance of "improves" |
|---:|---:|
| 0 | 1.6% |
| +3 points | 19% |
| +6 points | 62% |
| +9 points | 91% |
| +12 points | 99% |

The pilot can find a large effect. It will probably call a small one inconclusive.

**Also reported:** easy-task success, calls on easy tasks (unnecessary), invalid actions, answers cut off, tokens per success, batched GPU seconds per success, and success on templates with a new calculation structure.

**What would justify a larger run.** An inconclusive result with an estimate of at least +3 points, or a clear gain worth confirming. The next run would use five seeds, new evaluation templates, and an arm that trains GRPO without any traces. It needs a new approval. If the estimate is below +3 points, stop.

## Known limits

- The stories are synthetic and the calculator is simple. The result says little about other tools.
- The arms also differ in format skill. The original model often misses the required last line, so part of the gain from traces is formatting. The report counts missing answers separately.
- 22 templates limit precision, and three seeds give only a rough view of training noise.
- One author wrote the templates for every split, so their style is similar.
- "Traces" may get close to a ceiling and leave little for GRPO to add. The gate catches the extreme case.
- Another program using the GPU changes timing, not results. Resumed GPU runs are not bit-identical.

## Cost and time

The smoke run (two trace updates, two GRPO updates, 32 development tasks, each training phase resumed once) finished on 21 December 2026. It never touched the final tasks.

| Measured on the local RTX 5060 | |
|---|---:|
| One GRPO update | 67-69 s |
| One trace update | 19-22 s |
| Scoring 32 tasks | 17.7 s |
| Peak reserved memory | 5.2 GB of 8 GB |

| Option | Time | Cost |
|---|---:|---:|
| **Local RTX 5060 (recommended)** | 6.3 to 7.3 h, depending on how many trace updates are needed | $0 |
| One Modal A10 | about 2.5 h | about $3 |

The A10 figures are estimates. They divide the local time by 2.8, the speed ratio between E8 and E10 updates, and use the E10 rate of $1.15 per hour. An A10 run would also need a small launcher, which is not written. The local run fits in one night, so I recommend it.

## Run it

From a clean checkout of the pushed commit. `--inputs` is the folder with `.models` and `results/sft/3000`.

```powershell
D:\Workspace\LLM-Post-Training-Lab\.venv\Scripts\python.exe src/e12_run.py --stage pilot --output results/e12/pilot-1 --inputs D:/Workspace/LLM-Post-Training-Lab --stop-at 09:00
D:\Workspace\LLM-Post-Training-Lab\.venv\Scripts\python.exe src/e12_report.py results/e12/pilot-1 --output reports/e12_results.json
```

Repeat the first command to resume. It saves after every update, stops cleanly at `--stop-at`, gives way when another program uses the GPU, and keeps the computer awake only while it runs.
