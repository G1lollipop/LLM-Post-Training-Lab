# Documents

- [EXPERIMENTS.md](EXPERIMENTS.md): the experiment log, with methods, every seed and the limits
- **[gsm8k/](gsm8k): math answers.** [E7 to E9 report](gsm8k/OVERNIGHT.md), [E10 plan](gsm8k/E10_PLAN.md), [E11 analysis](gsm8k/E11_ANALYSIS.md), [official test plan](gsm8k/OFFICIAL_TEST_PLAN.md)
- **[calculator/](calculator): one optional tool call.** E12 [plan](calculator/E12_PLAN.md), [results](calculator/E12_RESULTS.md) and [diagnosis](calculator/E12_DIAGNOSIS.md)
- **[sql-generated/](sql-generated): SQL tasks made by this project.** [Tasks](sql-generated/SQL_TASKS.md), [verifier](sql-generated/SQL_VERIFIER.md), [probe](sql-generated/SQL_PROBE.md), [Modal checks](sql-generated/MODAL_CHECKS.md), E13 [plan](sql-generated/E13_PLAN.md), [runner](sql-generated/E13_RUNNER.md) and [results](sql-generated/E13_RESULTS.md), E14 [plan](sql-generated/E14_PLAN.md) and [results](sql-generated/E14_RESULTS.md)
- **[sql-spider/](sql-spider): the multi-turn SQL agent on Spider.** [Data](sql-spider/SPIDER_CHECK.md), [agent](sql-spider/SQL_AGENT.md), [untrained references](sql-spider/SQL_BASELINES.md), main experiment **[results](sql-spider/SQL_MAIN_RESULTS.md)**, [plan](sql-spider/SQL_MAIN_PLAN.md), [commands](sql-spider/SQL_MAIN_RUN.md) and [memory fix](sql-spider/SQL_MAIN_MEMORY.md). Next, pilot passed and full run not started: hidden schema [plan](sql-spider/HIDDEN_SCHEMA_PLAN.md) and [commands](sql-spider/HIDDEN_SCHEMA_RUN.md)
- **[archive/](archive):** old working notes

## Older checkouts

Until commit `739e8b1` all files were in the root of the repository. In a checkout of that commit or an older one, use the commands without `src/`, `gsm8k/`, `reports/` and `tests.`. This also holds for the frozen checkouts of experiments that have started.

Experiments record the hashes of their code and plan. The hashes cover names and contents, not folders. No hashed file of E10, the official test, E12, E13, E14 or the main SQL experiment changed in the move, so the current code still passes their checks. One default did change: `e14_run.py` looks for `.models` next to itself, which is now `src/`. Pass `--inputs` with the folder that holds `.models`, as in the [E14 plan](sql-generated/E14_PLAN.md#running-it). The recorded E7 to E9 run never matched later code: `night_worker.py` and `run_night.py` had changed before the move.
