# Shared code and hashed experiments

Run everything from the root of the repository, for example `python src/evaluate_gsm8k.py --help`. The usage lines inside the files give only the file name, and the pages that they name are in [`docs/`](../docs/README.md).

**Why one folder?** The experiments record hashes of the files they use, look for them next to each other, and pack them into one flat folder for Modal, Kaggle and Colab. Tests compare many of these files with the recorded hashes. Topic folders would need edits to them, and finished experiments could no longer be checked with the current code. The plans (`*_plan.json`) and settings are here for the same reason.

| Topic | Files |
| --- | --- |
| GSM8K: data, scorer, evaluation | `fetch_gsm8k`, `gsm8k_metrics`, `evaluate_gsm8k`, `audit_gsm8k` |
| GSM8K: training | `train_gsm8k` (SFT), `preference_data` (samples for DPO), `train_grpo`, `night_worker` (resumable GRPO) |
| GSM8K: reports | `report_sft`, `report_validation` |
| E10, five new GRPO runs | `e10_*`. `e10_data`, `e10_job` and `e10_modal` are also the base of later runners |
| Official GSM8K test | `official_test*` |
| E12, calculator tool | `e12_*` |
| Generated SQL tasks and their scorer | `sql_tasks`, `sql_structures`, `sql_mutations`, `sql_equivalence`, `sql_audit`, `sql_verifier`, `sql_score`, `sql_data` |
| SQL training for E13 and E14 | `sql_train`, `sql_method`, `sql_update`, `sql_shared`, `sql_probe*` |
| E13, GRPO against learning from correct samples | `e13`, `e13_*` |
| E14, more structures or more examples | `e14_*` |
| Checks of speed and memory | `modal_checks*`, `check_*.json`, `shared_check`, `pass_memory` |
| Spider data and query runner | `spider_*` |
| Multi-turn SQL agent | `sql_agent`, `sql_agent_train`, `sql_agent_check`, `sql_agent_modal*`, `sql_baselines` |
| Main SQL experiment | `sql_main*`, `plot_sql_main` (chart of its results, not hashed) |
| SQL agent that must look up the schema (plan, check, pilot, full run and its scoring) | `sql_hidden*`, `spider_copies` |
