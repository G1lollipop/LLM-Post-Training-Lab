# Documentation

New here? Read the [README](../README.md) first, then the results page of the experiment that interests you.

| Page | Content |
| --- | --- |
| [Experiment log](EXPERIMENTS.md) | Every experiment in one table: question, outcome, link to its report |
| [Roadmap](ROADMAP.md) | What was decided after each experiment, and what is running now |
| [Run it again](REPRODUCE.md) | What a clean clone can rebuild, and the commands of each experiment |
| [Result files](../reports/README.md) | The numbers behind the pages, as JSON, and the charts |
| Code | [`src/`](../src/README.md) and [`gsm8k/`](../gsm8k/README.md) |

Plans were written before their run and results after it. Both are kept as records, so a plan can describe a state that has passed. A note at the top then links the results.

## gsm8k: math answers

| Experiment | Plan | Results |
| --- | --- | --- |
| E0 and E1, prompt, scorer and SFT | | [Report](gsm8k/E0_E1_SFT.md) |
| E2 and E3, first DPO and GRPO runs | | [Report](gsm8k/E2_E3_DPO_GRPO.md) |
| E4 to E6, group size and choice of questions | | [Report](gsm8k/E4_E6_SAMPLING.md) |
| E7 to E9, longer GRPO and a KL penalty | | [Report](gsm8k/E7_E9_RESULTS.md) |
| E10, five new GRPO runs | [Plan](gsm8k/E10_PLAN.md) | [Results](gsm8k/E10_RESULTS.md) |
| Official GSM8K test, used once | [Plan](gsm8k/OFFICIAL_TEST_PLAN.md) | [Results](gsm8k/OFFICIAL_TEST_RESULTS.md) |
| E11, why the answers got longer | | [Analysis](gsm8k/E11_ANALYSIS.md) |
| Speed and memory of optimizer steps | | [Benchmark](gsm8k/BENCHMARK.md) |

## calculator: one optional tool call

| Experiment | Plan | Results |
| --- | --- | --- |
| E12, supervised traces and GRPO with a calculator | [Plan](calculator/E12_PLAN.md) | [Results](calculator/E12_RESULTS.md), [diagnosis by template and seed](calculator/E12_DIAGNOSIS.md) |

## sql-generated: SQL tasks made by this project

| Experiment | Plan | Results |
| --- | --- | --- |
| E13, GRPO or only the correct samples | [Plan](sql-generated/E13_PLAN.md), [Kaggle runner](sql-generated/E13_RUNNER.md) | [Results](sql-generated/E13_RESULTS.md) |
| E14, more structures or more examples | [Plan](sql-generated/E14_PLAN.md) | [Results](sql-generated/E14_RESULTS.md) |

Background: [tasks and scoring](sql-generated/SQL_TASKS.md), [query verifier](sql-generated/SQL_VERIFIER.md), [probe before E13](sql-generated/SQL_PROBE.md), [checks of speed and of a 4B model on Modal](sql-generated/MODAL_CHECKS.md).

## sql-spider: a multi-turn SQL agent on public data

| Experiment | Plan | Results |
| --- | --- | --- |
| Main SQL experiment, GRPO or more SFT | [Plan](sql-spider/SQL_MAIN_PLAN.md), [commands](sql-spider/SQL_MAIN_RUN.md), [memory fix](sql-spider/SQL_MAIN_MEMORY.md) | [Results](sql-spider/SQL_MAIN_RESULTS.md) |
| Hidden schema, the model must look up the tables itself | [Plan](sql-spider/HIDDEN_SCHEMA_PLAN.md), [commands](sql-spider/HIDDEN_SCHEMA_RUN.md), [Modal and Colab](sql-spider/HIDDEN_SCHEMA_OTHER.md) | In progress |

Background: [Spider data and split](sql-spider/SPIDER_CHECK.md), [agent, reward and trainer](sql-spider/SQL_AGENT.md), [untrained references](sql-spider/SQL_BASELINES.md).
