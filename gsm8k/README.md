# Scripts of the GSM8K experiments

Each script here belongs to one finished step, and no experiment in `src/` uses it. Code that several experiments share is in [`src/`](../src/README.md), also the shared GSM8K code: data, scorer, SFT, GRPO and evaluation. E10 and the official test are there too, because they record hashes of their files.

Run the scripts from the root of the repository, for example `python gsm8k/plot_summary.py`. [Run it again](../docs/REPRODUCE.md#commands-of-each-experiment) links the full commands. Most scripts need local answers or adapters that are not public.

| Step | Files |
| --- | --- |
| E2, DPO | `train_dpo`, `report_dpo` |
| E3, short GRPO | `report_grpo` (the training is `src/train_grpo.py`) |
| E4 and E5, group size and sampling | `sample_groups`, `report_groups`, `replay_sampling` |
| E6, sampling during GRPO | `run_e6`, `report_e6` |
| E7 to E9, the overnight run | `run_night`, `repeat_control`, `audit_states`, `report_night` |
| E11, longer answers | `e11_analysis`, `e11_detectors` |
| Charts, from the committed files in `reports/` | `plot_summary`, `plot_night` |
| Speed of the optimizer steps, synthetic data | `benchmark` |
| Publishing the GSM8K adapters on Hugging Face | `publish_adapters` |
