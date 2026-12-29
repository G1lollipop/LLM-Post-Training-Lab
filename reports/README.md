# Result files

Small files with the numbers behind the pages. They have counts, scores and hashes, but no raw answers, no adapters and no training logs.

| Kind | Files |
| --- | --- |
| **Results** | `*_results.json`: one file for each experiment. The main SQL experiment has three, for [Spider dev](sql_main_results.json), the [second test](sql_main_held_out_results.json) and the [untrained references](sql_baselines_results.json), and [`sql_main_training.json`](sql_main_training.json) with the time of every run |
| **Simulations** | `*_simulation.json`: made **before** a run, with assumed spreads and no model. They show how large a gain the planned number of seeds and questions can find, and how often the decision rule is wrong. The plans quote them, and tests compare them with the code |
| **Later analyses, exploratory** | [`e12_diagnosis.json`](e12_diagnosis.json) (which templates moved E12), [`sql_main_retries.json`](sql_main_retries.json) (why the SQL models do not try again) |
| **Checks** | [`e12_probe.json`](e12_probe.json) (the original model and SFT-3000 with the calculator, before E12), [`e11_labels.json`](e11_labels.json) (100 answers labelled by hand, to measure the error of the E11 detectors), [`sql_audit.json`](sql_audit.json) (how many wrong queries the scorer of the generated SQL tasks catches), [`sql_hidden_pilot.json`](sql_hidden_pilot.json) (the pilot of the hidden-schema experiment, with every gate) |
| **Inputs of the [hidden-schema plan](../docs/sql-spider/HIDDEN_SCHEMA_PLAN.md)** | [`sql_hidden_baselines.json`](sql_hidden_baselines.json) (untrained models), [`sql_hidden_memory.json`](sql_hidden_memory.json) (memory), [`spider_copies.json`](spider_copies.json) (a test of a stricter judge, which the plan does not use) |
| **Charts** | [`results_summary.svg`](results_summary.svg), [`night_curves.svg`](night_curves.svg), [`sql_main_results.svg`](sql_main_results.svg): each drawn by a `plot_*.py` script from the files here |
