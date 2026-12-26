# Main SQL experiment | Commands

Only after the owner has approved the hash of [SQL_MAIN_PLAN.md](SQL_MAIN_PLAN.md). `HASH` is what `python sql_main.py show` prints. All commands use the same commit from the first start to the last run, because a store refuses other code.

```powershell
# With a separate Python that has requirements-kaggle.txt, numpy and filelock
python sql_main_kaggle.py start D:\Workspace\sql-main --approve HASH --e13-done
python sql_main_kaggle.py download D:\Workspace\sql-main     # After its end. `status` shows it. Then `start` again goes on
# With the usual Python: seed 205 on Colab, and the baselines
python sql_main.py build s205.py --approve HASH --place colab --lanes s205-sft,s205-grpo,s205-same
python sql_main_colab.py s205.py D:\Workspace\sql-main\store
python sql_baselines.py setup D:\Workspace\sql-baselines-2 --from D:\Workspace\sql-baselines
```

- **Kaggle:** the kernels are private, and the output of a command never names the account. If the first session ends within about 1.5 hours, the first test did not pass. `download` says why.
- **If a start gives an error,** repeat it. It first asks Kaggle whether the session exists, so nothing starts twice.
- **Seed 205 on Kaggle instead of Colab:** `start ... --lanes s205-sft,s205-grpo`, and then `--lanes s205-same`. The runs of one lane go one after the other, and two lanes run at once.
- **Colab:** this computer must stay awake. The same command goes on after a lost runtime.
- **Moves:** a resumed run first repeats its last update and stops if the weights differ by more than 2% of it. Other cards, code, plans or packages are refused. Never start one run in two places.
- **Scores:** `sql_main_score.py setup`, `add`, `CONTINUE.cmd`, `lock`, `CONTINUE.cmd`, `report`. See the start of that file.
