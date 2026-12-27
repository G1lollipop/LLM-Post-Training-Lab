# Main SQL experiment | Commands

Only after the owner has approved the hash of [SQL_MAIN_PLAN.md](SQL_MAIN_PLAN.md). `HASH` is what `python src/sql_main.py show` prints. All commands use the same commit from the first start to the last run, because a store refuses other code.

**To start again after a change of the code:** a new checkout of `main` and a new, empty folder, here `D:\Workspace\sql-main-2`. Never point it at the old folder. The new code has its own kernel names, so the old kernels can stay. The approved hash is still valid as long as `sql_main.py show` prints it.

The commands are for a checkout with the folder `src/`. A checkout from before the move, such as that of the runs that have started, has the files in its root: leave out `src/` there, and do not change to a newer commit.

```powershell
# With a separate Python that has requirements-kaggle.txt, numpy and filelock
python src/sql_main_kaggle.py start D:\Workspace\sql-main-2 --approve HASH --e13-done
python src/sql_main_kaggle.py download D:\Workspace\sql-main-2     # After its end. `status` shows it. Then `start` again goes on
# With the usual Python: seed 205 on Colab, and the baselines
python src/sql_main.py build s205.py --approve HASH --place colab --lanes s205-sft,s205-grpo,s205-same
python src/sql_main_colab.py s205.py D:\Workspace\sql-main-2\store
python src/sql_baselines.py setup D:\Workspace\sql-baselines-2 --from D:\Workspace\sql-baselines
```

- **Kaggle:** the kernels are private, and the output of a command never names the account. If the first session ends within about 1.5 hours, the first test did not pass. `download` says why.
- **If a start gives an error,** repeat it. After a clear refusal it starts again. After an unclear answer it starts nothing: look at your kernels on the Kaggle website, and only if the session is not there an hour later, use `--never-started part-N`. Kaggle sometimes denies the status of kernels that exist, for about an hour. That is never taken as proof.
- **Seed 205 on Kaggle instead of Colab:** `start ... --lanes s205-sft,s205-grpo`, and then `--lanes s205-same`. The runs go on from their last copy on this computer, which goes along in a private dataset.
- **Colab:** this computer must stay awake. The same command goes on after a lost runtime.
- **Moves:** a resumed run first repeats its last update and stops if the weights differ by more than 2% of it. Other cards, code, plans or packages are refused. Never start one run in two places.
- **Scores:** `sql_main_score.py setup`, `add`, `CONTINUE.cmd`, `lock`, `CONTINUE.cmd`, `report`. See the start of that file.
