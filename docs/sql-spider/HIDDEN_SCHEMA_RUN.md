# Hidden-schema experiment: commands of the full run

The rules are in the [plan](HIDDEN_SCHEMA_PLAN.md). **Only `start` uses GPU hours, and it needs the hash that the owner has approved.** Run everything from the root of the repository, at the commit that was approved.

```text
python src/sql_hidden_full.py show                                  # Approval hash and hours. Needs no login
python src/sql_hidden_full_kaggle.py start RUNS --approve HASH      # Submits the next session
python src/sql_hidden_full_kaggle.py status RUNS
python src/sql_hidden_full_kaggle.py download RUNS                  # After its end
```

`RUNS` is a folder outside the repository, always the same one. `start` is repeated once for each seed, after the `download` of the session before. It continues a seed that broke off, takes the next one after a finished one, and refuses in every unclear case. The Kaggle client is pinned in [requirements-kaggle.txt](../../requirements-kaggle.txt).

| | Hours |
|---|---|
| One seed, expected | 3.5 |
| One session: planned end, hard limit | 4.15, 4.25 |
| All sessions together, limit | 12.8 |

Kaggle must have 4.5 hours left before a new seed. A seed that goes on asks only for its rest and the same spare time.

- **`self` starts with a memory test** of one or two minutes, before its hours of sampling: one training pass over the longest episode that can happen. It changes nothing. If the memory is not enough, this arm ends at once and `grpo` goes on.
- **`download` shows how both arms ended**, and the end of the log after a crash. It shows no score.
- **Two crashes of an arm at the same place stop further starts.** Look for the cause, then repeat with `--reason TEXT`.
- **The next session goes on from the output with the most saved work.** A session that trained nothing only counts its time.
- **A seed on [another machine](HIDDEN_SCHEMA_OTHER.md)** has the folder `RUNS/seed-N`. Kaggle then leaves it out, and `add` takes its result from there. Its code must have the same hashes, and the report names the machine of every run.

## Scoring on the local card

```text
python src/sql_hidden_score.py setup SCORES --models DIR --spider DIR --evaluator DIR
python SCORES/code/sql_hidden_score.py add SCORES RUNS              # After each seed, or once at the end
python SCORES/code/sql_hidden_score.py lock SCORES                  # Refuses until all 3 seeds have both arms
```

**Run `setup` right after the approval, from the same commit.** It copies the code, and all later commands use this copy, so later commits change nothing.

**Spider test can be opened only once, so `lock` checks everything before:** the hashes of all models, databases and suites, that every run is the one of its seed and arm, and that every adapter loads. This takes less than a minute and no GPU. Two things stop the way to the scores until somebody writes a reason, which the report shows:

- a run whose training failed or that has fewer updates than planned, two arms of a seed from different machines, or code other than that of the training: `lock SCORES --reason TEXT`
- another number of test questions than 1,145. The scoring then stops before the first answer: `accept SCORES test --reason TEXT`

Then double-click `CONTINUE.cmd` in `SCORES`, or `CONTINUE-HIDDEN.vbs` for a start without a window, with its output in `hidden.log`. **`PAUSE.cmd` ends it at any moment and frees the GPU.** The same start goes on without losing a finished batch. The job uses 2 cores at low priority. At the end it writes `report.json` with both verdicts.

## Rehearsal

```text
python src/sql_hidden_full_dry.py whole A --models DIR --spider DIR
python src/sql_hidden_full_dry.py broken B --models DIR --spider DIR
python src/sql_hidden_full_dry.py compare A B
```

It runs the real archive, session, processes and files on the CPU, with a tiny random model, scripted answers and fewer updates. `broken` needs three sessions: in the first one a card fails and the other arm runs out of time, the second one is killed as a whole, the third one ends. Both ways must give the same weights. Each takes one to two minutes.
