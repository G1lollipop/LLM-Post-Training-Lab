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

Kaggle must have 4.5 hours left before a start.

## Scoring on the local card

```text
python src/sql_hidden_score.py setup SCORES --models DIR --spider DIR --evaluator DIR
python src/sql_hidden_score.py add SCORES RUNS                      # After each seed, or once at the end
python src/sql_hidden_score.py lock SCORES                          # Refuses until all 3 seeds have both arms
```

**Run `setup` right after the approval, from the same commit.** It copies the code, so later commits cannot change it. `lock` refuses other code than that of the training, except with a written `--reason`, which the report shows.

Then double-click `CONTINUE.cmd` in `SCORES`, or `CONTINUE-HIDDEN.vbs` for a start without a window, with its output in `hidden.log`. **`PAUSE.cmd` ends it at any moment and frees the GPU.** The same start goes on without losing a finished batch. The job uses 2 cores at low priority. At the end it writes `report.json` with both verdicts.

## Rehearsal

```text
python src/sql_hidden_full_dry.py whole A --models DIR --spider DIR
python src/sql_hidden_full_dry.py broken B --models DIR --spider DIR
python src/sql_hidden_full_dry.py compare A B
```

It runs the real archive, session, processes and files on the CPU, with a tiny random model, scripted answers and fewer updates. `broken` needs three sessions: in the first one a card fails and the other arm runs out of time, the second one is killed as a whole, the third one ends. Both ways must give the same weights. Each takes one to two minutes.
