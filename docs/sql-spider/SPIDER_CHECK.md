# Spider 1.0 | CPU check of the public data

25 December 2026. No model was run. All counts: `spider_check.json`. Split: `spider_split.json`. Findings first.

1. **Spider is usable as planned, with the exclusions below.** Of 11,840 correct queries, 3 fail (all in train), none times out, and 16 return more than 10,000 rows.
2. **Largest problem: one small database is a weak judge.** The official test suites, with many databases per question, cover dev but **not train and not test**. Of simple changes to the dev queries, these suites reject 2,599, and Spider's single database accepts 365 of those (14%). This share depends on the mix of changes: it is 9% without "DISTINCT added", and 13.9% without the extra-column, no-rows and both `DISTINCT` changes. It is not the error rate for a model's answers. So RL can reward wrong queries, and a test score is single-database accuracy, not the official metric. I suggest generating extra databases for the RL part first.
3. **`soccer_1` is also in BIRD dev**, as `european_football_2` (98% of its columns), which the research report missed.
4. **`train_others.json` (1,659 questions) is useless here:** its 6 databases have no rows. Nor has `music_2` in train (100 questions).
5. **Some labels are wrong:** 3 of 40 items read by hand, and 2 more are debatable. Most queries also have two wordings, so train has fewer tasks than questions.

| | Train | Dev | Test |
|---|---:|---:|---:|
| Questions / different queries | 7,000 / 3,981 | 1,034 / 564 | 2,147 / 1,187 |
| Databases (median rows in one) | 140 (42) | 20 (40) | 40 (37) |
| Query fails / times out / over the row limit | 3 / 0 / 6 | 0 / 0 / 2 | 0 / 0 / 8 |
| Empty / empty or one row of only NULL and 0 | 254 / 329 | 49 / 75 | 54 / 76 |
| Open result: depends on the stored row order | 265 | 38 | 84 |
| Of these, with `LIMIT` / only the order of tied rows | 110 / 149 | 20 / 14 | 19 / 61 |
| Tokens of schema + question: median / longest | 223 / 1,791 | 206 / 702 | 166 / 804 |

No database is in two splits, but 1 dev and 3 test databases share at least half of their columns with a training database. 10 training questions repeat in their database, and none in dev or test. Tokens are without system prompt and tool text. 95% have at most 852, 680 and 755.

## Split of the training databases

| Part | Databases | Questions | Different queries | Easy / medium / hard / extra |
|---|---:|---:|---:|---|
| Supervised | 35 | 1,506 | 853 | 24 / 40 / 21 / 15% |
| RL | 72 | 3,637 | 2,057 | 26 / 40 / 20 / 14% |
| Held out | 30 | 1,133 | 681 | 23 / 41 / 21 / 15% |

- **Sizes:** 32 supervised updates of 32 traces need about 1,000 questions. RL gets the most, because the control with equal extra supervised training must use the same databases.
- **Assignment:** databases with the same name up to a number, or with half of the smaller one's columns in common, stay together. A hash of the family name decides the part. Only one salt was tried. Difficulty (official definition) was not used.

**Excluded from every part: 724 questions.** The rule was fixed before any model is scored. Reasons can overlap.
- 329: empty result, or one row with only NULL and 0, because a query that finds nothing would be right. 265: open result.
- 94: database is in BIRD dev (`formula_1`, `soccer_1`). 39: same question text in dev or test. 10: repeated question. 9: query fails or passes a limit.
- Wrong labels stay in, because no rule finds them. Dev and test keep every question.

**Hand sample** of 40 random usable items, which gives no error rate:
- Wrong: `train-4467` asks for people older than average but uses the age of the friend. `train-5956`, "visited at most once", leaves out 5 attractions without visits. `train-4676`, "fewest members", ignores 22 departments without members.
- Debatable: `train-5661`, "each product", leaves out 5 products without orders. `train-6859` groups by airport name, and 13 names belong to several airports.

## How results are compared

| | Our rule | Official evaluator |
|---|---|---|
| Row order | Counts if the correct query has `ORDER BY` outside all brackets | Counts if "order by" is anywhere in it |
| Duplicates | Count | Count, but by default every `DISTINCT` is first removed from both queries |
| Column order | Free, but the same for all rows. Names are ignored | Same |
| Numbers | 1 = 1.0. Fractions are rounded to 12 digits | 1 = 1.0, but can fail in mixed rows. Fractions exact |
| NULL, text | NULL equals only NULL. Text is exact, with case and spaces. "1" is not 1 | Same. Drops invalid bytes, we replace them |
| Both empty | Column count must match | Always equal |

- Both rules accept all 1,562 correct queries tried, except one that passes our row limit without its `DISTINCT`.
- **5,292 changed train queries:** we accept 1,285, the official default 1,417, and the official rule with `DISTINCT` kept 1,325. Those last 40 are empty results with another column count. Of 536 harmless changes we accept all, and the official rule rejects 8 because a count is a float.
- **Report the official evaluator's score too**, but give it only answers that passed our read-only check. It opens databases with write access, a `DROP TABLE` answer really deletes the table, and its time limit does not stop a query (both tested).

## Runner and its limits

`spider_sql.Runner` reuses `sql_verifier.py` (text checks, action filter) and `sql_score.py` (process, memory limit). Files open read-only, and writes, `ATTACH`, `PRAGMA` and extensions are refused. Limits: 5 s, 10,000 rows, 2 MB of results, 4,000 bytes of SQL, 512 MB. About 42,000 damaged queries caused no crash, and on 60,000 random tables our comparison agreed with the official one. "Open result" is a lower bound from five copies with other row orders. A search for the column order that gives up is reported as `undecided`. On the correct queries with shuffled rows and columns none did, and the slowest took 0.1 s. **Before any training:** test the memory limit and the runner on Kaggle Linux. `random()` is allowed in answers. **For final scoring use `Runner(max_rows=FINAL_ROWS)`, 25,000 rows:** 2 correct queries of dev and 8 of test pass the normal limit and would stop the scoring with an error. With 25,000 all of them run (tested). `load` refuses dev and test unless `final_evaluation=True`.

## Source, license, reproduction

Downloaded on 25 December 2026 without a login. Size in bytes and SHA-256:
- [spider_data.zip](https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view) from the [Yale page](https://yale-lily.github.io/spider): 205,800,266, `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`
- [testsuitedatabases.zip](https://drive.google.com/file/d/1mkCx2GOFIqNesD4y8TDAO1yX1QZORP5w/view) from the [evaluator](https://github.com/taoyds/test-suite-sql-eval) (commit `e97acc5`): 1,269,456,098, `9ec24ea8debc6bd04abfe137b5f1a739b5a8836f32c0464e4dfc94eb7f41da96`

A [second copy](https://huggingface.co/datasets/cllm/spider) has the same 918 shared files (size and CRC) and identical test questions. Put both files into `.data/spider/download/`, which git ignores, and set `$env:SPIDER_DIR = "$PWD\.data\spider"` in the root of the repository. Without it the scripts look in `src/.data/spider`. The evaluator needs `sqlparse`. Tokenizer: Qwen/Qwen3.5-2B-Base, commit `b1485b2`. Run `python src/spider_data.py --prepare`, then `--suites`. Then run `src/spider_check.py` with `counts`, `rules` and `suites` (see `--help`). **Credit:** Yu et al., [EMNLP 2018](https://aclanthology.org/D18-1425/), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Traces need the same credit and license.
