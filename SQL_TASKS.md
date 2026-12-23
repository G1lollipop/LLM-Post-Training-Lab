# SQL tasks | Data for the next experiment

The next experiment asks whether online GRPO is worth more than learning only from correct samples, when only the final answer can be checked. This is the data and the scoring for it. No model has seen any of it yet.

The model gets a question and the table definitions, and answers with one SQLite `SELECT`. The answer is run on several small databases and must give the correct result on all of them.

| File | Content |
|---|---|
| `sql_structures.py` | 12 schemas, 93 query structures, the normalised skeleton |
| `sql_tasks.py` | Splits, questions, databases, prompt. `load(name, seed)` returns a task set |
| `sql_score.py` | `score(tasks, answers)`, the only place that uses the verifier |
| `sql_mutations.py`, `sql_audit.py` | Automatic wrong queries and how many of them are caught |
| `sql_tasks.json`, `sql_audit.json` | The fixed splits with hashes, and the audit results |

## Format

A task is a dict: `id`, `structure`, `schema_name`, `schema` (`CREATE TABLE` text), `question`, `sql` (one correct query), `ordered`, `databases` (4 visible databases as `INSERT` text) and `set`. Evaluation tasks also have `hidden` (4 more databases). Training tasks never have that key.

- Answers contain only integers, text or NULL.
- Row order counts only if the question says "Sort". Every sort ends in a unique column, so there is one correct order.
- Questions state how to treat ties, duplicates, missing values and rows without a match.
- The correct result is never empty, NULL or a single 0, so a query that finds nothing never scores.
- Column names are ignored. Column order and number count, and the prompt says so.

## Splits

Structures are compared by a coarse skeleton that ignores table, column and alias names, values, the kind of comparison, the choice of `SUM`, `MIN` or `MAX`, and the sort direction. All 93 skeletons differ. Within each difficulty family a hash of the skeleton decides the split, so nobody chose it by hand.

| Set | Structures | Schemas | Tasks | Use |
|---|---|---|---:|---|
| `warmup` | 46 training | 6 training | 276 per seed | Supervised start, 6 per structure |
| `online` | the same 46 | 6 training | 1,104 per seed | Practice, 24 per structure. Shares no question with `warmup` |
| `dev_new` | 12 others | 6 training | 72 | Development: new structure |
| `dev_seen` | 46 training | 2 others | 92 | Development: new schema |
| `final_new` | 35 others | 6 training | 420 | **Final: new structure**, 12 per structure |
| `final_seen` | 46 training | 4 others | 184 | **Final: new schema**, 4 per structure |

| Family | Train | Dev | Final | Examples |
|---|---:|---:|---:|---|
| One table, rows | 8 | 2 | 7 | filter, missing values, distinct, sort, top n |
| One table, grouped or counted | 8 | 2 | 7 | count, group, having |
| One table, nested | 6 | 1 | 4 | largest per group, rank, second value |
| Join | 10 | 3 | 8 | join with total, left join with zeros, having |
| Two tables, nested | 6 | 2 | 4 | anti-join, one kind but not another |
| Three tables | 8 | 2 | 5 | totals over two joins, "each of its" |

`python sql_tasks.py --check` rebuilds every set and compares it with the saved hashes (about 1.5 minutes). CI checks the split hashes and one complete set.

## Scoring

`score(tasks, answers)` returns `score` (1 or 0) and `status` for each answer. One code block is unwrapped. Otherwise the whole answer must be SQL.

- It runs in a separate process: 512 MB of memory enforced by the operating system, 0.5 s per query, and 5 s per answer before the process is killed. The next answer gets a new process.
- `hidden=True` also requires the hidden databases to match. It refuses training tasks.
- A failing correct query or a changed verifier raises an error, so it cannot look like a wrong answer.

| Batch of 64 answers, one process | Time |
|---|---:|
| All correct (slowest normal case, every database is used) | 0.32 s |
| Half correct | 0.26 s |
| All correct, with hidden databases | 0.49 s |
| All endless queries (estimated from 8) | about 33 s |

Median of 7 runs, including the start of the process. Another program on the computer can double these times.

## Are wrong queries caught?

`sql_audit.py` changes one thing in each correct query and scores the result, for all 1,044 warm-up, development and final tasks. It covers missing filters, off-by-one bounds, wrong joins, `DISTINCT`, wrong aggregates, sort order, wrong values, negation, a constant answer and an empty result.

| Wrong queries | Count | Caught by the 4 visible databases | With 4 unselected random databases |
|---|---:|---:|---:|
| One mistake | 13,417 | **100%** | 96.8% |
| of these, off-by-one | 1,863 | 100% | 85.1% |
| Two mistakes | 5,649 | **99.8%** | 97.9% |

**The 100% is by construction.** The generator picks databases that catch these mistakes and rejects a question when it cannot. So the share is 100% for each of the 93 structures. The queries with two mistakes are the fairer test, because the generator never uses them. 11 of 5,649 passed: 10 return only the first two rows of a result that rarely has three, and one combines two unusual mistakes.

**Equivalent changes.** 1,656 changes did not alter the meaning and are not counted. They also gave the correct result on 200 other databases. `sql_audit.json` lists them for each structure. There are only three kinds:

- `DISTINCT` added where rows are already unique (87 structures).
- `JOIN` changed to `LEFT JOIN` where a later condition removes the extra rows, or where every row has a match (35 structures).
- `LIMIT 1` added to a result that always has one row (14 structures).

## Examples

All six are training structures on training schemas.

1. List the id of every book whose genre is not 'poetry' and whose prize year is known (not NULL).
   `SELECT book_no FROM books WHERE genre <> 'poetry' AND prize_year IS NOT NULL`
2. For each specialty in the table, return the specialty and how many of its doctors have a number of weekly hours that is at most 34. Include a specialty where this count is 0.
   `SELECT specialty, SUM(CASE WHEN weekly_hours <= 34 THEN 1 ELSE 0 END) FROM doctors GROUP BY specialty`
3. Consider only the fields whose area in hectares is less than 15. List all pairs of different fields among them that have the same soil type. Return the two values of label, the alphabetically earlier one first, with each pair once.
   `SELECT a.label, b.label FROM fields AS a JOIN fields AS b ON a.soil = b.soil AND a.label < b.label WHERE a.hectares < 15 AND b.hectares < 15`
4. Take the loans whose destination is 'Dublin'. Sort them by length in weeks from smallest to largest, breaking ties by loan id from largest to smallest. For the first 4 in this order, return the loan id and the title of the painting.
   `SELECT loans.loan_id, paintings.title FROM loans JOIN paintings ON loans.painting_id = paintings.painting_id WHERE loans.destination = 'Dublin' ORDER BY loans.weeks ASC, loans.loan_id DESC LIMIT 4`
5. List the id of every team that has at least one injury but no injury whose body part is 'foot'.
   `SELECT teams.team_id FROM teams WHERE teams.team_id IN (SELECT injuries.team FROM injuries) AND teams.team_id NOT IN (SELECT injuries.team FROM injuries WHERE injuries.body_part = 'foot')`
6. For every chain whose country is 'Italy', return its id and the number of bookings of all its hotels. Include chains without any bookings, with the number 0.
   `SELECT chains.chain_id, COUNT(bookings.booking_id) FROM chains LEFT JOIN hotels ON hotels.chain_id = chains.chain_id LEFT JOIN bookings ON bookings.hotel_id = hotels.hotel_id WHERE chains.country = 'Italy' GROUP BY chains.chain_id`

## Known limits

- **New structures are recombinations.** Most final structures reuse parts seen in training, such as a known join with a different aggregate. Some are close to a training structure, for example `leaf_extreme` and `leaf_extreme_per_main`. Only `BETWEEN` and `LIKE` are new keywords.
- **The schemas share one shape.** They differ in topic, names, column order and number of tables, but each is a main table with an optional detail and parent table. "New schema" therefore means new words more than new design.
- **The English is templated.** Each structure has one wording. It is precise, but stiffer than real questions, and text values appear in quotes exactly as stored.
- **`final_new` uses training schemas** so that it measures new structures alone. No final set has both a new structure and a new schema.
- **Difficulty for the model is unknown.** The probe has to show how many tasks give both correct and wrong samples.
- **Weighting.** Tasks of one structure are not independent. Analyse by structure, as E12 did by template.
- The hashes assume Python 3.12, because they depend on its random number functions.
