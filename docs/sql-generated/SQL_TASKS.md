# SQL tasks | Data for the next experiment

> **Used in [E13](E13_RESULTS.md) and [E14](E14_RESULTS.md).** The text below was written before any model saw the tasks.

The next experiment asks whether online GRPO is worth more than learning only from correct samples, when only the final answer can be checked. This is the data and the scoring for it. No model has seen any of it yet. After an independent review the tasks were generated again with new hashes, also before any model run.

The model gets a question and the table definitions, and answers with one SQLite `SELECT`. The answer is run on several small databases and must give the correct result on all of them.

| File | Content |
|---|---|
| `sql_structures.py` | 12 schemas, 93 query structures, the normalised skeleton |
| `sql_tasks.py` | Splits, questions, databases, prompt, and the two load functions |
| `sql_score.py` | `score(tasks, answers)`, the only place that uses the verifier |
| `sql_mutations.py`, `sql_audit.py`, `sql_equivalence.py` | Automatic wrong queries, how many of them are caught, and proofs for changes that are not wrong |
| `sql_tasks.json`, `sql_audit.json` | The fixed splits with hashes, and the audit counts |

## Format

A task is a dict: `id`, `structure`, `schema_name`, `schema` (`CREATE TABLE` text), `question`, `sql` (one correct query), `ordered`, `databases` (4 visible databases as `INSERT` text) and `set`. Evaluation tasks also have `hidden` (4 more databases). Training tasks never have that key.

- Answers contain only integers, text or NULL.
- Row order counts only if the question says "Sort". Every sort ends in a unique column, so there is one correct order.
- Questions state how to treat ties, duplicates, missing values and rows without a match.
- The correct result as a whole is never empty, NULL or a single 0 (single groups can have 0), so a query that finds nothing never scores. Totals over no rows therefore never occur, and it does not matter whether a query gives NULL or 0 for them.
- Column names are ignored. Column order and number count, and the prompt says so.

## Loading

```python
# With the folder src on the Python path
from sql_tasks import load_practice, load_final, messages
from sql_score import score

tasks = load_practice("online", seed=0)       # Also "warmup" with a seed, "dev_new" and "dev_seen" without.
prompt = messages(tasks[0])
results = score(tasks[:1], ["SELECT ..."])    # [{"score": 0, "status": "syntax_error"}]
```

- `load_practice` never returns final tasks. `load_final(name, final_evaluation=True)` is only for the final evaluation of finished models.
- Both compare the set with its saved hash. **A training seed needs a saved hash first:** add it to `SEEDS` in `sql_tasks.py` and run `python src/sql_tasks.py --write` before the first model run. Seeds 0 and 9001 (the [probe](SQL_PROBE.md)) have one now.
- A cloud job has no generator. `sql_score.load_file` lets it score practice and development tasks from a file, if the file and every set in it match their saved hashes. It refuses final sets.
- `messages` and `score` accept only tasks that a load function returned in the same process, with nothing changed. Unknown, altered or relabelled tasks raise an error.
- This guards against accidents. It keeps nothing secret, because the generator is public.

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

`python src/sql_tasks.py --check` rebuilds every set and compares it with the saved hashes (about 1.5 minutes). CI checks the split hashes and one complete set. The file also records the Python and SQLite versions it was made with.

**`final_new` mostly tests recombination, not 35 independent new skills.** A reviewer labelled each final structure before any model run. The labels are in `sql_tasks.json`, and results will be reported for each class.

| Class | Structures | Meaning, compared with training and development |
|---|---:|---|
| Near | 16 | One small change: a wrapper, a removed or flipped condition, other output, or one join more or less |
| Composition | 12 | Combines parts of two or more known structures |
| Departure | 7 | Needs an operation or a kind of condition that none of them has |

## Scoring

`score(tasks, answers)` returns `score` (1 or 0) and `status` for each answer. If the answer has exactly one code block, and it is unlabelled or labelled as SQL, only its content counts. Otherwise the whole answer must be SQL.

- It runs in a separate process: 512 MB of memory enforced by the operating system, 0.5 s per query, and 5 s per answer before the process is killed. The next answer gets a new process.
- `hidden=True` also requires the hidden databases to match. It refuses training tasks.
- **Only an answer can score 0.** Before the first answer to a task, its correct query must run on every database. A broken or slow task raises an error, whatever the answer is.
- The hash of `sql_verifier.py` is pinned. After any change to that file, scoring raises an error until someone checks the scores and updates the hash.

| Batch of 64 correct answers, one process | First time | Same tasks again |
|---|---:|---:|
| 16 tasks with 4 answers each, as in GRPO | 0.40 s | 0.35 s |
| 64 different tasks | 0.55 s | 0.34 s |
| 64 different tasks, with hidden databases | 0.90 s | 0.52 s |

Median of 7 runs, including the start of the process. Correct answers are the slowest normal case, because every database is used. 64 endless queries would take about 33 s, estimated from 8. Another program on the computer can double these times.

## Are wrong queries caught?

`sql_audit.py` changes each correct query and scores the result, for all 1,044 warm-up, development and final tasks. **The shares below describe these generated queries. They are not the error rate of a model,** which makes other mistakes, and many of the generated queries are similar to each other.

Each changed query falls into one of three classes:

- **Equivalent:** proven to give the correct result for every database in the domain below. Not counted.
- **Wrong:** at least one database shows a different result.
- **Unresolved:** no proof, and no difference on any database tried. These would widen a share to a range. There are none at the moment.

**Mistakes that the generator uses.** Missing filters, off-by-one bounds, wrong joins, `DISTINCT` removed or added (also inside `SUM` and `COUNT`), wrong aggregates, sort order, wrong values and negation. The generator picks databases that catch them and rejects a question when it cannot. The audit adds constant answers and empty results. All 13,660 are caught, in each of the 93 structures, **by construction**. The first four usable random databases would catch 96.2%.

**Mistakes that the generator never uses.** These are the fair test. The last two kinds were chosen before their result was known, and the tasks were not changed because of it.

| Kind | Wrong | Caught by the visible databases | Missed | Missed outside warm-up | Of these, hidden databases miss too |
|---|---:|---:|---:|---:|---:|
| Two mistakes from the list above | 5,640 | 99.9% | 8 | 6 | 1 |
| Wrong column: another column of the same table and type | 9,067 | **99.1%** | 78 | 62 | 29 |
| Wrong unit: counts the different values of a column instead of rows | 986 | **95.5%** | 44 | 32 | 9 |

So a wrong query can earn a reward in training. Counting different values is the weakest spot. "Wrong unit" only replaces `COUNT(*)`, and only with columns of one table. `sql_audit.json` has the numbers for each set, kind and structure. For final tasks it holds only counts, no queries.

**Proofs of equivalence.** All proofs hold for one domain: databases as the generator makes them, with whole numbers or NULL in INTEGER columns, text or NULL in TEXT columns, all constraints of the table definitions met, and a row for every foreign key. SQLite does not enforce this. An INTEGER column accepts 46.5, and then `> 46` and `>= 47` differ. The audit therefore checks every database it uses, and stops if one is outside the domain or contradicts a proof.

`sql_equivalence.py` rewrites both queries with seven rules that keep the result in this domain. If they become the same query, they are equivalent for every database in the domain. The rules only accept the query forms of our templates and their mutations. A change in any other form gets no proof, so without a visible difference it is unresolved. Among the mistakes that the generator uses, 1,680 changes are equivalent:

- `DISTINCT` added where rows or counted ids are already different (996).
- `JOIN` changed to `LEFT JOIN` where every row has a match or a later condition removes the others (528).
- `LIMIT 1` added to a result that always has one row (156).

An earlier version called a query equivalent when it agreed on 200 random databases. A reviewer found a database that showed one of them to be wrong. That case is now a test.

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

- **Most new structures are recombinations**, as the classes above show. Only `BETWEEN` and `LIKE` are new keywords.
- **The schemas share one shape.** They differ in topic, names, column order and number of tables, but each is a main table with an optional detail and parent table. "New schema" therefore means new words more than new design.
- **The English is templated.** Each structure has one wording. It is precise, but stiffer than real questions, and text values appear in quotes exactly as stored.
- **`final_new` uses training schemas** so that it measures new structures alone. No final set has both a new structure and a new schema.
- **Difficulty for the model is unknown.** The probe has to show how many tasks give both correct and wrong samples.
- **Weighting.** Tasks of one structure are not independent. Analyse by structure, as E12 did by template.
- The hashes depend on the random number functions of Python. They were made with 3.12, and loading fails if another version gives different tasks.
