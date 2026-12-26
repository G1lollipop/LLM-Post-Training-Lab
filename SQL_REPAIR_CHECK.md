# Second SQL check | Does the model learn to repair a failed query?

25 December 2026. **Proposal. Nothing was started, and no attempt was generated.** It needs the owner's yes to the hash of [`sql_repair_plan.json`](sql_repair_plan.json), and to one point: **the model writes the failed queries that it later sees in training.** Questions, databases and correct queries stay those of Spider.

**Why:** in the first check 238 of 672 sampled episodes began with a failed query. By the rule below, only 56 of them tried another query, and 8 ended right.

**What counts:** the last query that ran, if the model then ends with a reply without a call. So after an error the only way to a point is another query. All models get the same text:

> The last query you run is your answer. Only its result counts, and it must read a table. If it fails or is not the answer, run a better one. Then finish with a short reply without a call.

## Steps, one free Colab T4, about 1.5 to 2.5 hours

1. Memory test of the query process.
2. 8 supervised updates of 32 public questions, the first 256 of the first check.
3. Greedy scores on 100 held-out questions, for comparison.
4. One sampled attempt at each of 384 other training questions. Kept are first queries with an error that depends only on the query. **Fewer than 64: stop.**
5. 8 more updates. Up to half of the questions show the failed query, its real error, the public correct query and its result. The trace then ends with "Done." **Only the correct query and this reply are learned,** never the failed one.
6. Greedy scores, and 4 samples for each of the 100 questions.
7. One GRPO update with the 8 longest groups, for memory and time.

The times are from the first check. The GRPO update was never measured.

## Limits, fixed before the run

| Measured on the 100 questions | Go | First check, by the new rule |
|---|---:|---:|
| Another query after a failed first one | at least 60% | 23.5% |
| Sampled episodes that fail first and end right | at least 4% | 1.2% |
| The last query gives another result than the first one, or the first one failed and the last one ran | at least 10% | 3.4% |
| Greedy score | at least 40% | 44% |
| Groups of 4 with right and wrong answers | at least 25% | about 50% |
| Reserved memory in every step | at most 13 GiB | out of memory |
| Memory limit of the query process holds | yes | yes |

- **The limits did not change with the rule,** because the old answers give almost the same values under it.
- **For comparison:** the official 2B without examples tried another query after 24 of 42 failed ones (57%), repaired 4% of its episodes, and changed the result in 9%. So these limits ask for about as much as that model does.
- **Below a limit of the first three rows:** no further variant. RL is then reported without a claim about the tool.
- **More than 5% copied results** among the right answers: a further reward rule comes first.
- **The comparison is not clean:** the first check had 32 updates and 84 sampled questions in groups of 8. This one has 16 updates, 100 questions and groups of 4. The limits say whether RL has something to train on, not whether the corrections caused it.
- **The 100 questions were already scored** in the first check, and its results led to this design. They are not part of the second test of the main experiment.

- **An incomplete run is never a "go".** The report lists every part that is missing, failed or not whole.

## Start, only after the yes and a review

```
python sql_repair_check.py build check.py --approve PLAN_HASH
python sql_main_colab.py check.py FOLDER_FOR_THE_RUN --session sql-repair
python sql_repair_check.py report FOLDER_FOR_THE_RUN/s2-check
```

Every batch and update is copied to this computer, which must stay awake. After a stop the second command goes on, for at most two sessions of 4 hours. `python sql_repair_check.py switch off` leaves the corrections out here and in the main plan. Both plans then have new hashes and need a new yes.
