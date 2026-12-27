# One-time evaluation on the official GSM8K test split

Proposed on 21 December 2026. **The final run finished on 21 December 2026.** The [experiment log](../EXPERIMENTS.md#official-gsm8k-test-split) has the results. The text below is the plan as approved before the run.

[`official_test_plan.json`](../../src/official_test_plan.json) holds the same choices in machine-readable form. Its SHA-256, with LF line endings, is `2dbf92fa545522fdeb38cb7ac0562d6a0243e5b3bc1ee96ec608afe9ecf6faa3`. A CI test compares the two files. Every job records the hash and refuses to continue if the plan or code changes.

**Question.** On the 1,319 official test questions, do the five E10 GRPO models still beat SFT-3000?

These are the same five trained models as in E10. The test measures whether their gain holds on the official questions. It adds no new training runs.

## Models

| Name | Role |
|---|---|
| `original` | Qwen3.5-0.8B at revision `2fc06364715b967f1860aea9cf38778875588b17`, no adapter |
| `sft-3000` | Reference |
| `grpo-seed-43` to `grpo-seed-47` | The five E10 runs at step 64. Their mean is the GRPO result |
| `grpo-e8-seed-42` | The published E8 adapter at step 64. Descriptive, so its public card can carry a test score. It never enters the five-run mean |

The JSON file pins every adapter by SHA-256. The original model loads through the same code as the others, and then the adapter is removed. A test checks that the remaining weights and outputs equal the plain base model.

## Data

- **File:** `grade_school_math/data/test.jsonl` from `openai/grade-school-math` at commit `3101c7d5072418e28b9008a6636bde82a006892c`, the commit already used for the train file.
- **Pin:** Git blob `e4c2ff4942b9a78bd74f04141224c11e28d12dc9`, 749,738 bytes. Both come from the GitHub tree API, which returns no file contents.
- **Rows:** every row is scored, in file order. The published size is 1,319. I have not checked that count, because it needs the contents. The report gives the actual count.
- **Gold answers:** the existing strict parser reads them. It reads all 7,473 train answers. If it fails on a test answer, one fixed fallback removes `$` and commas after `####`. If that also fails, the row counts as wrong for every model and the report gives the number of such rows.

**Access.** Each job downloads the file into memory inside the approved run and checks the pin. The code never prints it or writes it to disk. The download function refuses to work without the approval marker that the runner sets for the final stage. The model answers stay on the private Modal volume, because they can repeat parts of the questions.

**Overlap check.** The report counts test questions that match a train question exactly, or closely reword one: word-trigram Jaccard similarity of at least 0.5, ignoring numbers. This is the E10 rule, which flagged 12 of 3,065 train questions. It compares against the whole train file, and separately against the 4,152 rows used to train these models. It is descriptive and removes no row. The report also gives the primary change without the flagged rows.

## Generation

All models use prompt v3, thinking off, greedy decoding, a 384-token cap, batches of 64, BF16, the E10 container image and one Modal A10 per model. A job stops before opening the test file if the GPU or a package version differs from E10. The E10 generation code is imported unchanged, and the runner checks its hashes against the recorded E10 run.

## Metrics

- **Primary, strict:** the last non-empty line must be `#### <number>` and the number must match. This is the score used throughout the project.
- **Secondary, lenient:** the last well-formed number anywhere in the answer must match. This is the existing `parse_fallback`, unchanged. It skips fractions and numbers attached to letters.
- **Beside accuracy:** valid final lines, capped answers, total and mean tokens, and correct answers per 1,000 tokens.

I checked the lenient parser on the saved E10 development answers only (6 models, 2,304 questions each). Whenever the strict line is valid, both parsers return the same number. On the 2,048 fresh questions the lenient score adds 0 to 3 correct answers per model, and the mean GRPO gain is +6.16 points instead of +6.09. For the original model it adds 4 on the old 192 questions (66 to 70). Its known weakness is an invalid ending: it reads `11:00` as 0, and it can take an earlier number when the answer ends in a fraction or is cut off.

## Comparisons

| Comparison | Interval | Reading |
|---|---|---|
| **Primary:** mean of five GRPO runs minus SFT-3000 | 95%, E10 method | E10 verdict wording |
| Secondary: SFT-3000 minus original | 97.5%, questions only | Higher, lower or no clear difference |
| Secondary: mean of five GRPO runs minus original | 97.5%, E10 method | Higher, lower or no clear difference |

The E10 method combines variation between questions and between training runs. Its verdicts are:

| 95% interval | Verdict |
|---|---|
| Entirely above 0 | Replicated |
| Entirely below 0 | Worse than SFT-3000 |
| Includes 0, upper end below +2 points | A useful gain is ruled out |
| Anything else | Inconclusive |

**Multiple comparisons.** One primary comparison decides the verdict, so it needs no adjustment. The two secondary intervals use a Bonferroni correction: 97.5% each, for a joint error rate of at most 5%. Everything else is descriptive and supports no claim of significance: lenient scores, single seeds, McNemar tests, the E8 adapter and the overlap check.

SFT-3000 is one training run. Its interval against the original model does not cover variation between SFT runs.

## Expected precision

| Comparison | Expected half-width | Basis |
|---|---:|---|
| GRPO minus SFT-3000 | ±1.9 points | 4,000 random subsets of 1,319 from the E10 questions |
| SFT-3000 minus original | about ±3.4 points | Outcome changes on the old 192 questions |
| GRPO minus original | about ±3.1 points | Outcome changes on the old 192 questions |

The last two rows pair laptop scores for the original model with A10 scores, for planning only. On those 192 questions the differences were about 10 and 13 points, far larger than the half-widths.

`python src/official_test_report.py simulate` runs the primary rule with the variation measured in E10: 18% of outcomes change against SFT-3000 and two runs disagree on 15%. [`official_test_simulation.json`](../../reports/official_test_simulation.json) has every scenario.

| True mean gain | Chance of "replicated", spread between seeds 0 / 0.5 / 1 point |
|---:|---:|
| 0 | 1.9% / 2.1% / 2.1% |
| +2 points | 50% / 47% / 43% |
| +3 points | 87% / 84% / 77% |
| +4 points | 99% / 98% / 96% |
| +6.09 points (the E10 result) | above 99.9% in all three |

The five E10 changes had a standard deviation of 0.46 points, no more than question noise alone would produce. If the gain on test questions is only 2 points, this evaluation will miss it about half the time.

## Reporting rules

- **No early looks.** Jobs save answers without scores and print timing only. All models are scored together, after the last one finishes.
- **Everything is published.** The README and experiment log will report all eight models and all three comparisons, whatever the outcome.
- **Nothing changes because of the result.** No model, checkpoint, prompt or parser is trained, selected or changed based on test results.
- **The split is used once.** It is not reused for later development. The run ID is fixed as `final-1`, so repeating the command resumes the same run.
- **Failures.** An interrupted job resumes with its finished batches. If a model cannot finish, the evaluation is reported as incomplete, with no verdict. If the code must change after the run starts, that needs a new reviewed plan, and the reason is published.

**Limits to state with the result**

- The base model may have seen GSM8K test questions during pretraining. This could raise every score. The overlap check cannot detect it.
- The scores use this prompt, a strict final line, a 384-token cap and zero-shot greedy decoding. They are not directly comparable with published GSM8K numbers.
- The verdict covers this recipe and one SFT-3000 checkpoint.

## Cost and time

E10 measured about 23.4 s per batch of 64 on an A10 at $1.15 per hour. The test split needs 21 batches per model.

| Stage | Expected | Enforced ceiling |
|---|---:|---:|
| Rehearsal, 128 old training questions, all eight models | about 10 GPU minutes, $0.20 | $3.05 |
| Final run, all eight models | about 1.2 GPU hours, 35 to 40 minutes with two jobs at once, $1.35 | $4.80 |

The ceiling assumes that every model uses its full time cap (15 minutes, or 5 for the rehearsal), three attempts with 210 s of overhead each, and 2 minutes for the report. It bills CPU and memory at their upper limits. The runner enforces these limits across restarts. The image layer build is not included and should cost cents.

**Free credit.** On 21 December 2026 both ceilings together, $7.85, fit in the unused part of the monthly free Modal credit. Other apps in the workspace use the same credit, so run `modal billing summary` again before approving.

## Run it

**Do not run this without the owner's approval.** Use a clean checkout of the merged commit. The commands read the E8 adapter from the main checkout's `results/`.

**Upload:** only the published E8 adapter, three files and 22 MB, goes to the private volume `llm-lab-e10-inputs`. SFT-3000 and the base model are already there, and the five E10 adapters are on `llm-lab-e10-runs`. Both volumes are mounted read-only. Modal also receives the Python files, the two plan files and the E10 question hashes.

```powershell
# 0. The launcher needs the project packages and the pinned Modal client in one environment.
uv pip install --python .venv\Scripts\python.exe -r requirements-modal.txt

# 1. Upload the E8 adapter. Done on 21 December 2026.
foreach ($file in 'adapter_model.safetensors', 'adapter_config.json', 'progress.json') {
    uvx --python 3.12 modal@1.7.1 volume put llm-lab-e10-inputs "results/overnight/20261218T0610Z/control/step-64/$file" "/results/e8/step-64/$file"
}

# 2. Rehearse the whole path on old training questions. This cannot open the test file.
.\.venv\Scripts\modal.exe run --detach src/official_test_modal.py::main --stage rehearsal --approve-usd 3.05 --rehearsal-id rehearsal-2

# 3. The one-time run. Repeat the same command to resume.
.\.venv\Scripts\modal.exe run --detach src/official_test_modal.py::main --stage final --approve-usd 4.80

# 4. Fetch the scores, not the answers, then check and print them.
foreach ($file in 'report.json', 'flags.json') {
    uvx --python 3.12 modal@1.7.1 volume get llm-lab-official-test-runs "final-1/$file" "results/official-test/$file"
}
.\.venv\Scripts\python.exe src/official_test_report.py show results/official-test
```

### First rehearsal, 21 December 2026

`rehearsal-1` found a packaging bug, so the final run did not start and the test file stayed closed.

- **What failed:** the joint report. The container image lacked four Python files that the report imports. All eight models had finished before that.
- **What passed:** the launch, the GPU and package check, all adapter hashes, hidden scores and the time caps. Each model took about 1 minute of its 5. SFT-3000 gave the same 128 answers, character for character, as in the E10 smoke run. The unchanged report code worked on the downloaded rehearsal answers. The rehearsal cost $0.16.
- **What changed:** the image now has every file, a container stops at startup if the report cannot load, and a CI test imports the code from a folder with only the packaged files. The launch command also changed, because the first version ran in an environment without PyTorch and could not start.
- **What did not change:** the machine-readable plan and its hash, the models, data, scoring, comparisons and limits.

### Second rehearsal, 21 December 2026

`rehearsal-2` completed the joint report on Modal. All 1,024 answers matched `rehearsal-1`, and it cost $0.17. The local `show` step then rejected the report, so the final run did not start.

- **Cause:** `show` recomputes the report and required exact equality. Linux and Windows rounded 2 of 164 values differently, by less than 1e-16.
- **What changed:** `show` now accepts rounding differences in decimal numbers. Counts, verdicts and all other values must still match exactly. The code that generates, scores and writes the report did not change.

Rehearsal scores are not evidence for anything.

`report.json` holds aggregates and can be published. `flags.json` holds one row of flags and a question hash per question, with no text.
