# Baselines of the SQL agent on the owner's computer

> **Done on 26 December 2026,** in the new folder. Scores of all four parts: [`sql_baselines_results.json`](../../reports/sql_baselines_results.json), used in [SQL_MAIN_RESULTS.md](SQL_MAIN_RESULTS.md#second-test-held-out-train-questions). The text below was written before the run.

25 December 2026. **Code only. Nothing was started, and no model was loaded on the GPU.** Files: `sql_baselines.py`, `sql_baselines.json`, `test_sql_baselines.py`.

> **Changed on 26 December 2026.** The answer is now the last query that ran, and the prompt says so. The first job was stopped after 124 of 133 batches of 2B-Base without examples (992 questions, 1.7 hours) and stays stopped.
> - **Kept:** the pinned models and Spider files, the measured speed and memory (5.2 GiB), and the raw answers as a record of the old prompt. Judged by the new rule they give 7%, by the old rule 6%.
> - **Not kept:** these answers as a baseline. The new prompt gives other texts, so all parts must run again in a new folder. The code refuses to mix them, because the settings now name the rule.
> - **New:** the official 2B is scored with 0 and with 3 examples, so there are four parts.
> - **Ready to start again** in a new folder. `--from` copies the pinned files of the old folder after a hash check, instead of 9 GB from the network.

The job scores four untrained models greedily on **the 528 held-out questions that the first check has not scored** (of 1,057 that fit), the second test of [SQL_MAIN_PLAN.md](SQL_MAIN_PLAN.md): Qwen3.5-2B-Base with 0 and with 3 examples, and the official Qwen3.5-2B without thinking, also with 0 and with 3 examples. Prompts, episode rules, scorer, model pins and the 3 examples are those of the check in [SQL_AGENT.md](SQL_AGENT.md). Inference only.

**These numbers are in bfloat16,** because 2B in float32 does not fit 8 GB. The check uses float32 and other batches, and keeps its own 300-question baselines. **A trained model that is compared with these numbers must be scored in the same setting:** the same number format, batches and code, on this computer.

## Pause and continue

`setup` makes a folder with two files to double-click. They need no terminal and no agent.

| File | What it does |
|---|---|
| `PAUSE.cmd` | Ends the job, also in the middle of a batch, and says when the GPU memory is free. Normally about 1 second, and under 5 in the test. If the job does not react within 10 seconds, it is ended by force |
| `CONTINUE.cmd` | Starts the job, or continues it. Refuses to start a second copy. Shows the progress in its window |

- **A pause always wins,** also against a job that is just starting. Only `CONTINUE.cmd` removes the pause file, before it starts anything. Success is reported only when the process is gone.
- **Nothing starts by itself,** also not after a pause or a reboot. Closing the window is a safe way to stop, too.
- **A pause ends only this job.** The job writes down its process number and start time, and force is used only if both match. Its query processes belong to it in Windows (a job object) and end with it in every case, also after a crash.
- **Finished batches are never lost.** A batch is at most 8 questions, and an unfinished one runs again. After a hard kill in the middle of writing, or a file that a power cut left unreadable, that batch runs again. Files are written to the disk before they count.
- **The results are the same as without a pause.** Batches are fixed, and are always repeated as a whole. The test compares every answer of a paused, a killed and an uninterrupted run. On a real GPU this also needs the same result for the same batch, for which the code asks PyTorch, but it is not proven. A query that is near its time limit can also end differently on a busy computer. The report counts these (`killed_or_timeout`).
- **The code is copied into the folder,** so later commits cannot change a paused run. Changed code, questions, number format, GPU or versions of the main packages are refused. The version of the GPU driver is not checked, because Windows may update it alone.

## What protects the computer

- **Memory of the queries:** on Windows a job object limits the query process to 512 MB and to one process. The memory test of the check passes on this computer and on GitHub's Windows machines: queries that need gigabytes stop with "Out of memory". It runs again at every start, and the job stops if it fails. The 5-second limit and the read-only rules are the same as on Linux. **WSL would not be safer here.** It adds a second system that keeps memory after a pause.
- **GPU memory:** PyTorch may use at most 5.2 GiB. Without this limit Windows would quietly use slow main memory. The job starts only with 5.5 GiB free, and says so otherwise. The desktop alone left 5.8 GiB free on 25 December. Whether Windows counts the memory of other programs here is not tested.
- **Processor:** 2 cores at the lowest priority.
- Spider dev and test are not unpacked.

## Time and memory

| | Estimate |
|---|---|
| Time for all four parts | **about 6 hours, range 3.5 to 10**: 0.9 for 2B-Base with 0 examples (measured with the old prompt), 2.1 with 3 examples, 0.6 and 2.1 for the official model |
| Peak GPU memory | **about 4.8 GiB calculated, 5.2 at most,** plus some hundred MB for CUDA itself |
| Lost by one pause | the current batch, at most 2 minutes, and about 2 minutes to start again |
| Disk | about 10 GB |

- **Only 2B-Base without examples is measured.** The rest uses 10 decoding steps per second, from the 0.8B runs on this GPU, which has as many layers as 2B, and up to 560 steps for each batch, because untrained models often write up to the limit.
- **The memory is calculated** from the real 2B code without weights. The same way gave 7.3 GiB where at most 6.9 were measured on an A10. A batch is split so that at most 7,000 padded tokens run at once, and a text of 2,500 tokens or more runs alone. Without this, a rare long batch would need more than 9 GiB. The split depends only on the texts, so it is the same in every run.

## Commands

**The owner decides about the start.** `setup` downloads about 9 GB of pinned models and the pinned public copy of Spider, compares all pins with their sources first, checks every hash, and starts nothing. It refuses to run while the job runs.

```powershell
D:\Workspace\LLM-Post-Training-Lab\.venv\Scripts\python.exe src/sql_baselines.py setup D:\Workspace\sql-baselines-2 --from D:\Workspace\sql-baselines
# Then double-click CONTINUE.cmd in that folder. Scores so far:
D:\Workspace\LLM-Post-Training-Lab\.venv\Scripts\python.exe D:\Workspace\sql-baselines-2\code\sql_baselines.py report D:\Workspace\sql-baselines-2
```
