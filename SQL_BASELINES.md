# Baselines of the SQL agent on the owner's computer

25 December 2026. **Code only. Nothing was started, and no model was loaded on the GPU.** Files: `sql_baselines.py`, `sql_baselines.json`, `test_sql_baselines.py`.

The job scores three untrained models greedily on **all 1,057 fitting held-out questions**: Qwen3.5-2B-Base with 0 and with 3 examples, and the official Qwen3.5-2B without thinking. Prompts, episode rules, scorer, model pins and the 3 examples are those of the check in [SQL_AGENT.md](SQL_AGENT.md). Inference only.

**These numbers are in bfloat16,** because 2B in float32 does not fit 8 GB. The check uses float32 and other batches, and keeps its own 300-question baselines. **A trained model that is compared with these numbers must be scored in the same setting:** the same number format, batches and code, on this computer. The report also gives the score on the 300 questions of the check, which shows how much the setting matters.

## Pause and continue

`setup` makes a folder with two files to double-click. They need no terminal and no agent.

| File | What it does |
|---|---|
| `PAUSE.cmd` | Ends the job, also in the middle of a batch, and says when the GPU memory is free. Normally about 1 second, and under 5 in the test. If the job does not react within 10 seconds, it is ended by force |
| `CONTINUE.cmd` | Starts the job, or continues it. Refuses to start a second copy. Shows the progress in its window |

- **Nothing starts by itself,** also not after a pause or a reboot. Closing the window is a safe way to stop, too.
- **A pause ends only this job.** The job writes down its process number and start time, and force is used only if both match. Its query processes belong to it in Windows (a job object) and end with it in every case, also after a crash.
- **Finished batches are never lost.** A batch is at most 8 questions, and an unfinished one runs again. After a hard kill in the middle of writing, or a file that a power cut left unreadable, that batch runs again.
- **The results are the same as without a pause.** Batches are fixed, and are always repeated as a whole. The test compares every answer of a paused, a killed and an uninterrupted run. On a real GPU this also needs the same result for the same batch, for which the code asks PyTorch, but it is not proven. A query that is near its time limit can also end differently on a busy computer. The report counts these (`killed_or_timeout`).
- **The code is copied into the folder,** so later commits cannot change a paused run. Changed code, questions, number format or GPU are refused.

## What protects the computer

- **Memory of the queries:** on Windows a job object limits the query process to 512 MB and to one process. The memory test of the check passes on this computer and on GitHub's Windows machines: queries that need gigabytes stop with "Out of memory". It runs again at every start, and the job stops if it fails. The 5-second limit and the read-only rules are the same as on Linux. **WSL would not be safer here.** It adds a second system that keeps memory after a pause.
- **GPU memory:** PyTorch may use at most 5.5 GiB. Without this limit Windows would quietly use slow main memory. The job does not start with less than that free, and says so.
- **Processor:** 2 cores at the lowest priority.
- Spider dev and test are not unpacked.

## Time and memory

| | Estimate |
|---|---|
| Time for all three | **about 7.5 hours, range 4 to 14**: 2.1 for 0 examples, 4.2 for 3 examples, 1.2 for the official model |
| Peak GPU memory | **about 4.9 GiB calculated, 5.5 at most,** plus some hundred MB for CUDA itself |
| Lost by one pause | the current batch, at most 2 minutes, and about 2 minutes to start again |
| Disk | about 10 GB |

- **The time is assumed, not measured.** It uses 10 decoding steps per second, from the 0.8B runs on this GPU, which has as many layers as 2B, and up to 560 steps for each batch, because untrained models often write up to the limit.
- **The memory is calculated** from the real 2B code without weights. The same way gave 7.3 GiB where at most 6.9 were measured on an A10. A batch is split so that at most 8,000 padded tokens run at once. Without this, a rare long batch would need more than 9 GiB. The split depends only on the texts, so it is the same in every run.

## Commands

**The owner decides about the start.** `setup` downloads about 9 GB of pinned models and the pinned public copy of Spider, checks every hash, and starts nothing.

```powershell
D:\Workspace\LLM-Post-Training-Lab\.venv\Scripts\python.exe sql_baselines.py setup D:\Workspace\sql-baselines
# Then double-click CONTINUE.cmd in that folder. Scores so far:
D:\Workspace\LLM-Post-Training-Lab\.venv\Scripts\python.exe D:\Workspace\sql-baselines\code\sql_baselines.py report D:\Workspace\sql-baselines
```
