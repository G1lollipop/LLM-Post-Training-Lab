# Hidden-schema experiment: a seed on Modal or Colab

For seeds that do not fit into the Kaggle hours. **Every start needs the owner's yes.** The training code, settings, packages, model files and the T4 are those of Kaggle, and so is the approval hash: the launchers are not part of it. `RUNS` is the folder of the [Kaggle sessions](HIDDEN_SCHEMA_RUN.md), always the same one. A folder without a Kaggle session is refused.

- **Both arms of a seed run on the same kind of machine,** so that the pair stays comparable. The report names the machine of every run.
- **Python 3.12.16 and SQLite 3.55.0, or nothing starts.** That is what the installation on Kaggle gives with the uv of 28 December 2026 (0.14.0). The logs of the pilot do not record the version, so it was found by repeating the installation. Every run notes both in `system.json`, and arms without it are not put together.
- **No seed starts twice.** `RUNS/seed-N` belongs to the other machine, and Kaggle then leaves this seed out. A seed that Kaggle has begun or finished is refused here. This only works with one `RUNS` folder on one computer.
- **Do not change the launchers during a seed.** A run refuses to go on with other code.
- At the end both arms are in `RUNS/seed-N/hidden-full`, and `sql_hidden_score.py add` takes them.

## Modal

From a checkout without local changes, in Git Bash:

```text
M="D:/Workspace/LLM-Post-Training-Lab/.tools/bin/uvx.exe --python 3.12 --with numpy==2.5.5 modal@1.7.1 run"

$M src/sql_hidden_modal.py::selfcheck --approve-usd 0.1                         # 1. Without a GPU. Must have passed before a seed can start
$M --detach src/sql_hidden_modal.py::main --runs RUNS --seed 302 --approve HASH --approve-usd 6.75       # 2. Starts the seed. The same again goes on
$M src/sql_hidden_modal.py::status --seed 302                                   # Attempts, cost and the credit that is left
$M src/sql_hidden_modal.py::fetch --runs RUNS --seed 302                        # 3. Copies what is finished
$M src/sql_hidden_modal.py::fetch --runs RUNS --seed 302 --unfinished           # Also an arm that has stopped, with what it has saved
$M src/sql_hidden_modal.py::release --runs RUNS --seed 302                      # Gives the seed back. Only if nothing was trained
```

**The check** builds the image and tests in it, with the Python of the job: the versions of Python and SQLite, every package of the lock, the memory limit and the table names of the query process, and the hashes of the pinned files on the volume. At most $0.04, and some cents for the building. The result counts for exactly this code, so a changed launcher needs a new check.

**A seed** runs in two containers at the same time, one T4 each. That costs the same as one container with two T4s, but none waits for the other, and an interruption costs one arm only.

| One seed | |
|---|---|
| Expected | 7.0 T4 hours, **$4.92 to $5.60** (prices of 28 December 2026: $0.70 to $0.79 per hour with CPU and memory) |
| **Hard limit, all attempts and restarts of both arms** | **$6.75** |
| Time on the clock | about 3.6 hours. An arm may first run 4.05 |

- Each arm has half of the money. What a finished arm has left is for the other one. If one arm has used up its money, the other one still starts.
- The ledger bills the highest rate, and a container ends itself when its money is used up. A container that dies before it can write to the ledger is charged with 7 minutes, and ends itself after 5.
- Modal's own time limit is set anew for every start, so that the limit of the seed holds even if every container of this start hangs until then. Two cases are left to the watchdog in the container alone: Modal may restart an interrupted container with the full time limit, and a hanging container is counted only until 15 minutes after its last sign of life. If `status` shows an attempt that ended without a reason, look at the bill before you start again.
- **Before every start the bill of the workspace is read.** What counts is the use of the credit: free storage does not count. The start is refused if the credit of this month has no room for what the seed may still cost, or if the bill cannot be read or does not name the credit. Another project can still use the credit while a seed runs. Only a budget limit in the workspace settings protects against that.
- Modal may interrupt a container and start it again. It goes on after the last saved batch or update, and the ledger counts it as a new attempt.

## Colab

```text
python src/sql_hidden_colab.py RUNS --seed 303 --arm grpo --approve HASH
python src/sql_hidden_colab.py RUNS --seed 303 --arm self --approve HASH
python src/sql_hidden_other.py release RUNS --seed 303                          # Gives the seed back. Only if nothing was trained
```

One arm at a time on a free T4, about 3.5 hours each and the installation. The command copies every new batch and update to this computer and always stops the runtime. The same command goes on after a stop. It buys nothing and never uses `colab ssh`. Its progress line counts sampled batches, updates and the finished adapter together. If Colab gives no T4 and nothing was trained yet, the seed is free again at once.

**If the command itself was killed,** by a closed window or a restart of this computer, nobody has stopped the runtime. Stop it yourself:

```text
wsl.exe -d Ubuntu --exec bash -lc "colab sessions; colab stop -s hidden-s303-grpo"
```

**What is unreliable:**

- Google promises no free T4, no length of a session and no number of sessions. A runtime can be refused or taken away at any moment, and after long use there may be none for a day or longer.
- This computer must stay awake and online for the whole time. After 10 minutes without an answer, or 45 without anything new, the command gives up and stops the runtime.
- An update or batch that is not finished is lost, up to about 10 minutes, and every new runtime installs and loads again.
- If the stop fails three times, the command says so. Then use the command above.
- Kaggle and Colab install the newest uv. If a later one brings another SQLite, the job refuses to begin, and Colab cannot be used for this experiment.
- A free runtime has about 12.7 GiB of memory. Loading the float32 model needs 7.6 GiB that cannot be freed, and up to 4 GiB for the mapped file, which the system can take back (measured on Linux on the CPU). So it is enough, but nobody has tried it there.
- **No arm of this project has ever run on Colab as a whole.** Seed 205 of the main experiment was planned there and ran on Kaggle.
- The two arms can get runtimes with other system versions. The scoring then asks for a written reason.

Modal is the safer choice for a deadline. Colab costs nothing but attention.
