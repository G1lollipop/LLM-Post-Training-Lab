# Hidden-schema experiment: a seed on Modal or Colab

For seeds that do not fit into the Kaggle hours. **Every start needs the owner's yes.** The training code, settings, packages, model files and the T4 are those of Kaggle, and so is the approval hash: the launchers are not part of it. `RUNS` is the folder of the [Kaggle sessions](HIDDEN_SCHEMA_RUN.md), always the same one.

- **Both arms of a seed run on the same kind of machine,** so that the pair stays comparable. The report names the machine of every run.
- **No seed starts twice.** `RUNS/seed-N` belongs to the other machine, and Kaggle then leaves this seed out. A seed that Kaggle has begun or finished is refused here. This only works with one `RUNS` folder on one computer.
- At the end both arms are in `RUNS/seed-N/hidden-full`, and `sql_hidden_score.py add` takes them.

## Modal

```text
uvx --python 3.12 --with numpy==2.5.5 modal@1.7.1 run --detach src/sql_hidden_modal.py::main --runs RUNS --seed 302 --approve HASH --approve-usd 6.75
uvx --python 3.12 --with numpy==2.5.5 modal@1.7.1 run src/sql_hidden_modal.py::status --seed 302                                  # Attempts, cost and the bill
uvx --python 3.12 --with numpy==2.5.5 modal@1.7.1 run src/sql_hidden_modal.py::fetch --runs RUNS --seed 302                       # Copies what is finished
```

`uvx` is part of [uv](https://docs.astral.sh/uv/) and must be on the PATH. A start also needs a checkout without local changes.

Two containers at the same time, one T4 each. That costs the same as one container with two T4s, but none waits for the other, and an interruption costs one arm only.

| One seed | |
|---|---|
| Expected | 7.0 T4 hours, **$4.92 to $5.60** (prices of 28 December 2026: $0.70 to $0.79 per hour with CPU and memory) |
| **Hard limit, all attempts and restarts of both arms** | **$6.75** |
| Time on the clock | about 3.6 hours. An arm may first run 4.05 |

- Each arm has half of the money. What a finished arm has left is for the other one. The ledger bills the highest rate, and a container ends itself when its money is used up. If it hangs, Modal ends it after 4.1 hours, so the limit holds then too.
- **Before every start the bill of the whole workspace is read.** The start is refused if the rest of the $30 of this month has no room for what the seed may still cost, or if the bill cannot be read. Another project can still use the credit while a seed runs. Only a budget limit in the workspace settings protects against that.
- With $20.97 used in December, one seed fits, and a second one does not.
- Modal may interrupt a container and start it again. It goes on after the last saved batch or update, and the ledger counts it as a new attempt.

## Colab

```text
python src/sql_hidden_colab.py RUNS --seed 303 --arm grpo --approve HASH
python src/sql_hidden_colab.py RUNS --seed 303 --arm self --approve HASH
```

One arm at a time on a free T4, about 3.5 hours each and the installation. The command copies every new batch and update to this computer and always stops the runtime. The same command goes on after a stop. It buys nothing and never uses `colab ssh`. Its progress line counts sampled batches, updates and the finished adapter together.

**What is unreliable:**

- Google promises no free T4, no length of a session and no number of sessions. A runtime can be refused or taken away at any moment, and after long use there may be none for a day or longer.
- This computer must stay awake and online for the whole time. After 10 minutes without an answer, or 45 without anything new, the command gives up and stops the runtime.
- An update or batch that is not finished is lost, up to about 10 minutes, and every new runtime installs and loads again.
- If the stop fails three times, the command says so. Then look at `colab sessions` yourself.
- **No arm of this project has ever run on Colab as a whole.** Seed 205 of the main experiment was planned there and ran on Kaggle.
- The two arms can get runtimes with other system versions. The scoring then asks for a written reason.

Modal is the safer choice for a deadline. Colab costs nothing but attention.
