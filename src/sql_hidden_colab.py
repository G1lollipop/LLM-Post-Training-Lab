"""One arm of one seed of the hidden-schema experiment on a free Colab T4, from the owner's computer.

    python sql_hidden_colab.py RUNS --seed N --arm grpo --approve HASH        The same again with --arm self. Then the seed is complete

The loop is that of sql_main_colab.py: it takes one free T4, uploads the last copy, copies every new batch and update back while the job runs, and always
stops the runtime at the end. The same command goes on after a stop or a lost runtime. It buys nothing and never uses `colab ssh`. This computer must stay
awake. Needs the signed-in `colab` command, on Windows inside WSL.
"""
import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from e10_data import check
import sql_hidden_full as full
import sql_hidden_other as other
import sql_main
import sql_main_colab

HOURS = 5.5                    # Expected are 3.5 and the installation. A free runtime has at most 12, and guarantees nothing.
WORK = f"/content/hidden-work/{full.NAME}"
KERNEL = sql_main.KERNEL.replace("import sql_main\n", "import sql_hidden_other\n").replace(
    "    sql_main.session(Path(tmp), BEGAN, @OPTIONS@)", "    CODES = sql_hidden_other.colab_session(Path(tmp), BEGAN, @OPTIONS@)") + "sys.exit(sql_hidden_other.code_of(CODES))\n"


def script(seed, arm):
    """The whole job in one file. Its exit code reaches this computer, so a pause (75) is not taken for the end."""
    with patch.object(sql_main, "KERNEL", KERNEL):
        return sql_main.script_of(other.options_of(seed, arm, WORK, "Colab", hours=HOURS), other.bundle(), "other")


def run(runs, seed, arm, approve, session=None):
    check(approve == full.approval(), f"Needs the owner's yes: --approve {full.approval()}")
    check(arm in full.ARMS, f"Unknown arm {arm}")
    folder = other.claim_seed(runs, seed, "Colab")
    code = 0
    if other.finished(runs, seed, arm):
        print(f"{arm} is finished")
    else:
        job = folder / f"job-{arm}.py"
        job.write_text(script(seed, arm), encoding="utf-8", newline="\n")
        try:
            code = sql_main_colab.run(job, other.arm_store(runs, seed, arm).parent, session or f"hidden-s{seed}-{arm}")
        except (ValueError, subprocess.TimeoutExpired):                        # No runtime, for example. Then the seed is not blocked for other machines.
            try:
                other.release(runs, seed, "Colab")
            except ValueError as error:
                print(error)
            raise
        print({0: f"{arm} is finished", 75: f"{arm} is not finished. The same command goes on"}.get(code, f"Something went wrong ({code}). Read the log in {folder / 'arms' / arm}. "
                                                                                                         "If nothing was trained, `sql_hidden_other.py release` frees the seed"))
    if all(other.finished(runs, seed, a) for a in full.ARMS):
        other.merge(runs, seed)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", required=True, choices=full.ARMS)
    parser.add_argument("--approve", metavar="HASH")
    parser.add_argument("--session", help="Name of the runtime")
    args = parser.parse_args()
    try:
        sys.exit(run(args.runs, args.seed, args.arm, args.approve, args.session))
    except (ValueError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
