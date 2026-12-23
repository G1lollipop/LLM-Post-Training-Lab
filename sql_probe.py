"""Probe for the SQL experiment: does 2B fit, and do the models learn anything from practice? See SQL_PROBE.md.

`python sql_probe.py` prints the cost offline. The jobs run on Modal through sql_probe_modal.py, after approval.
`python sql_probe.py --build FILE` writes the task file on this computer. The jobs get only that file. The code that can
make the final tasks (sql_tasks, sql_structures) is never sent to the cloud.
"""
import argparse
import hashlib
from pathlib import Path
import sys

from e10_data import HERE, check, checksum, freeze, read
from e10_job import Ledger, rate, supervise
from evaluate_gsm8k import _atomic_json
from sql_data import build, messages, tasks_from

PLAN = HERE / "sql_probe.json"
STAGES = dict(prepare=["prepare"], fit=["fit"], learnable=["learnable-0.8b", "learnable-2b"])
# Sent to the cloud next to the E10 sources. sql_tasks and sql_structures must never be added.
SOURCES = ("sql_probe", "sql_train", "sql_data", "sql_score", "sql_verifier", "e12_data", "e12_env", "e12_rollout", "e12_tasks", "e12_train")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---- Cost ----

def ceiling(stage):
    """USD if every limit is reached: all attempts, whole time caps, and CPU and memory at their hard limits."""
    plan = read(PLAN)
    limits, prices, total = plan["limits"], plan["prices_usd_per_second"], 0
    start = limits["startup_seconds"] + limits["slack_seconds"]
    for job in STAGES[stage]:
        if job == "prepare":  # No GPU. The function timeout is the only cap, so every attempt can use all of it.
            free = dict(prices, gpu={limits["gpu"]: 0})
            total += limits["attempts_per_job"] * (limits["prepare_seconds"] + start) * rate(limits, free, upper=True)
        else:
            total += (limits["seconds"][job] + limits["attempts_per_job"] * start) * rate(limits, prices, upper=True)
    return total


def approve(stage, approve_usd):
    """The hard stop is the ceiling. It must lie below the approved amount, and all stages together below the cap."""
    check(stage in STAGES, f"Choose from {list(STAGES)}")
    total = read(PLAN)["limits"]["total_usd"]
    check(sum(map(ceiling, STAGES)) < total, f"The stages together could cost more than ${total:.2f}")
    check(ceiling(stage) < approve_usd <= total,
          f"Not started. {stage} can cost up to ${ceiling(stage):.2f}. Approve more than that, and at most ${total:.2f}")


def usd(seconds, gpu=None):
    plan = read(PLAN)
    return seconds * rate(dict(plan["limits"], gpu=gpu or plan["limits"]["gpu"]), plan["prices_usd_per_second"], upper=False)


# ---- Phases, each in its own process ----

def phases(job):
    return ["warmup", "grpo", "positive", "stress"] if job == "fit" else ["warmup", "evaluate"]


def longest(tasks, count):
    return sorted(tasks, key=lambda t: (-sum(len(m["content"]) for m in messages(t)) - len(t["sql"]), t["id"]))[:count]


def run_phase(folder, job, phase, inputs):
    import torch
    import sql_train
    plan, folder, inputs = read(PLAN), Path(folder), Path(inputs)
    if torch.cuda.is_available():
        check(plan["limits"]["gpu"] in torch.cuda.get_device_name(), "Wrong GPU")
        check(torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 required")
    fit, start = job == "fit", folder / "warmup/adapter"
    model = inputs / ".models" / (plan["fit"]["model"] if fit else job.split("-", 1)[1])
    get = lambda name: tasks_from(inputs / "tasks.json", name, plan["tasks_sha256"])
    online = plan["online"]
    if phase == "warmup":
        recipe = dict(plan["warmup"], updates=plan["fit"]["warmup_updates"]) if fit else plan["warmup"]
        tasks = longest(get("warmup"), recipe["updates"] * recipe["batch"]) if fit else get("warmup")
        sql_train.train(folder / phase, phase, model, plan["seed"], tasks, recipe)
    elif phase == "evaluate":
        records = sql_train.evaluate(folder / phase, model, start, get("dev_new") + get("dev_seen"), plan["evaluation"], plan["seed"])
        _atomic_json(folder / phase / "summary.json", learnable_report(records, plan["gate"]))
    elif phase == "stress":
        (folder / phase).mkdir(exist_ok=True)
        _atomic_json(folder / "stress/summary.json", sql_train.stress(model, start, longest(get("online"), 1)[0], online, plan["seed"]))
    else:
        sql_train.train(folder / phase, phase, model, plan["seed"], longest(get("online"), online["updates"] * online["batch"]),
                        online, start)


def marker(folder, phase):
    return folder / phase / ("summary.json" if phase in ("evaluate", "stress") else "adapter/progress.json")


# ---- Reports ----

def shares(records, greedy):
    group = len(records[0]["samples"])
    right = [sum(a["score"] for a in r["samples"]) for r in records]
    count = len(records)
    return dict(tasks=count, greedy=sum(greedy[r["id"]] for r in records) / count, sampled=sum(right) / count / group,
                mixed=sum(0 < n < group for n in right) / count, always_right=right.count(group) / count,
                always_wrong=right.count(0) / count)


def learnable_report(records, gate):
    """Shares over all development tasks, for new and seen structures and for each structure, plus the outcome flags."""
    greedy = {r["id"]: r["samples"][0]["score"] for r in records["greedy"]}
    sampled = records["sampled"]
    check([r["id"] for r in sampled] == list(greedy), "Greedy and sampled tasks differ")

    def split(key):
        return {k: shares([r for r in sampled if r[key] == k], greedy) for k in sorted({r[key] for r in sampled})}
    total, structures = shares(sampled, greedy), split("structure")
    answers = [a for r in sampled for a in r["samples"]]

    def spread_of(rows):
        return len({r["structure"] for r in rows if 0 < sum(a["score"] for a in r["samples"]) < len(r["samples"])})
    # dev_new: new structures on training schemas. dev_seen: training structures on new schemas.
    kinds = {}
    for name, key in (("new_structures", "dev_new"), ("seen_structures", "dev_seen")):
        rows = [r for r in sampled if r["set"] == key]
        if rows:
            part = shares(rows, greedy)
            kinds[name] = dict(part, enough_mixed=part["mixed"] >= gate["mixed_tasks"], structures=len({r["structure"] for r in rows}),
                               structures_with_mixed=spread_of(rows))
    spread = spread_of(sampled)
    enough, wide = total["mixed"] >= gate["mixed_tasks"], spread >= gate["structures_with_mixed"]
    flag = ("go" if enough and wide else "mixed in too few structures" if enough
            else "too easy" if total["always_right"] > total["always_wrong"] else "too hard")
    return dict(flag=flag, enough_mixed=enough, spread_ok=wide, structures_with_mixed=spread, all=total, **kinds,
                structures=structures, capped=sum(a["status"] == "capped" for a in answers) / len(answers),
                # Right on the visible databases, wrong on a hidden one: a reward for a wrong query.
                false_rewards=sum(a.get("hidden") == 0 for a in answers))


def fit_report(folder):
    """Peak memory, seconds per update, and cost projections from the slowest arm. Uses 2B times for both models."""
    plan = read(PLAN)
    steps = {p: read(folder / p / "metrics.json")["steps"] for p in ("warmup", "grpo", "positive")}
    stress = read(folder / "stress/summary.json")
    mean = {p: sum(s["seconds"] for s in v) / len(v) for p, v in steps.items()}
    arms = [s for p in ("grpo", "positive") for s in steps[p]]
    batch = max(s["sample_s"] + s["score_s"] for s in arms)  # 64 answers.
    future, evaluation = plan["projection"], plan["evaluation"]
    process = future["process_seconds"]
    warmup = plan["warmup"]["updates"] * mean["warmup"]
    ceil = lambda answers: -(-answers // evaluation["sequences"])
    batches = ceil(future["dev_tasks"]) + ceil(future["dev_tasks"] * evaluation["group"])
    learnable = 2 * (2 * process + warmup + batches * batch)
    final = ceil(future["final_tasks"]) * batch
    seeds = future["seeds"] * (warmup + future["updates"] * (mean["grpo"] + mean["positive"]) + 3 * final + 6 * process)
    keys = ("grad_norm", "step_norm", "moved", "weight_positive", "weight_negative", "mixed", "all_correct", "all_wrong",
            "tokens", "sample_s", "score_s", "train_s", "seconds")
    limits = plan["limits"]["seconds"]
    return dict(peak_reserved_gib=max([s["reserved"] for v in steps.values() for s in v] + [stress["reserved"]]) / 2 ** 30,
                seconds_per_update=mean, stress=stress, updates={p: [{k: s[k] for k in keys} for s in steps[p]] for p in ("grpo", "positive")},
                learnable=dict(seconds=learnable, usd=usd(learnable), within_caps=learnable / 2 < limits["learnable-2b"]),
                five_seeds=dict(hours=seeds / 3600, usd=usd(seeds)))


# ---- Job runner ----

def open_ledger(folder, owner, cap, commit):
    """Count this container start. If Modal restarted the same call by itself, stop instead of spending again."""
    path, plan = folder / "ledger.json", read(PLAN)
    if path.exists():
        saved = read(path)
        last = saved["attempts"][-1]
        if last["state"] == "running" and last["owner"] == owner:
            last["state"] = "lost"
            _atomic_json(path, saved)
            commit()
            raise RuntimeError("Interrupted. Not restarted automatically. Repeat the command to resume")
    return Ledger(path, owner, cap, plan["limits"]["attempts_per_job"], commit)


def verify_model(path, name):
    for file, sha in read(PLAN)["models"][name]["files"].items():
        check(checksum(Path(path) / file) == sha, f"Model file mismatch: {name} {file}")


def run_job(root, job, *, approve_usd, inputs=".", owner="local", commit=lambda: None):
    """Finish one GPU job under its time cap, skipping completed phases."""
    root, plan = Path(root), read(PLAN)
    stage = next(s for s, jobs in STAGES.items() if job in jobs)
    approve(stage, approve_usd)
    if stage == "learnable":
        report = root / "fit/report.json"
        check(report.exists() and read(report)["learnable"]["within_caps"], "Run fit first. Its projection must be within the caps")
    folder = root / job
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "report.json").exists():
        return read(folder / "report.json")
    freeze(folder / "job.json", dict(job=job, plan_sha256=file_hash(PLAN), sources={n: file_hash(HERE / f"{n}.py") for n in SOURCES}))
    ledger, state = open_ledger(folder, owner, plan["limits"]["seconds"][job], commit), "failed"
    try:
        name = plan["fit"]["model"] if job == "fit" else job.split("-", 1)[1]
        verify_model(Path(inputs) / ".models" / name, name)
        for phase in phases(job):
            if not marker(folder, phase).exists():
                command = [sys.executable, "-u", str(HERE / "sql_probe.py"), "--phase", phase, "--job", job, "--folder", str(folder),
                           "--inputs", str(inputs)]
                if supervise(command, ledger, folder / "job.log"):
                    raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
                ledger.beat()
        report = fit_report(folder) if job == "fit" else read(folder / "evaluate/summary.json")
        _atomic_json(folder / "report.json", report)
        state = "done"
    finally:
        ledger.close(state)
    return report


def show_cost():
    plan = read(PLAN)
    for gpu, seconds in plan["estimate_seconds"].items():
        items = ", ".join(f"{job} {s / 60:.0f} min ${usd(s, gpu):.2f}" for job, s in seconds.items())
        print(f"{gpu} estimate: {items}. Total {sum(seconds.values()) / 60:.0f} min ${usd(sum(seconds.values()), gpu):.2f}")
    for stage in STAGES:
        print(f"{stage}: hard stop ${ceiling(stage):.2f} on {plan['limits']['gpu']}")
    print(f"All stages: ${sum(map(ceiling, STAGES)):.2f} of ${plan['limits']['total_usd']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--phase")
    parser.add_argument("--job")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.build:
        print("Task file ready:", build(args.build, read(PLAN)["seed"], read(PLAN)["tasks_sha256"]))
    elif args.phase:
        check(args.job in sum(STAGES.values(), []) and args.phase in phases(args.job), "Unknown job or phase")
        run_phase(args.folder, args.job, args.phase, args.inputs)
    else:
        show_cost()
