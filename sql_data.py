"""The only place where the probe and the trainer touch sql_tasks and sql_score. Final tasks cannot be requested here.

sql_tasks can make the final tasks, so it is imported only while building the task file on the owner's computer and is
never sent to the cloud. The cloud jobs read the finished file.
"""
import json
from pathlib import Path

from e10_data import check, checksum, read

ALLOWED = ("warmup", "online", "dev_new", "dev_seen")


def guard(tasks, *names):
    """Refuse final tasks, and any set that the caller did not name."""
    check(tasks and {t.get("set") for t in tasks} <= set(names) & set(ALLOWED), f"Only tasks from {names} are allowed here")


def build_set(name, seed):
    """One allowed set with its prompt messages."""
    check(name in ALLOWED, f"The set {name} is not allowed here")
    import sql_tasks
    tasks = sql_tasks.load(name, seed if name in ("warmup", "online") else None)
    guard(tasks, name)
    return [dict(t, messages=sql_tasks.messages(t)) for t in tasks]


def build(path, seed, expected):
    """Write every allowed set to one file, about two minutes in two processes. A finished file is checked and kept."""
    from multiprocessing import Pool
    path = Path(path)
    if not path.exists():
        with Pool(2) as pool:
            sets = dict(zip(ALLOWED, pool.starmap(build_set, [(n, seed) for n in ALLOWED], chunksize=1)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sets, sort_keys=True), encoding="utf-8", newline="\n")
    check(expected and checksum(path) == expected, f"Task file {checksum(path)}, but the plan says {expected}")
    return path


def tasks_from(path, name, expected):
    """One set from the task file."""
    check(name in ALLOWED, f"The set {name} is not allowed here")
    check(expected and checksum(path) == expected, "Task file differs from the plan")
    tasks = read(path)[name]
    guard(tasks, name)
    return tasks


def grade(tasks, answers, group, *, hidden=False):
    """Add score and status to `group` answers per task. An answer cut off at the cap scores 0. Returns one record per task.

    With hidden=True, answers that pass the visible databases also run on the hidden ones. The score stays the reward.
    """
    from sql_score import score
    guard(tasks, *ALLOWED)
    pairs = list(zip([t for t in tasks for _ in range(group)], answers, strict=True))

    def run(chosen, **options):
        return zip([a for _, a in chosen], score([t for t, _ in chosen], [a["text"] for _, a in chosen], **options), strict=True)
    for answer in answers:
        answer.update(score=0, status="capped")
    for answer, result in run([p for p in pairs if p[1]["ended"]]):
        answer.update(result)
    if hidden:
        for answer, result in run([p for p in pairs if p[1]["score"]], hidden=True):
            answer["hidden"] = result["score"]
    return [dict(id=t["id"], set=t["set"], structure=t["structure"], samples=answers[i * group:(i + 1) * group])
            for i, t in enumerate(tasks)]
