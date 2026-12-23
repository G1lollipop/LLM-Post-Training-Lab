"""The only place where the probe and the trainer touch sql_tasks and sql_score. Final tasks cannot be requested here.

sql_tasks can make the final tasks, so it is imported only while building the task file on the owner's computer and is
never sent to the cloud. The cloud jobs read the finished file through sql_score.load_file, which checks it.
"""
import json
from pathlib import Path

from e10_data import check, checksum
from sql_score import check_tasks, load_file, score

ALLOWED = ("warmup", "online", "dev_new", "dev_seen")
_messages = {}         # Task ID -> prompt, from the task file. Kept apart, because a changed task cannot be scored.


def guard(tasks, *names):
    """Refuse final tasks, and any set that the caller did not name."""
    check(tasks and {t.get("set") for t in tasks} <= set(names) & set(ALLOWED), f"Only tasks from {names} are allowed here")


def build_set(name, seed):
    """One allowed set and its prompts."""
    check(name in ALLOWED, f"The set {name} is not allowed here")
    import sql_tasks
    tasks = sql_tasks.load_practice(name, seed)
    guard(tasks, name)
    return tasks, {t["id"]: sql_tasks.messages(t) for t in tasks}


def build(path, seed, expected):
    """Write every allowed set to one file, about two minutes in two processes. A finished file is checked and kept."""
    from multiprocessing import Pool
    path = Path(path)
    if not path.exists():
        jobs = [(n, seed if n in ("warmup", "online") else None) for n in ALLOWED]
        with Pool(2) as pool:
            parts = pool.starmap(build_set, jobs, chunksize=1)
        sets = {n if s is None else f"{n}:{s}": tasks for (n, s), (tasks, _) in zip(jobs, parts)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(sets=sets, messages={k: v for _, m in parts for k, v in m.items()}), sort_keys=True),
                        encoding="utf-8", newline="\n")
    check(expected and checksum(path) == expected, f"Task file {checksum(path)}, but the plan says {expected}")
    load_file(path, expected)
    return path


def tasks_from(path, name, expected):
    """One set from the task file. Also makes its prompts available to messages()."""
    check(name in ALLOWED, f"The set {name} is not allowed here")
    data = load_file(path, expected)
    tasks, = [v for k, v in data["sets"].items() if k.split(":")[0] == name]
    guard(tasks, name)
    _messages.update({t["id"]: data["messages"][t["id"]] for t in tasks})
    return tasks


def messages(task):
    check(task["id"] in _messages, "Only tasks from the task file have a prompt here")
    check_tasks([task])                            # The content must be unchanged too, not just the ID.
    return _messages[task["id"]]


def check_scoring(task):
    """Score a correct, a wrong and an endless answer. Shows that the scoring process and its limits work on this machine."""
    endless = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r"
    found = score([task] * 3, [task["sql"], "SELECT 'wrong'", endless])
    check([r["score"] for r in found] == [1, 0, 0] and found[2]["status"] in ("timeout", "killed"), f"Scoring does not work here: {found}")


def grade(tasks, answers, group, *, hidden=False):
    """Add score and status to `group` answers per task. An answer cut off at the cap scores 0. Returns one record per task.

    With hidden=True, answers that pass the visible databases also run on the hidden ones. The score stays the reward.
    """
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
