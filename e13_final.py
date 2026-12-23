"""Local-only final prompt export and scoring. Run on the complete downloaded E13 directory."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
import sys

from filelock import FileLock

import e13
import e13_stats as stats
from e10_data import check, checksum, freeze, read
from sql_score import score, task_hash
import sql_tasks

REGISTRY = Path.home() / ".llm-post-training-lab" / "e13"


def final_tasks():
    tasks = [t for name in sql_tasks.FINAL for t in sql_tasks.load_final(name, final_evaluation=True)]
    counts = Counter(t["structure"] for t in tasks if t["set"] == "final_new")
    final = stats.PLAN["final"]
    check(len(counts) == final["structures"] and set(counts.values()) == {final["tasks_per_structure"]},
          "Incomplete primary task set")
    return tasks


def prompts(tasks):
    # messages() renders only schema and question into the same template used in training.
    return json.dumps([dict(id=t["id"], messages=sql_tasks.messages(t)) for t in tasks], sort_keys=True).encode()


def export(rows, sources):
    check("cost" in stats.PLAN, "Freeze the Kaggle roster before exporting prompts")
    check(e13.next_job(stats.PLAN, rows, sources) == "final", "All ten verified pairs are required")
    return prompts(final_tasks())


def grade(tasks, answers):
    active = [(t, a["text"]) for t, a in zip(tasks, answers, strict=True) if a["ended"]]
    visible, full = {}, {}
    for hidden, passed in ((False, visible), (True, full)):
        eligible = [(t, text) for t, text in active if not hidden or visible[t["id"]]]
        results = score([t for t, _ in eligible], [s for _, s in eligible], hidden=hidden)
        for (task, _), result in zip(eligible, results, strict=True):
            check(not result["status"].startswith(("crash", "gold_error")), "Scoring failed")
            passed[task["id"]] = result["score"]
    return [[visible.get(t["id"], 0), full.get(t["id"], 0)] for t in tasks]


def report(tasks, scores, pairs):
    sets = {"final_new": lambda t: t["set"] == "final_new", "final_seen": lambda t: t["set"] == "final_seen",
            "all": lambda t: True}
    for label in stats.PLAN["final"]["classes"]:
        sets[label] = lambda t, label=label: t["set"] == "final_new" and sql_tasks.NOVELTY[t["structure"]] == label
    output = {}
    for name, include in sets.items():
        groups = {}
        for i, t in enumerate(tasks):
            if include(t):
                groups.setdefault(t["structure"], []).append(i)
        for index, metric in enumerate(("visible", "all_eight")):
            def records(pair, arm):
                values = scores[f"{pair}/{arm}"]
                return [dict(id=tasks[i]["id"], structure=structure, correct=values[i][index])
                        for structure, ids in groups.items() for i in ids]

            means = {a: [[fmean(scores[f"{p}/{a}"][i][index] for i in ids) for ids in groups.values()]
                         for p in pairs] for a in (*e13.ARMS, "warmup")}
            item = {a: fmean(map(fmean, values)) for a, values in means.items()}
            for left, right in [e13.ARMS, ("grpo", "warmup"), ("positive", "warmup")]:
                change = [stats.change_row(records(p, left), records(p, right)) for p in pairs]
                result = stats.analyze(change)
                if (name, metric, right) != ("final_new", "all_eight", "positive"):
                    result.pop("verdict")
                    result.pop("below_useful")
                item[f"{left}_minus_{right}"] = result
            for value in (0, 1):
                item[f"both_at_{value}"] = sum(all(row[j] == value for a in e13.ARMS for row in means[a])
                                                for j in range(len(groups)))
            output[f"{name}/{metric}"] = item
    return output


def score_batches(directory, tasks, answers):
    size = e13.PROBE["evaluation"]["sequences"]
    scores = {}
    for phase, rows in answers.items():
        scores[phase] = []
        for i in range(0, len(tasks), size):
            path = directory / f"{phase.replace('/', '-')}-{i:04}.json"
            batch = rows[i:i+size]
            key = task_hash([phase, i, batch])
            if not path.exists():
                values = grade(tasks[i:i+size], batch)
                freeze(path, dict(values=values, digest=task_hash([key, values])))
            saved = read(path)
            check(len(saved["values"]) == len(batch) and saved["digest"] == task_hash([key, saved["values"]]),
                  "Changed score batch")
            scores[phase].extend(saved["values"])
    return scores


def pin_roster(roster):
    directory = REGISTRY / e13.file_hash(e13.PLAN)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory/"scoring.lock", timeout=0):
        check(not (directory/"binding.json").exists(), "Scoring already started")
        freeze(directory/"roster.json", roster)


def finish(root, queue, *, roster=None):
    folder, sources = root / "final", e13.manifest()
    plan = stats.PLAN
    if roster is None:
        check("cost" in plan, "Kaggle requires a frozen scoring roster")
        rows = e13.history(queue)
        check(e13.next_job(plan, rows, sources) is None, "Final answers have not settled")
        key = rows[-1][1]["seal"]
        names = list(e13.schedule(plan))[:-1]
    else:
        key = queue["final"]
        check(roster and roster == stats.scoring_seeds(int(j[5:]) for j in queue if j.startswith("pair-")),
              "Wrong scoring roster")
        plan = dict(plan, roster=roster)
        names = [j for j in e13.schedule(plan) if j != "final" and (not j.startswith("pair-") or int(j[5:]) in roster)]
    e13.verify_seal(folder, key)
    ticket = read(folder / "ticket.json")
    check(ticket["sources"] == sources and ticket["job"] == "final", "Plan or source changed")
    check(list(ticket["previous"]) == names, "Incomplete roster")
    if roster is not None:
        check(ticket["roster"] == roster and ticket["previous"] == {j: queue[j] for j in names}, "Roster changed")
    for name, digest in ticket["previous"].items():
        e13.verify_seal(root / name, digest)
    choice = read(root / stats.PLAN["tuning"]["selection_file"])
    check(task_hash(choice) == ticket["selection"] and choice == e13.selection(stats, root), "Selection changed")
    registry = REGISTRY / sources["e13_plan.json"]
    registry.mkdir(parents=True, exist_ok=True)
    with FileLock(registry / "scoring.lock", timeout=0):
        seeds = roster if roster is not None else plan["seeds"]["main"]
        freeze(registry/"roster.json", seeds)
        freeze(registry/"binding.json", dict(seal=key, seeds=seeds))
        directory = registry/key
        directory.mkdir(exist_ok=True)
        receipt = directory / "e13_result.json"
        if receipt.exists():
            check(roster is None, "Already scored. Read the saved result.")
            saved = read(receipt)
            check(saved["seal"] == key and task_hash(saved["result"]) == saved["sha256"], "Result changed")
            return saved["result"]["report"]
        answers = e13.collect(folder, plan, ticket)
        tasks = final_tasks()
        check(prompts(tasks) == (folder / "tasks.json").read_bytes(), "Final prompts changed")
        scores = score_batches(directory, tasks, answers)
        diagnostics = {}
        for phase in answers:
            steps = read(root / phase / "metrics.json")["steps"]
            failed = (root / phase / "nonfinite.json").exists()
            diagnostics[phase] = dict(attempted=len(steps)+int(failed), applied=sum(s["applied"] for s in steps),
                                      clipped=sum(s["clipped"] for s in steps),
                                      nonfinite=failed)
        summary = report(tasks, scores, [j for j in names if j.startswith("pair-")])
        if roster is not None:
            moved = {j: root / j / "first_rollout.json" for j in names}
            summary.update(first_rollouts_after_a_move={j: read(p) for j, p in moved.items() if p.exists()})
            summary.update(seeds=roster, tuning=choice, departure_from_plan=roster != plan["seeds"]["main"],
                           scope=plan["decision"]["scope"])
        result = dict(report=summary, scores=scores, diagnostics=diagnostics,
                      ids=[t["id"] for t in tasks], rate=choice["rate"])
        freeze(receipt, dict(seal=key, result=result, sha256=task_hash(result)))
    return result["report"]


if __name__ == "__main__":
    raise SystemExit("Use python e13_kaggle.py score on the owner computer")
