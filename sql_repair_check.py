"""The second check of the multi-turn SQL experiment on one free Colab T4: does the model learn to repair a failed query?
Rules, sizes and limits: sql_repair_plan.json. See SQL_REPAIR_CHECK.md.

    python sql_repair_check.py show                              The plan hash
    python sql_repair_check.py build FILE --approve PLAN_HASH    Write the script for sql_main_colab.py. Starts nothing
    python sql_repair_check.py report FOLDER                     Print the results in FOLDER (STORE/s2-check)
    python sql_repair_check.py switch on|off                     With or without corrections, here and in the main plan

The steps are: 8 ordinary supervised updates, greedy scores, one sampled attempt at 384 other training questions, 8 updates of which half
show a failed attempt with its real error and then the public correct query, greedy scores, 4 samples for each question, one GRPO update.
Every batch and update is saved, and the same command goes on after a stop.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from e10_data import HERE, check, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent
import sql_agent_check as program
import sql_main

PLAN = HERE / "sql_repair_plan.json"
RUN = "s2-check"               # sql_main_colab.py copies the folders whose names start with s2.
TRAININGS = ("first", "traces")


def plan_hash():
    return hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def questions(plan, tok, runner):
    """Parts of the questions of the first check. No held-out question is used that nobody has looked at."""
    known, wanted = program.load_tasks(read(program.PLAN), tok, runner), plan["questions"]
    found = dict(ordinary=known["traces"][slice(*wanted["ordinary"])], attempts=known["traces"][slice(*wanted["attempts"])],
                 held_out=known["held_out"][:wanted["held_out"]])
    for name, tasks in found.items():
        check(program.ids_hash(tasks) == wanted["sha256"][name], f"The {name} questions differ from the plan")
    return found


def progress(folder):
    """Finished batches and updates. The number of a copy may never fall."""
    done = len(list(folder.glob("*/batch-*.json"))) + len(list(folder.glob("*/update.json"))) + (folder / "report.json").exists()
    for name in TRAININGS:
        if (folder / name / "metrics.json").exists():
            done += len(read(folder / name / "metrics.json")["steps"])
        else:
            done += max((int(p.stem.split("-")[1]) for p in (folder / name).glob("state-*.pt")), default=0)
    return done


def steps(folder, base, tasks, plan, deadline, runner, push):
    """All steps, or those that are left."""
    import sql_agent_train as training
    seed, clock = plan["seed"], sql_main.SavingClock(deadline, push)
    move = dict(card=plan["card"], tolerance=plan["replay_tolerance"], saved=lambda step: push())

    def train(name, phase, chosen, start=None):
        training.train(folder / name, phase, base, seed, chosen, plan["training"], runner, start, move=move)
        for pattern in ("state-*.pt", "episodes-*.json"):                      # Nobody needs them after the end, and every copy would carry them.
            for path in (folder / name).glob(pattern):
                path.unlink()
        push()
        training.release()

    def play(name, adapter, chosen, how, **more):
        settings = dict(sequences=how["sequences"], dtype=how["dtype"], seed=seed)
        program.play_all(folder / name, base, adapter, chosen, settings, clock, runner, temperature=how.get("temperature"), **more)
        training.release()

    train("first", "traces", tasks["ordinary"])
    first = folder / "first/adapter"
    play("first-greedy", first, tasks["held_out"], plan["scores"])
    if plan["corrections"]["on"]:
        play("attempts", first, tasks["attempts"], plan["attempts"])
        found = sql_main.failed_attempts([r for p in program.batches(folder, "attempts") for r in p["records"]], tasks["attempts"], runner)
        saved = dict(questions=[t["id"] for t in tasks["attempts"]], failed=found)
        freeze(folder / "corrections.json", saved)
        push()
        if len(found) < plan["go"]["failed_attempts"]["min"]:
            return program.STOP
        second = sql_main.correction_tasks(tasks["attempts"], saved, runner, seed, plan["training"]["updates"] * plan["training"]["batch"])
    else:
        second = tasks["attempts"]
    train("traces", "more", second, first)
    adapter = folder / "traces/adapter"
    play("trained-greedy", adapter, tasks["held_out"], plan["scores"])
    play("trained-sampled", adapter, tasks["held_out"], plan["sampled"], group=plan["sampled"]["group"])
    if not (folder / "update/update.json").exists():
        (folder / "update").mkdir(exist_ok=True)
        with clock:
            program.update_test(folder / "update", base, adapter, folder / "trained-sampled", plan["update"])
        training.release()
    return 0


def work(root, store, models, deadline):
    from spider_sql import Runner
    from sql_train import load_tokenizer
    plan, folder, store = read(PLAN), Path(root) / RUN, sql_main.Store(store)
    os.environ["E13_STOP_AT"] = str(deadline - plan["stop_margin_seconds"])    # Read by pause_point before every update.
    store.pull(RUN, folder)
    folder.mkdir(parents=True, exist_ok=True)
    sessions = read(folder / "sessions.json") if (folder / "sessions.json").exists() else []
    check(len(sessions) < plan["limits"]["sessions"], "All sessions of the plan are used")
    _atomic_json(folder / "sessions.json", sessions + [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
    push = lambda: store.push(RUN, folder, progress(folder))
    memory = program.memory_test()
    _atomic_json(folder / "memory.json", memory)
    push()
    code = program.STOP
    if memory["passed"]:
        with Runner() as runner:
            code = steps(folder, models / "base", questions(plan, load_tokenizer(models / "base"), runner), plan, deadline - plan["stop_margin_seconds"], runner, push)
    _atomic_json(folder / "report.json", report(folder, plan))
    push()
    if code:
        raise SystemExit(code)


def report(folder, plan=None):
    """Everything measured so far, and the verdict. sql_main_stats.numbers() reads it."""
    plan, scores, memory_used, records = plan or read(PLAN), {}, {}, {}
    on = plan["corrections"]["on"]
    wanted = {"first-greedy": plan["questions"]["held_out"], "trained-greedy": plan["questions"]["held_out"], "trained-sampled": plan["questions"]["held_out"]}
    for name in ("first-greedy", "attempts", "trained-greedy", "trained-sampled"):
        parts = program.batches(folder, name)
        if parts:
            records[name] = [r for p in parts for r in p["records"]]
            scores[name] = dict(sql_agent.summary(records[name]), questions=len(records[name]), seconds=sum(p["seconds"] for p in parts),
                                repair=sql_agent.repair(records[name]), **program.memory_gib(parts))
            memory_used[name] = scores[name]["reserved_gib"]
    saved = lambda path: read(folder / path) if (folder / path).exists() else None
    times, trained = {}, {n: found["steps"] for n in TRAININGS if (found := saved(f"{n}/metrics.json"))}
    for name, done in trained.items():
        times["trace_update_seconds" if name == "traces" else "first_update_seconds"] = sum(s["seconds"] for s in done) / len(done)
        times[f"{name}_loss"] = [round(s["loss"], 4) for s in done]
        memory_used[name] = program.memory_gib(done)["reserved_gib"]
    greedy, sampled = (scores[n] if n in scores and scores[n]["questions"] == wanted[n] else None for n in ("trained-greedy", "trained-sampled"))
    update, memory, corrections = saved("update/update.json"), saved("memory.json"), saved("corrections.json")
    if update:
        memory_used["update"] = program.memory_gib(list(update.values()))["reserved_gib"]
    if sampled:
        each = sampled["seconds"] / sampled["episodes"]
        times["sampling_seconds_per_update"] = each * plan["update"]["batch"] * plan["sampled"]["group"]
        if update:                                     # The longest episodes were used. Scaled to those of the mean length.
            mean = sum(s["length"] for r in records["trained-sampled"] for s in r["samples"]) / sampled["episodes"]
            times["update_seconds"] = update["longest"]["seconds"] / update["longest"]["all_tokens"] * mean * plan["update"]["batch"] * plan["sampled"]["group"]
    after = sampled and sampled["repair"]
    values = dict(memory_limit=memory and memory["passed"], failed_attempts=corrections and len(corrections["failed"]),
                  another_query_after_a_failure=after and (after["then_tried_another"] / after["failed"] if after["failed"] else None),
                  repaired=after and after["then_right"] / sampled["episodes"], later_query_changes_result=sampled and sampled["changed"],
                  greedy_score=greedy and greedy["score"], mixed_questions=sampled and sampled["mixed"],
                  reserved_gib=max(memory_used.values()) if update and sampled and len(trained) == 2 else None)
    rules, verdict = program.judged({k: r for k, r in plan["go"].items() if on or not r.get("tool")}, values)
    copied, limit = sampled and sampled["right_copied"], plan["review"]["right_copied"]
    return dict(verdict=verdict, corrections=on, rules=rules, review=dict(right_copied=copied, **limit, needed=copied is not None and copied > limit["max"]),
                scores=scores, times=times, reserved_gib=memory_used, update=update, memory=memory, sessions=saved("sessions.json"), plan_sha256=plan_hash())


# ---- On the owner's computer ----

def build(target, approve):
    """Write one self-contained script. This uploads and starts nothing."""
    check(approve == plan_hash(), f"Needs the owner's yes: --approve {plan_hash()}")
    options = dict(program=Path(__file__).name, store=sql_main.COLAB_STORE, hours=read(PLAN)["limits"]["session_hours"], after=sql_main.COLAB_INPUT,
                   parts=("supervised", "held_out"), lanes=[[RUN]])
    Path(target).write_text(sql_main.script_of(options, sql_main.bundle("sql_repair_check"), "colab"), encoding="utf-8", newline="\n")
    print(f"Nothing was started. Start: python sql_main_colab.py {target} FOLDER_FOR_THE_RUN --session sql-repair")


def switch(on, plan=PLAN, main=sql_main.PLAN):
    """Turn the corrections on or off in both plans. Both then have other hashes, and need the owner's yes again."""
    texts = {}
    for path in (plan, main):
        text, old = path.read_text(encoding="utf-8"), f'"on": {json.dumps(not on)}'
        check(text.count(old) == 1, f"{path.name} already has this, or was changed")
        texts[path] = text.replace(old, f'"on": {json.dumps(on)}')
    old = read(main)["check_plan_sha256"]
    new = hashlib.sha256(texts[plan].encode()).hexdigest()
    check(texts[main].count(old) == 1, "The main plan names its check more than once")
    texts[main] = texts[main].replace(old, new)
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "build", "report", "switch", "work"))
    parser.add_argument("path", nargs="?")
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--store", type=Path, help="Only inside a session")
    parser.add_argument("--models", type=Path, help="Only inside a session")
    parser.add_argument("--lanes", help="Only inside a session")
    parser.add_argument("--deadline", type=float, help="Only inside a session")
    args = parser.parse_args()
    if args.action == "switch":
        check(args.path in ("on", "off"), "Needs on or off")
        switch(args.path == "on")
    if args.action in ("show", "switch"):
        print("Corrections:", "on" if read(PLAN)["corrections"]["on"] else "off", "\nPlan hash:", plan_hash())
    elif args.action == "build":
        build(args.path, args.approve)
    elif args.action == "report":
        print(json.dumps(report(Path(args.path)), indent=1))
    else:
        work(args.path, args.store, args.models, args.deadline)
