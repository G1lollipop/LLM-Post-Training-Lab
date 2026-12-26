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


def prompt_hash():
    """The text that tells every model what counts, and the reply that the traces end with."""
    return hashlib.sha256(f"{sql_agent.SYSTEM}\n{sql_agent.DONE}".encode()).hexdigest()


def questions(plan, tok, runner):
    """Parts of the questions of the first check. No held-out question is used that nobody has looked at."""
    known, wanted = program.load_tasks(read(program.PLAN), tok, runner), plan["questions"]
    found = dict(ordinary=known["traces"][slice(*wanted["ordinary"])], attempts=known["traces"][slice(*wanted["attempts"])],
                 held_out=known["held_out"][:wanted["held_out"]])
    check(prompt_hash() == plan["answer"]["prompt_sha256"], "The prompt differs from the plan")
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


def unfinished(folder, plan, records):
    """Every part that is missing, failed or not whole, with the reason. The verdict is never "go" while there is one."""
    found, held_out, group = {}, plan["questions"]["held_out"], plan["sampled"]["group"]
    for name in TRAININGS:
        path, wanted = folder / name / "metrics.json", plan["training"]["updates"]
        done = len(read(path)["steps"]) if path.exists() else 0
        if (folder / name / "failed.json").exists():
            found[name] = f"The training failed after {done} of {wanted} updates: {read(folder / name / 'failed.json')['error']}"
        elif done != wanted:
            found[name] = f"{done} of {wanted} updates"
    parts = {"first-greedy": (held_out, 1), "trained-greedy": (held_out, 1), "trained-sampled": (held_out, group)}
    if plan["corrections"]["on"]:
        start, end = plan["questions"]["attempts"]
        parts["attempts"] = end - start, 1
        if not (folder / "corrections.json").exists():
            found["corrections"] = "There is no corrections.json"
    for name, (questions_, samples) in parts.items():
        rows = records.get(name, [])
        whole = {r["id"] for r in rows if len(r["samples"]) == samples}
        if not len(whole) == len(rows) == questions_:
            found[name] = f"{len(whole)} of {questions_} questions have {samples} samples, in {len(rows)} records"
    path, wanted = folder / "update/update.json", plan["update"]["batch"] * group
    done = read(path)["longest"]["episodes"] if path.exists() else 0
    if done != wanted:
        found["update"] = f"{done} of {wanted} episodes"
    return found


def report(folder, plan=None):
    """Everything measured so far, and the verdict. sql_main_stats.numbers() reads it. A part that is not whole gives no value."""
    plan, scores, memory_used, records = plan or read(PLAN), {}, {}, {}
    on = plan["corrections"]["on"]
    for name in ("first-greedy", "attempts", "trained-greedy", "trained-sampled"):
        parts = program.batches(folder, name)
        if parts:
            records[name] = [r for p in parts for r in p["records"]]
            scores[name] = dict(sql_agent.summary(records[name]), questions=len(records[name]), seconds=sum(p["seconds"] for p in parts),
                                repair=sql_agent.repair(records[name]), **program.memory_gib(parts))
            memory_used[name] = scores[name]["reserved_gib"]
    saved = lambda path: read(folder / path) if (folder / path).exists() else None
    missing = unfinished(folder, plan, records)
    trained_whole = not missing.keys() & set(TRAININGS)
    times, trained = {}, {n: found["steps"] for n in TRAININGS if (found := saved(f"{n}/metrics.json")) and found["steps"]}
    for name, done in trained.items():
        times["trace_update_seconds" if name == "traces" else "first_update_seconds"] = sum(s["seconds"] for s in done) / len(done)
        times[f"{name}_loss"] = [round(s["loss"], 4) for s in done]
        memory_used[name] = program.memory_gib(done)["reserved_gib"]
    greedy, sampled = (scores[n] if trained_whole and n not in missing else None for n in ("trained-greedy", "trained-sampled"))
    update, memory, corrections = None if "update" in missing else saved("update/update.json"), saved("memory.json"), saved("corrections.json")
    if update:
        memory_used["update"] = program.memory_gib(list(update.values()))["reserved_gib"]
    if sampled:
        each = sampled["seconds"] / sampled["episodes"]
        times["sampling_seconds_per_update"] = each * plan["update"]["batch"] * plan["sampled"]["group"]
        if update:                                     # The longest episodes were used. Scaled to those of the mean length.
            mean = sum(s["length"] for r in records["trained-sampled"] for s in r["samples"]) / sampled["episodes"]
            times["update_seconds"] = update["longest"]["seconds"] / update["longest"]["all_tokens"] * mean * plan["update"]["batch"] * plan["sampled"]["group"]
    after = sampled and sampled["repair"]
    values = dict(memory_limit=memory and memory["passed"], failed_attempts=len(corrections["failed"]) if corrections and not missing.keys() & {"first", "attempts"} else None,
                  another_query_after_a_failure=after and (after["then_tried_another"] / after["failed"] if after["failed"] else None),
                  repaired=after and after["then_right"] / sampled["episodes"], later_query_changes_result=sampled and sampled["changed"],
                  greedy_score=greedy and greedy["score"], mixed_questions=sampled and sampled["mixed"],
                  reserved_gib=max(memory_used.values()) if not missing else None)
    rules, verdict = program.judged({k: r for k, r in plan["go"].items() if on or not r.get("tool")}, values)
    copied, limit = sampled and sampled["right_copied"], plan["review"]["right_copied"]
    return dict(verdict="incomplete" if missing and verdict == "go" else verdict, unfinished=missing, corrections=on, rules=rules, review=dict(right_copied=copied, **limit, needed=copied is not None and copied > limit["max"]),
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
