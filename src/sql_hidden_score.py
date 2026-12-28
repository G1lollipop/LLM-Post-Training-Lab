"""Final scoring of the hidden-schema experiment on the owner's computer. Rules: HIDDEN_SCHEMA_PLAN.md, section 3. Settings: sql_hidden_score.json.

    python sql_hidden_score.py setup FOLDER --models DIR --spider DIR --evaluator DIR     Copies the code and checks every pinned file. Starts nothing
    python sql_hidden_score.py add FOLDER RUNS                                            Copies the finished adapters from the folder of the Kaggle sessions
    python sql_hidden_score.py lock FOLDER                                                Only when all seeds have both arms. Then the models are fixed
    python sql_hidden_score.py report FOLDER                                              The two verdicts, once everything is scored

CONTINUE.cmd scores, and CONTINUE-HIDDEN.vbs does the same without a window and writes hidden.log. PAUSE.cmd ends it at any moment and frees the GPU.
Every batch is saved. Spider test and dev are read by `questions` only, and only with the lock.

Order: Spider test with the untrained models and all adapters. Then Spider dev with the official suites, only if `grpo` minus `self` is above 0 on the
test, because nothing else can change by it. Now the report has both verdicts, and before that no score is printed. The official model with 3 examples
comes last. No rule needs it, so the report does not wait for it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from e10_data import HERE, check, checksum, freeze, read
from e13_stats import exact
import sql_baselines as local
import sql_hidden_full as full
from sql_hidden_pilot import FILES
from sql_main_stats import analyze

CONFIG = HERE / "sql_hidden_score.json"
MAIN = read(HERE / "sql_main_plan.json")               # The pins of the official evaluator.
HIDDEN = """' Same as CONTINUE.cmd, but without a window. Output goes to hidden.log. PAUSE.cmd still stops it.
Set sh = CreateObject("WScript.Shell")
Set fs = CreateObject("Scripting.FileSystemObject")
here = fs.GetParentFolderName(WScript.ScriptFullName)
If fs.FileExists(here & "\\pause.txt") Then fs.DeleteFile here & "\\pause.txt"
sh.Run "cmd.exe /c \"\"\"\"{python}\"\" -u \"\"\" & here & "\\code\\sql_hidden_score.py\"\" run \"\"\" & here & "\\.\"\" >> \"\"\" & here & "\\hidden.log\"\" 2>&1\"\"\", 0, False
"""


# ---- The two verdicts. Fixed with the approval hash, before any training ----

def first_result(grpo, base, official, databases, rules):
    """`grpo` minus the untrained model with the same prompt, and the distance to the official model. A run is a list of 0 and 1 for each seed."""
    same = lambda one: [one] * len(grpo)
    gain, distance = (analyze(grpo, same(one), databases, rules["useful"]) for one in (base, official))
    for found in (gain, distance):
        found.pop("verdict")                           # That of another experiment.
    verdict = "learned" if gain["low"] > rules["bar"] else "some gain" if gain["low"] > 0 else "not shown"
    return dict(verdict=verdict, grpo_minus_base=gain, grpo_minus_official=dict(distance, reached=distance["low"] > rules["reached"]))


def second_result(grpo, own, databases, rules, guard=None):
    """`grpo` minus `self`. `guard`: the same difference on Spider dev with the official suites, which only a better result needs."""
    found = analyze(grpo, own, databases, rules["useful"])
    name = found.pop("verdict")
    if name == "better":
        check(guard is not None, "The guard is needed, and it has not run")
        name = "better" if float(exact(guard)) > rules["guard"] else "not confirmed"
    return dict(verdict="equal" if name == "practically equal" else name, grpo_minus_self=found, guard=guard)


def needs_guard(grpo, own, databases, rules):
    return analyze(grpo, own, databases, rules["useful"])["verdict"] == "better"


def mean_difference(arm, other):
    """Over all seeds and questions."""
    mean = lambda rows: sum(map(sum, rows)) / sum(map(len, rows))
    return mean(arm) - mean(other)


# ---- Preparation ----

def names_of(plan, arm=None):
    return [f"s{seed}-{a}" for seed in plan["seeds"] for a in full.ARMS if arm in (None, a)]


def data_files(spider):
    """What the scores depend on, without looking into a question of dev or test: the hashes of the pinned files, and the name and size of every
    database and suite. Hashing gigabytes at every start would take too long."""
    spider, config = Path(spider), read(CONFIG)
    for name, sha256 in config["data_sha256"].items():
        check(checksum(spider / "data" / name) == sha256, f"{name} is not the pinned file of Spider")
    files = sorted((p.relative_to(spider).as_posix(), p.stat().st_size) for part in ("data/database", "suites") for p in (spider / part).rglob("*.sqlite"))
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def check_evaluator(folder):
    for name, sha256 in MAIN["evaluator"]["files"].items():
        check(checksum(Path(folder) / name) == sha256, f"{name} is not the pinned file of the official evaluator")


def setup(folder, models, spider, evaluator):
    """A folder of its own with a copy of the code. The models and the data are only read, where they are."""
    import sql_agent_check as program
    folder = Path(folder).resolve()
    check(not folder.exists(), f"{folder} exists already")
    for name, model in read(program.PLAN)["models"].items():
        for file, sha256 in model["files"].items():
            check(checksum(Path(models) / name / file) == sha256, f"{file} is not the pinned file")
    check_evaluator(evaluator)
    data_files(spider)
    (folder / "code").mkdir(parents=True)
    for name in full.files():
        shutil.copyfile(HERE / name, folder / "code" / name)
    freeze(folder / "paths.json", {k: str(Path(v).resolve()) for k, v in dict(models=models, spider=spider, evaluator=evaluator).items()})
    for name, text in local.COMMANDS.items():
        (folder / name).write_text(text.replace("sql_baselines.py", "sql_hidden_score.py").replace("SQL baselines", "Hidden schema scores").format(python=sys.executable),
                                   encoding="oem", newline="\r\n")
    (folder / "CONTINUE-HIDDEN.vbs").write_text(HIDDEN.format(python=sys.executable), encoding="oem", newline="\r\n")
    print("Ready. Nothing was started.")


def add(folder, runs):
    """Copy both adapters of every finished seed once, with their measurements. Checks the hashes that the session has written."""
    from sql_hidden_full_kaggle import progress
    folder, plan = Path(folder), read(full.PLAN)
    for seed, state in progress(runs).items():
        if not state["finished"]:
            continue
        store, listed = state["part"] / "output" / full.NAME, state["part"] / "output" / full.NAME / FILES
        listed = read(listed) if listed.exists() else {}
        for name in (f"s{seed}-{arm}" for arm in full.ARMS):
            target, train = folder / "adapters" / name, store / name / "train"
            wanted = [p for p in (*(train / "adapter").iterdir(), *(train / f"{n}.json" for n in ("metrics", "failed", "replays"))) if p.exists()]
            check(all(listed.get(p.relative_to(store).as_posix(), checksum(p)) == checksum(p) for p in wanted), f"A file of {name} is damaged. Repeat the download")
            batches = [read(p) for p in sorted((store / name / "rollouts").glob("batch-*.json"))]
            run = dict(seed=seed, approval=read(store / "full.json")["approval"], sampled_batches=len(batches), sampling_seconds=sum(b["seconds"] for b in batches),
                       right_episodes=sum(s["reward"] for b in batches for r in b["records"] for s in r["samples"]) if batches else None)
            if not target.exists():
                check(not (folder / "lock.json").exists(), "The models are locked. No run may be added")
                part = target.with_suffix(".part")
                shutil.rmtree(part, ignore_errors=True)
                part.mkdir(parents=True)
                for path in wanted:
                    shutil.copyfile(path, part / path.name)
                freeze(part / "run.json", run)
                part.replace(target)
                print("Added", name)
            check(read(target / "run.json") == run and all(checksum(target / p.name) == checksum(p) for p in wanted), f"{name} differs from the copy that is already here")


def whole_run(folder, plan, name):
    """The adapter is complete, and has the updates that the rules give it. Only a run whose training failed may have fewer."""
    path, arm = folder / "adapters" / name, name.split("-")[1]
    check((path / "progress.json").exists(), f"{name} is missing. Spider test stays closed until every seed has both arms")
    check(read(path / "progress.json")["adapter_sha256"] == checksum(path / "adapter_model.safetensors"), f"The adapter of {name} is not whole")
    run, own = read(path / "run.json"), plan["self"]
    wanted = plan["grpo"]["updates"] if arm == "grpo" else min(own["updates"], plan["passes"] * run["right_episodes"] // own["batch"])
    check(arm == "grpo" or run["sampled_batches"] == plan["grpo"]["updates"], f"{name} has not sampled all questions")
    check((path / "failed.json").exists() or len(read(path / "metrics.json")["steps"]) == wanted, f"{name} does not have {wanted} updates")
    return run


def lock(folder, reason=None):
    """Fix the models, the data and the code. Only then Spider test may be opened."""
    folder, plan = Path(folder).resolve(), read(full.PLAN)
    paths, runs = read(folder / "paths.json"), [whole_run(folder, plan, name) for name in names_of(plan)]
    trained = {r["approval"] for r in runs}
    check(len(trained) == 1, "The runs were trained with different plans or code")
    changed = trained != {full.approval()}
    check(not changed or reason, "This code or these rules are not those that were approved before the training. Only --reason TEXT can go on, and the report will show it")
    check_evaluator(paths["evaluator"])
    try:                                               # Now, and not after the test was opened. The evaluator needs the package sqlparse.
        from spider_check import official
        official(Path(paths["evaluator"]))
    except ImportError as error:
        raise ValueError(f"The official evaluator does not load: {error}") from error
    freeze(folder / "lock.json", dict(approved=trained.pop(), code=full.approval(), reason_for_other_code=reason if changed else None, data=data_files(paths["spider"]),
                                      adapters={n: checksum(folder / "adapters" / n / "adapter_model.safetensors") for n in names_of(plan)}))
    print("Locked. CONTINUE.cmd or CONTINUE-HIDDEN.vbs now opens Spider test.")


def locked(folder):
    path = Path(folder) / "lock.json"
    if not path.exists():
        raise PermissionError("Spider test and dev stay closed until all models are complete and locked")
    value, paths = read(path), read(Path(folder) / "paths.json")
    check(value["code"] == full.approval(), "The code or the rules changed after the lock")
    check(list(value["adapters"]) == names_of(read(full.PLAN)), "The lock does not have all models")
    for name, sha256 in value["adapters"].items():
        check(checksum(Path(folder) / "adapters" / name / "adapter_model.safetensors") == sha256, f"{name} changed after the lock")
    check_evaluator(paths["evaluator"])
    check(value["data"] == data_files(paths["spider"]), "The databases or the suites changed after the lock")
    return value


# ---- Questions ----

def questions(folder, split, runner):
    """One wording of every different query of Spider test, if its correct query runs and finds something. On dev the official suites judge, so there every
    correct query that runs is asked. The rule was fixed on counts alone, and the wording is chosen by a hash."""
    import spider_data
    import sql_hidden
    from spider_check import trivial
    from sql_hidden_check import one_wording
    value, config, tasks, left = locked(folder), read(CONFIG), [], {}
    if split == "test":                                # The one opening. Another lock could never open it again from this folder.
        freeze(Path(folder) / "test-opened.json", dict(adapters=value["adapters"], code=value["code"]))
    items = one_wording(spider_data.load(split, final_evaluation=True), config["salt"])
    for item in items:
        try:
            task, = sql_hidden.prepare([item], runner, final=True)
        except ValueError:
            left[item["id"]] = "the correct query does not run"
            continue
        if split == "test" and trivial(task["gold"]):
            left[item["id"]] = "the correct result is empty, NULL or 0"
        else:
            tasks.append(task)
    freeze(Path(folder) / f"{split}-questions.json", dict(questions=[t["id"] for t in tasks], left_out=left, databases=len({t["db_id"] for t in tasks}), expected=config["expected_questions"][split]))
    return tasks


# ---- Scoring ----

def score(folder, need_gpu=True):
    import spider_data
    import sql_agent_train as training
    import sql_hidden
    from spider_sql import FINAL_ROWS
    from sql_hidden_runner import HiddenRunner
    folder = Path(folder)
    value, paths, rules = locked(folder), read(folder / "paths.json"), read(CONFIG)["rules"]
    models = Path(paths["models"])
    os.environ["SPIDER_DIR"] = paths["spider"]
    with patch.object(local, "CONFIG", CONFIG), local.setting(folder, need_gpu) as (config, out), HiddenRunner(max_rows=FINAL_ROWS) as runner, sql_hidden.installed():
        def play(split, name, tasks, examples=()):
            how = config["untrained"].get(name)
            adapter = None if how else folder / "adapters" / name
            local.score_part(out / split / name, f"{split} {name}", models / (how["model"] if how else "base"), adapter, tasks, config["settings"], runner, examples)
            training.release()
        tasks = questions(folder, "test", runner)
        for name in [n for n in config["untrained"] if n != config["last"]] + list(value["adapters"]):
            play("test", name, tasks)
        table, databases = rights_of(folder, "test")
        needed = needs_guard(*(rows_of(table, arm) for arm in full.ARMS), databases, rules)
        freeze(folder / "guard.json", dict(needed=needed))
        if needed:
            asked = questions(folder, "dev", runner)
            for name in value["adapters"]:
                play("dev", name, asked)
            for name in value["adapters"]:
                official_scores(folder, name)
        report(folder)
        known = {x["id"]: x for x in spider_data.load_part("supervised")}
        play("test", config["last"], tasks, sql_hidden.prepare([known[i] for i in config["examples"]], runner))
    report(folder)


def records_of(folder, split, name):
    """The answers of one model, one for each question. Fails if one is missing."""
    asked = read(Path(folder) / f"{split}-questions.json")["questions"]
    found = {r["id"]: r for p in (Path(folder) / "results" / split / name).glob("batch-*.json") for r in read(p)["records"]}
    check(sorted(found) == sorted(asked), f"Not finished: {split} {name}")
    return [found[i] for i in sorted(asked)]


def rights_of(folder, split, wanted=None):
    """({model: its 0 and 1 in the order of the question IDs}, the database of each question)."""
    wanted = wanted or [n for n in read(CONFIG)["untrained"] if n != read(CONFIG)["last"]] + names_of(read(full.PLAN))
    records = {n: records_of(folder, split, n) for n in wanted}
    return {n: [r["samples"][0]["reward"] for r in rows] for n, rows in records.items()}, [r["db_id"] for r in records[wanted[0]]]


def rows_of(table, arm):
    return [table[name] for name in names_of(read(full.PLAN), arm)]


def official_scores(folder, name):
    """{question: [right, databases left out, 1 if the official parser cannot read the query]} on dev. Saved for each database, because the suites are large."""
    from spider_check import Remember, official
    from spider_sql import FINAL_ROWS, Runner
    import spider_data
    from sql_main_score import official_right
    folder, found, by_database = Path(folder), {}, {}
    for record in records_of(folder, "dev", name):
        by_database.setdefault(record["db_id"], []).append(record)
    missing = {db: rows for db, rows in by_database.items() if not (folder / f"results/dev/{name}/official-{db}.json").exists()}
    if missing:
        locked(folder)
        paths = read(folder / "paths.json")
        rule, items = official(Path(paths["evaluator"])), {x["id"]: x for x in spider_data.load("dev", final_evaluation=True)}
        with Runner(max_rows=FINAL_ROWS) as process:
            for db, rows in missing.items():
                suite, runner = sorted((Path(paths["spider"]) / "suites" / db).glob("*.sqlite")), Remember(process)
                check(suite, f"No official test suite for {db}")
                local.durable_json(folder / f"results/dev/{name}/official-{db}.json", {r["id"]: official_right(rule, runner, items[r["id"]], r["samples"][0], suite) for r in rows})
        print("Official suites:", name, flush=True)
    for db in by_database:
        found.update(read(folder / f"results/dev/{name}/official-{db}.json"))
    return found


# ---- Report ----

def last_right(record):
    """The last query was right, also if the episode did not end in time."""
    queries = record["samples"][0]["queries"]
    return int(bool(queries) and queries[-1]["verdict"] == "same" and queries[-1]["reads_table"])


def compute(folder, plan):
    """T4 hours of the arms, really used. The rule fixed the updates from the times of the pilot, and nothing was changed later."""
    found = {}
    for name in names_of(plan):
        path = Path(folder) / "adapters" / name
        run, steps = read(path / "run.json"), read(path / "metrics.json")["steps"]
        moves = read(path / "replays.json") if (path / "replays.json").exists() else []
        found[name] = dict(hours=(run["sampling_seconds"] + sum(s["seconds"] for s in steps)) / 3600, updates=len(steps), right_episodes=run["right_episodes"],
                           failed=read(path / "failed.json")["error"] if (path / "failed.json").exists() else None, moves=len(moves), moves_without_a_check=sum(m["gap"] is None for m in moves))
    total = {arm: sum(found[n]["hours"] for n in names_of(plan, arm)) for arm in full.ARMS}
    return dict(runs=found, hours=total, self_to_grpo=total["self"] / total["grpo"] if total["grpo"] else None)


def report(folder):
    """The two results by the fixed rules. Fails while anything that a rule needs is missing. The last model is only a reference."""
    import sql_hidden
    folder, config, plan = Path(folder), read(CONFIG), read(full.PLAN)
    value, rules = locked(folder), config["rules"]
    table, databases = rights_of(folder, "test")
    grpo, own, guard, suites = rows_of(table, "grpo"), rows_of(table, "self"), None, None
    if needs_guard(grpo, own, databases, rules):
        official = {n: official_scores(folder, n) for n in names_of(plan)}
        ids = sorted(official[names_of(plan)[0]])
        dev = {n: [rows[i][0] for i in ids] for n, rows in official.items()}
        guard = mean_difference(rows_of(dev, "grpo"), rows_of(dev, "self"))
        suites = dict(questions=len(ids), scores={n: sum(r) / len(r) for n, r in dev.items()}, databases_left_out={n: sum(x[1] for x in r.values()) for n, r in official.items()},
                      not_read_by_the_official_parser={n: sum(x[2] for x in r.values()) for n, r in official.items()})
    records = {n: records_of(folder, "test", n) for n in table}
    try:
        records[config["last"]] = records_of(folder, "test", config["last"])
    except ValueError:
        pass
    ended = {n: list(map(last_right, rows)) for n, rows in records.items()}
    first = first_result(grpo, table["base-0"], table["official-0"], databases, rules)
    without = mean_difference(rows_of(ended, "grpo"), [ended["base-0"]])
    first["gain_of_the_last_query"], first["gain_by_ending_in_time"] = without, first["grpo_minus_base"]["delta"] - without
    opened = read(folder / "test-questions.json")
    result = dict(
        not_finished=[] if config["last"] in records else [config["last"]], first=first, second=second_result(grpo, own, databases, rules, guard), guard_on_dev=suites, rules=rules, seeds=plan["seeds"],
        questions=dict(asked=len(databases), databases=opened["databases"], expected=opened["expected"], left_out=len(opened["left_out"])),
        judge="one database for each question of Spider test, greedy", scores={n: sum(r["samples"][0]["reward"] for r in rows) / len(rows) for n, rows in records.items()},
        compute=compute(folder, plan), approved=value["approved"], code=value["code"], reason_for_other_code=value["reason_for_other_code"],
        details={n: {k: v for k, v in sql_hidden.summary(rows).items() if k in ("last_query_right", "statuses", "called", "invalid", "tokens", "lookups")} for n, rows in records.items()})
    local.durable_json(folder / "report.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "add", "lock", "run", "pause", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("runs", type=Path, nargs="?", help="For add: the folder of the Kaggle sessions")
    for option in ("--models", "--spider", "--evaluator"):
        parser.add_argument(option, type=Path)
    parser.add_argument("--reason", help="For lock: why the code differs from the approved one")
    args = parser.parse_args()
    if args.action in ("run", "pause"):
        sys.exit(local.run(args.folder, score) if args.action == "run" else local.pause(args.folder))
    local.settle(local.kernel())
    if args.action == "setup":
        setup(args.folder, args.models, args.spider, args.evaluator)
    elif args.action == "add":
        add(args.folder, args.runs)
    elif args.action == "lock":
        lock(args.folder, args.reason)
    else:
        report(args.folder)
