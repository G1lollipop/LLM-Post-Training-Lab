"""Final scoring of the hidden-schema experiment on the owner's computer. Rules: HIDDEN_SCHEMA_PLAN.md, section 3. Settings: sql_hidden_score.json.

    python sql_hidden_score.py setup FOLDER --models DIR --spider DIR --evaluator DIR     Copies the code and checks every pinned file. Starts nothing
    python sql_hidden_score.py add FOLDER RUNS                                            Copies the finished adapters from the folder of all sessions
    python sql_hidden_score.py lock FOLDER [--reason TEXT]                                Only when all seeds have both arms. Then the models are fixed
    python sql_hidden_score.py accept FOLDER test --reason TEXT                           Only if Spider test has another number of questions than expected
    python sql_hidden_score.py report FOLDER                                              The two verdicts, once everything is scored

CONTINUE.cmd scores, and CONTINUE-HIDDEN.vbs does the same without a window and writes hidden.log. PAUSE.cmd ends it at any moment and frees the GPU.
Every batch is saved. Spider test and dev are read by `questions` only, and only with the lock.

Order: Spider test with the untrained models and all adapters. Then Spider dev with the official suites, only if `grpo` minus `self` is above 0 on the
test, because nothing else can change by it. Now the report has both verdicts, and before that no score is printed. The official model with 3 examples
comes last. No rule needs it, so the report does not wait for it.
"""
import argparse
from collections import Counter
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


def check_data(spider):
    """Every byte that the scores depend on, without reading a question of dev or test: the three files of Spider, all its databases and all suites."""
    spider, config = Path(spider), read(CONFIG)
    for name, sha256 in config["data_sha256"].items():
        check(checksum(spider / "data" / name) == sha256, f"{name} is not the pinned file of Spider")
    files = sorted((p.relative_to(spider).as_posix(), checksum(p)) for part in ("data/database", "suites") for p in (spider / part).rglob("*.sqlite"))
    check(hashlib.sha256(json.dumps(files).encode()).hexdigest() == config["databases_sha256"], "The databases or the suites are not the pinned ones")


def check_models(models):
    import sql_agent_check as program
    for name, model in read(program.PLAN)["models"].items():
        for file, sha256 in model["files"].items():
            check(checksum(Path(models) / name / file) == sha256, f"{file} is not the pinned file")


def check_evaluator(folder):
    for name, sha256 in MAIN["evaluator"]["files"].items():
        check(checksum(Path(folder) / name) == sha256, f"{name} is not the pinned file of the official evaluator")


def setup(folder, models, spider, evaluator):
    """A folder of its own with a copy of the code. The models and the data are only read, where they are."""
    folder = Path(folder).resolve()
    check(not folder.exists(), f"{folder} exists already")
    check_models(models)
    check_evaluator(evaluator)
    check_data(spider)
    (folder / "code").mkdir(parents=True)
    for name in full.files():
        shutil.copyfile(HERE / name, folder / "code" / name)
    freeze(folder / "paths.json", {k: str(Path(v).resolve()) for k, v in dict(models=models, spider=spider, evaluator=evaluator).items()})
    for name, text in local.COMMANDS.items():
        (folder / name).write_text(text.replace("sql_baselines.py", "sql_hidden_score.py").replace("SQL baselines", "Hidden schema scores").format(python=sys.executable),
                                   encoding="oem", newline="\r\n")
    (folder / "CONTINUE-HIDDEN.vbs").write_text(HIDDEN.format(python=sys.executable), encoding="oem", newline="\r\n")
    print("Ready. Nothing was started.")


def stores_of(runs):
    """{seed: the output of its sessions}, if both arms are finished. From Kaggle, or from the folder of a seed that ran on another machine."""
    from sql_hidden_full_kaggle import progress
    found = {}
    for seed, state in progress(runs).items():
        other = full.elsewhere(runs, seed) / full.NAME
        ready = [state["part"] / "output" / full.NAME] if state["finished"] else []
        if (other / FILES).exists() and all(full.finished(other / f"s{seed}-{arm}") for arm in full.ARMS):
            ready.append(other)
        check(len(ready) < 2, f"Seed {seed} ran on Kaggle and on another machine")
        found.update({seed: store for store in ready})
    return found


def add(folder, runs):
    """Copy both adapters of every finished seed once, with their measurements. Every file must be in the list that the session has written, and every run
    must be the one of this seed and arm, trained by the approved code on any machine. What `self` had to learn follows from its rollouts."""
    from e10_data import order_hash
    from sql_agent_check import ids_hash
    folder, plan = Path(folder), read(full.PLAN)
    base = Path(read(folder / "paths.json")["models"]) / "base"
    code = full.hashes()
    for seed, store in stores_of(runs).items():
        listed, session, own = read(store / FILES), read(store / "full.json"), store / f"s{seed}-self"
        for path in (p for n in names_of(dict(seeds=[seed])) for p in (store / n).rglob("*") if p.is_file()):
            name = path.relative_to(store).as_posix()
            check(listed.get(name) == checksum(path), f"{name} is damaged, or not in {FILES}. Repeat the download")
        check(session["seed"] == seed, f"The sessions of seed {seed} have trained seed {session['seed']}")
        if session["approval"] == full.approval():     # Otherwise `lock` needs a reason.
            other = [n for n in code if session["code"].get(n, code[n]) != code[n]]
            check("sql_agent_train.py" in session["code"] and not other, f"Seed {seed} was trained with other code than the approved one: {', '.join(other)}")
        batches, sampled = [read(p) for p in sorted((own / "rollouts").glob("batch-*.json"))], read(own / "rollouts/settings.json")
        asked = [r["id"] for b in batches for r in b["records"]]
        check(ids_hash([dict(id=i) for i in asked]) == plan["questions_sha256"][str(seed)], f"s{seed}-self has not sampled the questions of this seed")
        check((sampled["settings"], sampled["adapter"], sampled["examples"]) == (dict(plan["rollouts"], seed=seed), None, []), f"s{seed}-self was sampled with other settings")
        right = full.right_episodes(own, plan["rollouts"]["group"])
        for arm, order in (("grpo", asked), ("self", [t["id"] for t in full.supervised(plan, seed, right)[0]])):
            name = f"s{seed}-{arm}"
            target, train = folder / "adapters" / name, store / name / "train"
            machine = read(train / "environment.json")
            wanted = [p for p in (*(train / "adapter").iterdir(), *(train / f"{n}.json" for n in ("metrics", "failed", "replays"))) if p.exists()]
            run = dict(approval=session["approval"], machine=dict(place=session["machine"], **{k: machine[k] for k in ("gpu", "cuda", "python", "versions")}), order_sha256=order_hash(order), start_sha256=checksum(store / name / "start/adapter_model.safetensors"),
                       sampling_seconds=sum(b["seconds"] for b in batches) if arm == "self" else 0, right_episodes=len(right) if arm == "self" else None,
                       files={p.name: checksum(p) for p in wanted})
            if not target.exists():
                check(not (folder / "lock.json").exists(), "The models are locked. No run may be added")
                part = target.with_suffix(".part")
                shutil.rmtree(part, ignore_errors=True)
                part.mkdir(parents=True)
                for path in wanted:
                    shutil.copyfile(path, part / path.name)
                freeze(part / "run.json", run)
                whole_run(part, plan, name, base)
                part.replace(target)
                print("Added", name)
            check(read(target / "run.json") == run, f"{name} differs from the copy that is already here")


def planned(plan, name, run):
    """The recipe of a run. Few right episodes give `self` fewer updates by the limit of the passes."""
    seed, arm = full.split(name)
    return plan["grpo"] if arm == "grpo" else full.supervised(plan, seed, list(range(run["right_episodes"])))[1]


def whole_run(path, plan, name, base):
    """This is the run of this seed and arm, complete and unchanged. Returns what was not as planned, which only a written reason can accept."""
    import sql_hidden
    from sql_agent import MAX_NEW
    check((path / "run.json").exists(), f"{name} is missing. Spider test stays closed until every seed has both arms")
    (seed, arm), run = full.split(name), read(path / "run.json")
    check({p.name: checksum(p) for p in path.iterdir() if p.name != "run.json"} == run["files"], f"The files of {name} have changed")
    lost = {"adapter_config.json", "adapter_model.safetensors", "progress.json", "metrics.json"} - set(run["files"])
    check(not lost, f"{name} has no {', '.join(sorted(lost))}")
    progress, steps, recipe = read(path / "progress.json"), len(read(path / "metrics.json")["steps"]), planned(plan, name, run)
    settings, expected = progress["settings"], dict(
        phase=dict(grpo="grpo", self="more")[arm], seed=seed, recipe=recipe, limits=[sql_hidden.MAX_CALLS, MAX_NEW], order_sha256=run["order_sha256"], start_sha256=run["start_sha256"],
        model_sha256=checksum(base / "config.json"))
    wrong = [k for k, v in expected.items() if settings.get(k) != v]
    check(not wrong, f"{name} is not the run of this seed and arm: other {', '.join(wrong)}")
    check(progress["adapter_sha256"] == run["files"]["adapter_model.safetensors"], f"The adapter of {name} is not whole")
    check(progress["updates"] == steps <= recipe["updates"], f"The measurements of {name} do not fit its updates")
    failed = read(path / "failed.json")["error"] if "failed.json" in run["files"] else None
    return [f"{name} failed: {failed}"] * bool(failed) + [f"{name} has {steps} of {recipe['updates']} updates"] * (steps < recipe["updates"])


def check_loading(folder, names, base):
    """Load every adapter on the CPU and find its weights again. An error here costs nothing. After the test is open, it would come too late."""
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    from sql_train import load_base
    model = load_base(base)[1]
    for name in names:
        path, how = str(folder / "adapters" / name), dict(adapter_name=name, local_files_only=True, torch_device="cpu")
        try:
            if isinstance(model, PeftModel):
                model.load_adapter(path, **how)
            else:
                model = PeftModel.from_pretrained(model, path, **how)
            saved, found = load_file(f"{path}/adapter_model.safetensors"), get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
        except Exception as error:                     # Of any kind, from peft and its files.
            raise ValueError(f"{name} does not load: {str(error)[:300]}") from error
        check(saved and saved.keys() == found.keys() and all(torch.equal(saved[k].float(), found[k].float()) for k in saved), f"{name} does not load completely")


def versions():
    """Of the packages that sql_baselines.py does not note."""
    from importlib.metadata import version
    import sqlite3
    return dict({n: version(n) for n in ("peft", "accelerate", "sqlparse")}, sqlite=sqlite3.sqlite_version)


def lock(folder, reason=None):
    """Fix the models, the data and the code. Everything that can be checked is checked here, because only then Spider test may be opened, and only once."""
    folder, plan = Path(folder).resolve(), read(full.PLAN)
    paths, names = read(folder / "paths.json"), names_of(plan)
    base = Path(paths["models"]) / "base"
    unplanned = [text for name in names for text in whole_run(folder / "adapters" / name, plan, name, base)]
    runs = {name: read(folder / "adapters" / name / "run.json") for name in names}
    unplanned += [f"The arms of seed {s} ran on different machines" for s in plan["seeds"] if runs[f"s{s}-grpo"]["machine"] != runs[f"s{s}-self"]["machine"]]
    trained = {run["approval"] for run in runs.values()}
    check(len(trained) == 1, "The runs were trained with different plans or code")
    if trained != {full.approval()}:
        unplanned.append("This code or these rules are not those that were approved before the training")
    check(not unplanned or reason, f"Not as planned: {'; '.join(unplanned)}. Only --reason TEXT can go on, and the report will show it")
    check_evaluator(paths["evaluator"])
    try:                                               # Now, and not after the test was opened. The evaluator needs the package sqlparse.
        from spider_check import official
        official(Path(paths["evaluator"]))
    except ImportError as error:
        raise ValueError(f"The official evaluator does not load: {error}") from error
    check_data(paths["spider"])
    check_models(paths["models"])
    check_loading(folder, names, base)
    freeze(folder / "lock.json", dict(approved=trained.pop(), code=full.approval(), not_as_planned=unplanned, reason=reason if unplanned else None, versions=versions(),
                                      adapters={n: run["files"] for n, run in runs.items()}))
    print("Locked. CONTINUE.cmd or CONTINUE-HIDDEN.vbs now opens Spider test.")


def locked(folder):
    path = Path(folder) / "lock.json"
    if not path.exists():
        raise PermissionError("Spider test and dev stay closed until all models are complete and locked")
    value, paths = read(path), read(Path(folder) / "paths.json")
    check(value["code"] == full.approval(), "The code or the rules changed after the lock")
    check(value["versions"] == versions(), "The packages changed after the lock")
    check(list(value["adapters"]) == names_of(read(full.PLAN)), "The lock does not have all models")
    for name, files in value["adapters"].items():
        check(all(checksum(Path(folder) / "adapters" / name / n) == sha256 for n, sha256 in files.items()), f"{name} changed after the lock")
    check_evaluator(paths["evaluator"])
    check_data(paths["spider"])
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
    expected, accepted = config["expected_questions"][split], Path(folder) / f"{split}-count.json"
    freeze(Path(folder) / f"{split}-questions.json", dict(questions=[t["id"] for t in tasks], left_out=left, databases=len({t["db_id"] for t in tasks}), expected=expected))
    check(len(tasks) == expected or accepted.exists(), f"Spider {split} has {len(tasks)} questions and not {expected}. Nothing was scored. {split}-questions.json says what was left out. "
                                                       f"Only `accept` with --reason TEXT can go on, and the report will show it")
    return tasks


def accept(folder, split, reason):
    """Go on with another number of questions than expected. Written before any answer on them is there."""
    found = read(Path(folder) / f"{split}-questions.json")
    check(reason and len(found["questions"]) != found["expected"], "Needs --reason TEXT, and only another number of questions needs it")
    freeze(Path(folder) / f"{split}-count.json", dict(questions=len(found["questions"]), expected=found["expected"], reason=reason))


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
    records = [r for p in (Path(folder) / "results" / split / name).glob("batch-*.json") for r in read(p)["records"]]
    found = {r["id"]: r for r in records}
    check(len(found) == len(records), f"{split} {name} has two answers to one question")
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
    """{question: [right, unused, 1 if the official parser cannot read the query]} on dev. Saved for each database, because the suites are large."""
    from spider_check import Remember, official
    from spider_sql import FINAL_ROWS, Runner
    import spider_data
    from sql_main_score import official_right, spider_dir
    folder, found, by_database = Path(folder), {}, {}
    for record in records_of(folder, "dev", name):
        by_database.setdefault(record["db_id"], []).append(record)
    missing = {db: rows for db, rows in by_database.items() if not (folder / f"results/dev/{name}/official-{db}.json").exists()}
    if missing:
        locked(folder)
        paths = read(folder / "paths.json")
        with spider_dir(paths["spider"]):
            rule, items = official(Path(paths["evaluator"])), {x["id"]: x for x in spider_data.load("dev", final_evaluation=True)}
        with Runner(max_rows=FINAL_ROWS) as process:
            for db, rows in missing.items():
                suite, runner = sorted((Path(paths["spider"]) / "suites" / db).glob("*.sqlite")), Remember(process)
                check(suite, f"No official test suite for {db}")
                local.durable_json(folder / f"results/dev/{name}/official-{db}.json", {r["id"]: official_right(rule, runner, items[r["id"]], r["samples"][0], suite) for r in rows})
        print("Official suites:", name, flush=True)
    for db, rows in by_database.items():
        found.update(saved := read(folder / f"results/dev/{name}/official-{db}.json"))
        check(saved.keys() == {r["id"] for r in rows}, f"official-{db}.json of {name} has other questions")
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
        wanted = planned(plan, name, run)["updates"]
        moves = read(path / "replays.json") if (path / "replays.json").exists() else []
        found[name] = dict(machine={k: v for k, v in run["machine"].items() if k != "versions"}, hours=(run["sampling_seconds"] + sum(s["seconds"] for s in steps)) / 3600, updates=len(steps), planned_updates=wanted, right_episodes=run["right_episodes"],
                           cut_by_the_limit_of_passes=wanted < plan[full.split(name)[1]]["updates"],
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
        mean = lambda some: {n: sum(r) / len(r) for n, r in some.items()}
        single = {n: [r["samples"][0]["reward"] for r in records_of(folder, "dev", n)] for n in dev}
        suites = dict(questions=len(ids), scores_with_the_suites=mean(dev), scores_on_one_database=mean(single),
                      grpo_minus_self_on_one_database=mean_difference(rows_of(single, "grpo"), rows_of(single, "self")),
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
    opened, counts = read(folder / "test-questions.json"), {s: read(p) for s in ("test", "dev") if (p := folder / f"{s}-count.json").exists()}
    result = dict(
        not_as_planned=value["not_as_planned"], reason=value["reason"], other_number_of_questions=counts, not_finished=[] if config["last"] in records else [config["last"]], first=first, second=second_result(grpo, own, databases, rules, guard), guard_on_dev=suites, rules=rules, seeds=plan["seeds"],
        questions=dict(asked=len(databases), databases=opened["databases"], expected=opened["expected"], left_out=dict(Counter(opened["left_out"].values()))),
        judge="one database for each question of Spider test, greedy", scores={n: sum(r["samples"][0]["reward"] for r in rows) / len(rows) for n, rows in records.items()},
        means={arm: sum(map(sum, rows)) / sum(map(len, rows)) for arm, rows in (("grpo", grpo), ("self", own))}, compute=compute(folder, plan), approved=value["approved"], code=value["code"],
        details={n: {k: v for k, v in sql_hidden.summary(rows).items() if k in ("last_query_right", "statuses", "called", "invalid", "tokens", "lookups", "undecided", "right_copied", "no_table", "failed_queries")} for n, rows in records.items()})
    local.durable_json(folder / "report.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "add", "lock", "accept", "run", "pause", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("what", nargs="?", help="For add: the folder of the Kaggle sessions. For accept: test or dev")
    for option in ("--models", "--spider", "--evaluator"):
        parser.add_argument(option, type=Path)
    parser.add_argument("--reason", help="For lock and accept: why it goes on although something is not as planned")
    args = parser.parse_args()
    if args.action in ("run", "pause"):
        sys.exit(local.run(args.folder, score) if args.action == "run" else local.pause(args.folder))
    local.settle(local.kernel())
    if args.action == "setup":
        setup(args.folder, args.models, args.spider, args.evaluator)
    elif args.action == "add":
        add(args.folder, args.what)
    elif args.action == "lock":
        lock(args.folder, args.reason)
    elif args.action == "accept":
        accept(args.folder, args.what, args.reason)
    else:
        report(args.folder)
