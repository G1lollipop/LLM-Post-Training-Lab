"""Scores of the main SQL experiment on the owner's computer, in the setting of the baselines, with the same two files to pause and continue.

    python sql_main_score.py setup FOLDER --baselines D:/Workspace/sql-baselines       Copies the code and the pinned files. Starts nothing
    python sql_main_score.py add FOLDER STORE                                          Copies the finished adapters of a store
    python sql_main_score.py lock FOLDER --spider DIR --evaluator DIR [--bird DIR]     Fixes the models before any score is seen. Only once
    python sql_main_score.py report FOLDER spider_dev                                  Or held_out, or bird

CONTINUE.cmd scores the held-out questions, and after `lock` the final sets too. No accuracy is shown before `lock`, also not on the
held-out questions, because they are the second test. The report of a set needs all of its models.
Spider dev and BIRD are read by `final_items` only, and only with the lock.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from e10_data import HERE, SOURCES, check, checksum, freeze, read
from sql_agent_check import ids_hash
import sql_baselines as local
import sql_main_stats as stats

ARMS = ("sft", "grpo", "same")                         # Every seed has them. `more` is optional.
MAIN = "grpo minus same"
FINAL = ("spider_dev", "bird")
ANSWERED = ("correct", "wrong")                        # Endings with a final query that ran and read a table.
DATA = ("sql_main_plan.json", "sql_baselines.json", "sql_agent_plan.json", "spider_split.json", "e13_plan.json", "e10_requirements.txt")


# ---- Preparation ----

def setup(folder, baselines):
    """A folder of its own with a copy of the code. Only reads the folder of the baselines."""
    import sql_agent_check as program
    folder, baselines = Path(folder).resolve(), Path(baselines).resolve()
    check(not folder.exists() and folder != baselines, f"{folder} exists already")
    (folder / "code").mkdir(parents=True)
    for name in [f"{n}.py" for n in program.modules("sql_main_score", "sql_agent_check", "sql_agent_train", *SOURCES)] + list(DATA):
        shutil.copyfile(HERE / name, folder / "code" / name)
    for name, text in local.COMMANDS.items():
        (folder / name).write_text(text.replace("sql_baselines.py", "sql_main_score.py").replace("SQL baselines", "SQL scores").format(python=sys.executable),
                                   encoding="oem", newline="\r\n")
    for name in ("models", "spider"):
        shutil.copytree(baselines / name, folder / name)
    for key, model in read(program.PLAN)["models"].items():
        for name, sha256 in model["files"].items():
            check(checksum(folder / "models" / key / name) == sha256, f"{name} is not the pinned file")
    print(f"Ready. Add adapters, then double-click {folder / 'CONTINUE.cmd'}. Nothing was started.")


def add(folder, store):
    """Copy every finished adapter once. A finished run never changes."""
    folder, plan = Path(folder), read(stats.PLAN)
    for seed in plan["seeds"]:
        for arm in arms_of(plan, seed):
            source, target = Path(store) / f"s{seed}-{arm}", folder / "adapters" / f"s{seed}-{arm}"
            if not (source / "adapter/progress.json").exists():
                continue
            sha256 = checksum(source / "adapter/adapter_model.safetensors")
            check(read(source / "adapter/progress.json")["adapter_sha256"] == sha256, f"The adapter of {source.name} is not whole")
            if target.exists():
                check(checksum(target / "adapter_model.safetensors") == sha256, f"{source.name} differs from the copy that is already here")
                continue
            check(not (folder / "lock.json").exists(), "The models are locked. No run may be added")
            part = target.with_suffix(".part")
            shutil.rmtree(part, ignore_errors=True)
            shutil.copytree(source / "adapter", part)
            for name in ("metrics.json", "failed.json", "replays.json"):
                if (source / name).exists():
                    shutil.copyfile(source / name, part / name)
            part.replace(target)
            print("Added", source.name)
    if (Path(store) / "size.json").exists():           # The result of the first test: how many updates every seed got.
        freeze(folder / "size.json", read(Path(store) / "size.json"))
    source = Path(store) / f"s{plan['float32']['seed']}-float32"               # Changes no model and no rule, so it may come after the lock.
    if (source / "done.json").exists() and not (folder / "float32").exists():
        part = folder / "float32.part"
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(source, part)
        part.replace(folder / "float32")
        print("Added", source.name)


def arms_of(plan, seed):
    return ARMS + (("more",) if seed in plan["more"]["seeds"] else ())


def there(folder, name):
    return (Path(folder) / "adapters" / name / "progress.json").exists()


def seeds_of(folder, plan):
    """The seeds that count: the longest unbroken row of complete seeds from the first one, so that speed cannot choose them."""
    count = 0
    for seed in plan["seeds"]:
        if not all(there(folder, f"s{seed}-{arm}") for arm in ARMS):
            break
        count += 1
    return plan["seeds"][:count]


def test_files(spider):
    """What the score of dev depends on. Fails if a database or a suite is missing. Reads only the names of the databases from dev.json."""
    spider = Path(spider)
    names = sorted({x["db_id"] for x in read(spider / "data/dev.json")})
    check(names, "dev.json has no questions")
    found = []
    for name in names:
        single, suite = spider / "data/database" / f"{name}.sqlite", sorted((spider / "suites" / name).glob("*.sqlite"))
        check(single.exists(), f"The database {name} is missing")
        check(suite, f"No official test suite for {name}. Run spider_data.py --suites first")
        found += [[p.relative_to(spider).as_posix(), p.stat().st_size] for p in (single, *suite)]
    # Names and sizes. Hashing gigabytes of suites every time would take too long.
    return dict(dev_sha256=checksum(spider / "data/dev.json"), databases_sha256=hashlib.sha256(json.dumps(found).encode()).hexdigest())


def check_evaluator(folder, plan):
    for name, sha256 in plan["evaluator"]["files"].items():
        check(checksum(Path(folder) / name) == sha256, f"{name} is not the pinned file of the official evaluator")


def lock(folder, spider, evaluator, bird=None):
    """Fix models, seeds, rules and data. After this, nothing can be added, and the final sets may be opened."""
    folder, plan = Path(folder).resolve(), read(stats.PLAN)
    seeds = seeds_of(folder, plan)
    check(len(seeds) >= plan["minimum_seeds"], f"Only {len(seeds)} complete seeds. At least {plan['minimum_seeds']} are needed")
    check(not [k for k in plan["open"] if bird or not k.startswith("bird.")], "The plan still has open numbers")
    check_evaluator(evaluator, plan)
    try:                                               # Now, and not after dev was opened. The evaluator needs the package sqlparse.
        from spider_check import official
        official(Path(evaluator).resolve())
    except ImportError as error:
        raise ValueError(f"The official evaluator does not load: {error}") from error
    if bird:
        check(checksum(Path(bird) / "questions.jsonl") == plan["bird"]["sha256"], "Not the pinned BIRD questions")
        check(checksum(Path(bird) / "databases.zip") == plan["bird"]["databases_sha256"], "Not the pinned BIRD databases")
    names = [f"s{s}-{a}" for s in seeds for a in arms_of(plan, s) if there(folder, f"s{s}-{a}")]
    same_size(folder, plan, names)
    value = dict(plan_sha256=checksum(stats.PLAN), seeds=seeds, spider=str(Path(spider).resolve()), evaluator=str(Path(evaluator).resolve()),
                 bird=str(Path(bird).resolve()) if bird else None, test=test_files(spider),
                 adapters={n: checksum(folder / "adapters" / n / "adapter_model.safetensors") for n in names})
    freeze(folder / "lock.json", value)
    print(f"Locked with seeds {seeds}. CONTINUE.cmd now opens the final sets.")


def same_size(folder, plan, names):
    """Every seed got the number of updates that the first test has chosen. Only a run whose training failed may have fewer."""
    size = read(folder / "size.json")
    check(size["passed"], "The first test did not pass")
    for name in names:
        phase, run = name.split("-")[1], folder / "adapters" / name
        wanted = plan[phase]["updates"] * (1 if phase == "sft" else size["updates"]) // (1 if phase == "sft" else plan["grpo"]["updates"])
        check((run / "failed.json").exists() or len(read(run / "metrics.json")["steps"]) == wanted, f"{name} does not have {wanted} updates")


# ---- Questions ----

def locked(folder):
    path = Path(folder) / "lock.json"
    if not path.exists():
        raise PermissionError("The final sets and all scores stay closed until the models are locked")
    value = read(path)
    check(value["plan_sha256"] == checksum(stats.PLAN), "The plan changed after the lock")
    for name, sha256 in value["adapters"].items():
        check(checksum(Path(folder) / "adapters" / name / "adapter_model.safetensors") == sha256, f"{name} changed after the lock")
    check_evaluator(value["evaluator"], read(stats.PLAN))
    check(value["test"] == test_files(value["spider"]), "The questions, the databases or the suites of dev changed after the lock")
    return value


@contextmanager
def spider_dir(path):
    with patch.dict(os.environ, SPIDER_DIR=str(path)):
        yield


def final_items(folder, name):
    """The questions of a final set, with the path of each database."""
    import spider_data
    lock = locked(folder)
    if name == "spider_dev":
        with spider_dir(lock["spider"]):
            return [dict(x, path=spider_data.database(x["db_id"])) for x in spider_data.load("dev", final_evaluation=True)]
    check(name == "bird" and lock["bird"], "No BIRD in the lock")
    rows = [json.loads(line) for line in (Path(lock["bird"]) / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    check(len(rows) == read(stats.PLAN)["bird"]["questions"], "Unexpected number of BIRD questions")
    # The hint of BIRD belongs to the question. Without it many questions have no single answer.
    return [dict(id=f"bird-{x['question_id']:04}", db_id=x["db_id"], query=x["SQL"].strip().rstrip(";"), path=Path(lock["bird"]) / "databases" / x["db_id"] / f"{x['db_id']}.sqlite",
                 question=x["question"].strip() + (f"\nHint: {x['evidence'].strip()}" if (x.get("evidence") or "").strip() else "")) for x in rows]


def final_tasks(folder, name, runner):
    """Spider dev: every question. BIRD: without those whose correct query breaks our limits, a list that is fixed before any model runs."""
    import sql_agent
    items, tasks, left_out = final_items(folder, name), [], []
    for item in items:
        try:
            tasks += sql_agent.prepare([item], runner, final=True)
        except ValueError:
            check(name == "bird", f"The correct query of {item['id']} does not run")
            left_out.append(item["id"])
    freeze(Path(folder) / f"{name}-questions.json", dict(questions=[t["id"] for t in tasks], left_out=left_out))
    return tasks


# ---- Scoring ----

def score(folder, need_gpu=True):
    import sql_agent_check as program
    from spider_sql import FINAL_ROWS, Runner
    from sql_train import load_tokenizer
    plan, final = read(stats.PLAN), (Path(folder) / "lock.json").exists()
    with local.setting(folder, need_gpu) as (config, out):
        with Runner() as runner:
            tok = load_tokenizer(folder / "models/base")
            tasks, examples = local.questions(program, config, tok, runner)
            check(len(tasks) == plan["held_out"]["questions"] and ids_hash(tasks) == plan["held_out"]["sha256"], "The unseen held-out questions differ from the plan")
            freeze(Path(folder) / "held_out-questions.json", dict(questions=[t["id"] for t in tasks], left_out=[]))
            for seed in plan["seeds"]:
                for arm in arms_of(plan, seed):
                    adapter = folder / "adapters" / f"s{seed}-{arm}"
                    if adapter.exists():
                        local.score_part(out / "held_out" / adapter.name, adapter.name, folder / "models/base", adapter, tasks, config["settings"], runner)
            # Only for number_formats(): the pair that is also scored in float32, on the same questions of the first check.
            pair = [p for arm in ("grpo", "same") if (p := folder / "adapters" / f"s{plan['float32']['seed']}-{arm}").exists()]
            seen = program.seen_held_out(read(program.PLAN), tok, runner) if pair else []
            for adapter in pair:
                local.score_part(out / "formats" / adapter.name, f"formats {adapter.name}", folder / "models/base", adapter, seen, config["settings"], runner)
        if not final:
            print("The held-out questions are done. The final sets are locked away.")
            return
        value = locked(folder)
        with Runner(max_rows=FINAL_ROWS) as runner:
            for name in FINAL[:2 if value["bird"] else 1]:
                tasks = final_tasks(folder, name, runner)
                for part, how in config["parts"].items():
                    local.score_part(out / name / part, f"{name} {part}", folder / "models" / how["model"], None, tasks, config["settings"], runner,
                                     examples if how["examples"] else ())
                for part in value["adapters"]:
                    local.score_part(out / name / part, f"{name} {part}", folder / "models/base", folder / "adapters" / part, tasks, config["settings"], runner)


# ---- Official scores ----

def official_right(rule, runner, item, sample, databases):
    """The official test-suite score of one episode: the official comparison on every database of the suite, with DISTINCT removed as in
    its default. The queries run in our read-only process, because the evaluator opens the files with write access.
    Returns: right, databases left out because the correct query does not run there within our limits, and 1 if the official parser
    cannot read the query of the model, which then is wrong. An error of the parser in a correct query stops the report."""
    from spider_check import official_verdict
    if sample["status"] not in ANSWERED:
        return 0, 0, 0
    sql, skipped = sample["queries"][-1]["sql"], 0
    try:
        rule.remove_distinct(rule.clean(sql))
    except Exception:                                  # Any kind: the parser is not ours, and the text is the model's.
        return 0, 0, 1
    for path in databases:
        if not runner.run(path, rule.remove_distinct(rule.clean(item["query"]))).ok:
            skipped += 1
        elif not official_verdict(rule, runner, path, item["query"], sql, False):
            return 0, skipped, 0
    return int(skipped < len(databases)), skipped, 0


def bird_right(gold, answer):
    """The official rule of BIRD: equal sets of rows. Order and repeated rows do not count."""
    return int(answer.ok and set(gold.rows) == set(answer.rows))


def final_scores(folder, name, records):
    """The official score of every answer of one model, by question ID. Saved, because the suites have many databases."""
    from spider_check import Remember, official
    from spider_sql import FINAL_ROWS, Runner
    folder, value = Path(folder), locked(folder)
    items, found = {x["id"]: x for x in final_items(folder, name)}, {}
    rule = official(Path(value["evaluator"])) if name == "spider_dev" else None
    with Runner(max_rows=FINAL_ROWS) as process:
        for record in sorted(records, key=lambda r: r["db_id"]):
            item, sample, runner = items[record["id"]], record["samples"][0], Remember(process)
            if name == "spider_dev":
                suite = sorted((Path(value["spider"]) / "suites" / item["db_id"]).glob("*.sqlite"))
                check(suite, f"No test suite for {item['db_id']}")
                found[record["id"]] = official_right(rule, runner, item, sample, suite)
            else:
                right = sample["status"] in ANSWERED and bird_right(runner.run(item["path"], item["query"]), runner.run(item["path"], sample["queries"][-1]["sql"]))
                found[record["id"]] = int(right), 0, 0
    return found


# ---- Report ----

def records_of(folder, tasks=None):
    """The finished answers of one model, or None. `tasks` is the number of questions that it must have."""
    files = [read(p) for p in sorted(Path(folder).glob("batch-*.json"))]
    records = [r for f in files for r in f["records"]]
    return sorted(records, key=lambda r: r["id"]) if records and (tasks is None or len(records) == tasks) else None


def errors(records, one_database):
    """How the episodes ended. A wrong result is split by how it differs from the right one. The official score can disagree with ours."""
    found = {}
    for record in records:
        sample = record["samples"][0]
        ours, kind = one_database[record["id"]], f"wrong: {sample['queries'][-1]['verdict']}" if sample["status"] == "wrong" else sample["status"]
        if sample["reward"] != ours:
            kind = "wrong: only by the official score" if ours else "right: only by the official score"
        found[kind] = found.get(kind, 0) + 1
    return dict(sorted(found.items()))


def details(records, rights):
    """Counts of one model. `rights` is the score that the report uses, so that a repaired or broken result means that one too.
    The first query of an episode is always judged on one database, because only the last one has an official score."""
    import sql_agent
    one_database = {r["id"]: r["samples"][0]["reward"] for r in records}
    records = [dict(r, samples=[dict(r["samples"][0], reward=right)]) for r, right in zip(records, rights)]
    keep = ("last_query_right", "block_right", "called", "turns", "changed", "repaired", "broken", "right_copied", "right_one_value", "failed_queries", "invalid", "no_table", "tokens")
    found = sql_agent.summary(records)
    return dict({k: found[k] for k in keep}, one_database=sum(one_database.values()) / len(records), errors=errors(records, one_database),
                killed_or_timeout=sum(q["status"] in ("timeout", "killed") for r in records for q in r["samples"][0]["queries"]))


def tool_use(records, rights, databases, seeds, useful):
    """The second number: does a model get to the right result after a first query that fails? The share is of all questions, because the arms
    fail on different ones, and the share of failures stands beside it. No verdict."""
    import sql_agent
    failed = {p: [int(sql_agent.failed_first(r["samples"][0])) for r in rows] for p, rows in records.items()}
    repaired = {p: [f * right for f, right in zip(failed[p], rights[p])] for p in records}
    another = {p: [int(f and sql_agent.tried_another(r["samples"][0])) for f, r in zip(failed[p], rows)] for p, rows in records.items()}
    table = lambda arm: [repaired[f"s{s}-{arm}"] for s in seeds]
    share = lambda rows: {p: sum(r) / len(r) for p, r in rows.items()}
    found = stats.analyze(table("grpo"), table("same"), databases, useful)
    found.pop("verdict")
    return dict(first_query_failed=share(failed), then_tried_another=share(another), then_right=share(repaired), then_right_grpo_minus_same=found)


def more_seeds(rights, seeds):
    """The seeds with `more`, up to the first gap. Two are needed for an interval."""
    count = next((i for i, s in enumerate(seeds) if f"s{s}-more" not in rights), len(seeds))
    return seeds[:count] if count >= 2 else []


def compare(rights, databases, seeds, useful):
    """rights: model name -> list of 0 and 1. The main comparison first. The others have no verdict."""
    table = lambda arm, some=seeds: [rights[f"s{s}-{arm}"] for s in some]
    fixed = lambda part: [rights[part]] * len(seeds)
    found = {MAIN: stats.analyze(table("grpo"), table("same"), databases, useful)}
    others = {"grpo minus sft": (table("grpo"), table("sft")), "same minus sft": (table("same"), table("sft"))}
    if some := more_seeds(rights, seeds):
        others[f"grpo minus more, seeds {some}"] = table("grpo", some), table("more", some)
    others.update({f"grpo minus {p}": (table("grpo"), fixed(p)) for p in ("base-0", "base-3", "official-0", "official-3") if p in rights})
    for name, pair in others.items():
        found[name] = {k: v for k, v in stats.analyze(*pair, databases, useful).items() if k != "verdict"}
    mean = lambda rows: sum(map(sum, rows)) / sum(map(len, rows))
    for examples in (0, 3):                            # Both models with the same prompt.
        base, official = (rights.get(f"{m}-{examples}") for m in ("base", "official"))
        if base and official:
            gap = mean([official]) - mean([base])
            found[f"share of the gap to the official model, {examples} examples"] = (mean(table("grpo")) - mean([base])) / gap if gap > 0 else None
    return found


def compute(folder, seeds, with_more):
    """T4 time of the arms. `same` sees the same questions as `grpo` in less time, so only `more` can speak about equal compute."""
    spent = lambda arm, some: sum(s["seconds"] for seed in some for s in read(Path(folder) / "adapters" / f"s{seed}-{arm}/metrics.json")["steps"]) / 3600
    found = dict(hours={a: spent(a, seeds) for a in ("grpo", "same")}, equal_compute=False)
    if with_more:
        ratio = spent("more", with_more) / spent("grpo", with_more)
        found.update(more_to_grpo=ratio, equal_compute=0.9 <= ratio <= 1.1)
    found["note"] = ("`more` had the T4 time of `grpo`, within 10%." if found["equal_compute"] else
                     "No arm had the T4 time of `grpo`. A gain over `same` is a gain for the same questions, not for equal compute.")
    return found


def number_formats(folder, plan):
    """Does bfloat16 favor one arm? `grpo` minus `same` of one seed on the same questions, in float32 on a T4 and as scored here.
    The batches differ too, so a small shift is normal."""
    folder, rule = Path(folder), plan["float32"]
    if not (folder / "float32/done.json").exists():
        return dict(warning="Not done: nobody has compared bfloat16 with float32 for the trained models")
    scores = {}
    for arm in ("grpo", "same"):
        name, there_ = f"s{rule['seed']}-{arm}", folder / "float32" / arm
        check(read(there_ / "settings.json")["adapter"] == checksum(folder / "adapters" / name / "adapter_model.safetensors"), f"float32 was scored with another {name}")
        rows = {r["id"]: r["samples"][0]["reward"] for r in records_of(there_, rule["questions"]) or ()}
        mine = {r["id"]: r["samples"][0]["reward"] for r in records_of(folder / "results/formats" / name) or ()}
        check(rows and rows.keys() == mine.keys(), f"The two formats have different questions for {name}")
        scores[arm] = dict(float32=sum(rows.values()) / len(rows), bfloat16=sum(mine[i] for i in rows) / len(rows), changed=sum(rows[i] != mine[i] for i in rows))
    gap = {k: scores["grpo"][k] - scores["same"][k] for k in ("float32", "bfloat16")}
    shift = gap["bfloat16"] - gap["float32"]
    found = dict(questions=rule["questions"], scores=scores, grpo_minus_same=gap, shift=shift)
    if abs(shift) > rule["largest_shift"] + 1e-9:
        found["warning"] = "The number format changes the difference of the arms by more than the limit of the plan"
    return found


def unchecked_moves(folder, names):
    """Resumed sessions that could not repeat the last update, because the state before it was lost."""
    found = {n: read(p) for n in names if (p := Path(folder) / "adapters" / n / "replays.json").exists()}
    return {n: missing for n, r in found.items() if (missing := sum(x["gap"] is None for x in r))}


METRICS = dict(spider_dev="official test suites", bird="official BIRD execution accuracy", held_out="one database, our comparison, weaker than the suites")


def report(folder, name, baselines=None):
    folder, plan = Path(folder), read(stats.PLAN)
    check(name in METRICS, f"Unknown set {name}")
    # The held-out questions are the second test. So they too are reported only when nothing can be chosen any more.
    out, final, value = folder / "results" / name, name in FINAL, locked(folder)
    seeds, trained = value["seeds"], list(value["adapters"])
    parts, wanted = {n: out / n for n in trained}, read(local.CONFIG)
    check((folder / f"{name}-questions.json").exists(), f"Not finished: {name} has not been scored")
    asked = set(read(folder / f"{name}-questions.json")["questions"])
    count = len(asked) if final else wanted["questions"]
    if final:
        parts.update({p: out / p for p in wanted["parts"]})
    elif baselines:                                    # The held-out scores of the untrained models, if they come from the same setting.
        mine, other = (read(Path(f) / "results/settings.json") for f in (folder, baselines))
        check(all(mine[k] == other[k] for k in ("device", "versions", "settings", "questions_sha256")), "The baselines have another setting")
        parts.update({p: Path(baselines) / "results" / p for p in wanted["parts"]})
    records = {p: records_of(f, count) for p, f in parts.items()}
    missing = [p for p, r in records.items() if r is None]
    check(not missing, f"Not finished: {', '.join(missing)}")
    records = {p: [r for r in rows if r["id"] in asked] for p, rows in records.items()}
    ids, databases = ([r[k] for r in records[f"s{seeds[0]}-grpo"]] for k in ("id", "db_id"))
    check(all([r["id"] for r in rows] == ids for rows in records.values()), "The models have different questions")
    rights, skipped, unparsed = {}, {}, {}
    for part, rows in records.items():
        if final:
            path = out / part / "official.json"
            if not path.exists():
                local.durable_json(path, final_scores(folder, name, rows))
            official = read(path)
            rights[part], skipped[part], unparsed[part] = [official[i][0] for i in ids], sum(official[i][1] for i in ids), sum(official[i][2] for i in ids)
        else:
            rights[part] = [r["samples"][0]["reward"] for r in rows]
    failed = {n: read(p)["error"] for n in trained if (p := folder / "adapters" / n / "failed.json").exists()}
    found = dict(set=name, role=dict(spider_dev="main test", held_out="second test, does not change the first", bird="no verdict")[name], metric=METRICS[name],
                 seeds=seeds, planned_seeds=plan["seeds"], questions=len(ids), comparisons=compare(rights, databases, seeds, plan["decision"]["smallest_useful"]),
                 scores={p: sum(r) / len(r) for p, r in rights.items()}, compute=compute(folder, seeds, more_seeds(rights, seeds)), number_formats=number_formats(folder, plan),
                 tool_use=tool_use(records, rights, databases, seeds, plan["decision"]["smallest_useful"]), failed_runs=failed, moves_without_a_check=unchecked_moves(folder, trained), suite_databases_left_out=skipped, not_read_by_the_official_parser=unparsed,
                 details={p: details(r, rights[p]) for p, r in records.items()})
    if name == "bird":
        found["comparisons"][MAIN].pop("verdict")
    local.durable_json(folder / f"report-{name}.json", found)
    print(json.dumps({k: v for k, v in found.items() if k != "details"}, indent=1))
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "add", "lock", "run", "pause", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("what", nargs="?", help="The store for `add`, the set for `report`")
    for option in ("--baselines", "--spider", "--evaluator", "--bird"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    if args.action in ("run", "pause"):
        sys.exit(local.run(args.folder, score) if args.action == "run" else local.pause(args.folder))
    local.settle(local.kernel())
    if args.action == "setup":
        setup(args.folder, args.baselines)
    elif args.action == "add":
        add(args.folder, args.what)
    elif args.action == "lock":
        lock(args.folder, args.spider, args.evaluator, args.bird)
    else:
        report(args.folder, args.what, args.baselines)
