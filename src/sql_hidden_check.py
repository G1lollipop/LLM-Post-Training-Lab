"""How well do the untrained models do when they must look up the schema first? Inference only, on the owner's computer.

    python sql_hidden_check.py setup FOLDER --models DIR --spider DIR     Copies the code and the needed training files. Starts nothing
    python sql_hidden_check.py run FOLDER                                 Starts or continues. `pause.txt` in the folder ends it at once
    python sql_hidden_check.py pause FOLDER
    python sql_hidden_check.py report FOLDER [FOLDER ...] --output FILE   Scores, lookups, tokens, time and memory so far

`report` plays every saved episode of the hidden schema again in the present environment: the same texts of the model, new tool answers and
counts. An episode that ends earlier now is shorter. Models are not run. The seconds are those of the first run.

The runner, its pause and its limits are those of sql_baselines.py. Every batch is saved. The parts run in the order of
sql_hidden_check.json, the most important first, until the time of all sessions together is used up.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from e10_data import HERE, SOURCES, check, checksum, read
from evaluate_gsm8k import _atomic_json
import sql_baselines as local

CONFIG = HERE / "sql_hidden_check.json"
PARTS = ("rl", "supervised")   # Questions, and the examples. Nothing of dev, test or the held-out part is copied.
LOOKED_AT = 200                 # Of the questions in the order of `one_wording`. The 150 measured ones are among them. The pilot leaves out all of them.
DATA = (CONFIG.name, "sql_agent_plan.json", "spider_split.json", "e10_requirements.txt")


def setup(folder, models, spider):
    import spider_data
    import sql_agent_check as program
    folder = Path(folder).resolve()
    check(not folder.exists(), f"{folder} exists already")
    for name, model in read(program.PLAN)["models"].items():
        for file, sha256 in model["files"].items():
            check(checksum(Path(models) / name / file) == sha256, f"{file} is not the pinned file")
    code, data = folder / "code", folder / "spider/data"
    code.mkdir(parents=True)
    (data / "database").mkdir(parents=True)
    for name in [f"{n}.py" for n in program.modules("sql_hidden_check", "sql_hidden", "sql_hidden_runner", "sql_agent_check", "sql_agent_train", *SOURCES)] + list(DATA):
        shutil.copyfile(HERE / name, code / name)
    parts = read(spider_data.SPLIT)["parts"]
    for name in ["train_spider.json"] + [f"database/{db}.sqlite" for part in PARTS for db in parts[part]["databases"]]:
        shutil.copyfile(Path(spider) / "data" / name, data / name)
    _atomic_json(folder / "models.json", str(Path(models).resolve()))         # Read only, so they are not copied.
    for name, text in local.COMMANDS.items():
        (folder / name).write_text(text.replace("sql_baselines.py", "sql_hidden_check.py").replace("SQL baselines", "Hidden schema check").format(python=sys.executable),
                                   encoding="oem", newline="\r\n")
    print("Ready. Nothing was started.")


def one_wording(items, salt):
    """One question for each different query, in the order of a hash: first one of each database, then a second one, and so on."""
    import sql_agent_check as program
    chosen, count = {}, {}
    for item in program.hashed(items, salt):
        chosen.setdefault((item["db_id"], item["query"]), item)
    turn = lambda item: count.setdefault(item["db_id"], []).append(item) or len(count[item["db_id"]])
    return [x for _, x in sorted(((turn(x), x) for x in chosen.values()), key=lambda pair: pair[0])]


def questions(config, tok, runner):
    """Fixed by a hash of the ID: one question for each different query, from as many databases as possible, and only if both prompts fit."""
    import spider_data
    import sql_agent_check as program
    import sql_hidden
    supervised = {x["id"]: x for x in spider_data.load_part("supervised")}
    items, tasks, at = one_wording(spider_data.load_part("rl"), config["salt"]), [], 0
    while len(tasks) < config["questions"]:
        tasks += program.fitting(sql_hidden.prepare(items[at:at + 50], runner), tok)
        at += 50
    return tasks[:config["questions"]], sql_hidden.prepare([supervised[i] for i in config["examples"]], runner)


class Budget(local.Progress):
    """Stops before a batch when the time of all sessions together is used up. The time is that of the saved batches."""

    def __init__(self, name, total, out, minutes):
        super().__init__(name, total)
        self.out, self.minutes = out, minutes

    def __enter__(self):
        spent = sum(read(p)["seconds"] for p in self.out.glob("*/batch-*.json")) / 60
        check(spent < self.minutes, f"The {self.minutes} minutes are used up")
        super().__enter__()


def score(folder):
    import sql_agent_check as program
    import sql_agent_train
    import sql_hidden
    from sql_hidden_runner import HiddenRunner
    from sql_train import load_tokenizer
    models = Path(read(folder / "models.json"))
    with patch.object(local, "CONFIG", CONFIG), local.setting(folder) as (config, out), HiddenRunner() as runner:
        tasks, examples = questions(config, load_tokenizer(models / "base"), runner)
        _atomic_json(folder / "questions.json", [t["id"] for t in tasks])
        for part, how in config["parts"].items():
            of = [dict(t, blind=how["schema"] == "blind") for t in tasks]
            with nullcontext() if how["schema"] == "shown" else sql_hidden.installed(), \
                    patch.object(local, "Progress", lambda name, total: Budget(name, total, out, config["minutes"])):
                local.score_part(out / part, part, models / how["model"], None, of, config["settings"], runner, examples if how["examples"] else ())
            sql_agent_train.release()
    print("Finished", time.strftime("%H:%M"), flush=True)


def replay(records, tasks, tok, runner, examples):
    """The saved texts of the model, played again. `tasks` by ID."""
    from sql_agent import encode, observation_text
    import sql_hidden
    found = []
    for record in records:
        task, samples = tasks[record["id"]], []
        for sample in record["samples"]:
            episode, used, length = sql_hidden.HiddenEpisode(task, runner), 0, len(sql_hidden.prompt_ids(tok, task, examples))
            for text, ended, _ in sample["turns"]:
                observation = episode.step(text, ended)
                used += len(encode(tok, text)) + ended
                length += len(encode(tok, observation_text(observation))) if observation is not None else 0
                if episode.status:
                    break
            if episode.status is None:                 # It had no tokens left.
                episode.stop()
            samples.append(dict(episode.record(), tokens=used, length=length + used, observed=sql_hidden.ALL_BYTES - episode.room))
        found.append(dict(record, samples=samples))
    return found


def report(folders, output):
    from sql_hidden_runner import HiddenRunner
    from sql_train import load_tokenizer
    folder = Path(folders[0]).resolve()
    os.environ["SPIDER_DIR"] = str(folder / "spider")
    tok = load_tokenizer(Path(read(folder / "models.json")) / "base")
    with HiddenRunner() as runner:
        tasks, examples = questions(read(CONFIG), tok, runner)
        by_id = {t["id"]: t for t in tasks}
        again = lambda records, how: replay(records, by_id, tok, runner, examples if how["examples"] else ()) if how["schema"] == "hidden" else records
        return summarized(folders, output, again)


def summarized(folders, output, again=lambda records, how: records):
    import sql_agent
    import sql_agent_check as program
    import sql_hidden
    config, found = read(CONFIG), {}
    spread = lambda values: dict(median=sorted(values)[len(values) // 2], p95=sorted(values)[int(.95 * len(values))], longest=max(values))
    for part, how in config["parts"].items():
        files = [read(p) for p in sorted(p for folder in folders for p in (Path(folder) / "results" / part).glob("batch-*.json"))]
        records = again([r for f in files for r in f["records"]], how)
        if not records:
            continue
        hidden = how["schema"] != "shown"
        samples, general = [s for r in records for s in r["samples"]], (sql_hidden.summary if hidden else sql_agent.summary)(records)
        found[part] = dict(
            questions=len(records), score=general["score"], last_query_right=general["last_query_right"], statuses=general["statuses"], kinds=general["kinds"],
            changed=general["changed"], repaired=general["repaired"], first_query_failed=sql_agent.repair(records), right_copied=general["right_copied"],
            generated=spread([s["tokens"] for s in samples]), whole_episode=spread([s["length"] for s in samples]),
            seconds_per_question=sum(f["seconds"] for f in files) / len(records), **program.memory_gib(files),
            lookups=general["lookups"] if hidden else None, observed_bytes=spread([s["observed"] for s in samples]) if hidden and "observed" in samples[0] else None,
            right={r["id"]: r["samples"][0]["reward"] for r in sorted(records, key=lambda r: r["id"])})
    result = dict(experiment=config["experiment"], questions=config["questions"], examples=config["examples"], settings=config["settings"], parts=found, same_questions={})
    for model in ("base-0", "base-3", "official-0", "official-3"):             # Some parts have fewer questions. These are compared on the ones that both have.
        hidden, shown = (found.get(f"{schema}-{model}", {}).get("right", {}) for schema in ("hidden", "shown"))
        if both := sorted(hidden.keys() & shown.keys()):
            result["same_questions"][model] = dict(questions=len(both), hidden=sum(hidden[i] for i in both) / len(both), shown=sum(shown[i] for i in both) / len(both),
                                                   only_hidden_right=sum(hidden[i] > shown[i] for i in both), only_shown_right=sum(hidden[i] < shown[i] for i in both))
    _atomic_json(Path(output), result)
    print(json.dumps(dict(result, parts={p: {k: v for k, v in r.items() if k != "right"} for p, r in found.items()}), indent=1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "run", "pause", "report"))
    parser.add_argument("folder", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--spider", type=Path)
    args = parser.parse_args()
    if args.action == "setup":
        setup(args.folder[0], args.models, args.spider)
    elif args.action == "report":
        report(args.folder, args.output)
    else:
        sys.exit(local.run(args.folder[0], score) if args.action == "run" else local.pause(args.folder[0]))
