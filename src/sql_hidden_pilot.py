"""The pilot of the hidden-schema experiment, on Kaggle with two T4s: one prompt on each card at the same time. Rules and sizes: sql_hidden_pilot.json.

    python sql_hidden_pilot.py show                                      Plan hash and limits
    python sql_hidden_pilot.py dry FOLDER --models DIR --spider DIR      The whole session on the CPU, with a tiny model and scripted answers
    python sql_hidden_pilot.py memory OUTPUT --models DIR --spider DIR   Memory for each length of an episode on the local GPU, in bfloat16
    python sql_hidden_pilot.py report STORE                              The result by the fixed rules

sql_hidden_kaggle.py submits it. No command here uses GPU hours of Kaggle.

Each card: a memory test with the longest episode that can happen, sampled episodes of the untrained model, then GRPO updates. Everything is saved
after each batch and each update. If a session breaks off, the next one goes on, and the time of all sessions together is limited.
A prompt is judged from the updates it has finished. If its card is too slow, it fails. If its card crashes, the other prompt still gets its answer.
No question of dev, test or the held-out part is unpacked. The session itself is that of sql_main.py, which stays unchanged.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import random
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch

from e10_data import HERE, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
import sql_main

PLAN = HERE / "sql_hidden_pilot.json"
NAME = "hidden-pilot"
FILES = "files.json"            # Written last. With it a download can tell whether it is complete.
LOG_SECONDS = 60               # Between two notes of the used time.
DRY = "SQL_HIDDEN_DRY_RUN"     # Set only by dry(). The lanes then use the CPU and scripted answers.
def plan_hash():
    return hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---- Questions ----

def questions(plan, runner):
    """(rollouts, grpo, {ID: example}). One wording of each query, and none of the questions on which the untrained models were measured."""
    import spider_data
    import sql_hidden
    import sql_hidden_check as before
    known = {(x["db_id"], x["query"]) for x in before.one_wording(spider_data.load_part("rl"), read(before.CONFIG)["salt"])[:before.LOOKED_AT]}
    items = [x for x in before.one_wording(spider_data.load_part("rl"), plan["salt"]) if (x["db_id"], x["query"]) not in known]
    count, more = plan["rollouts"]["questions"], plan["grpo"]["updates"] * plan["grpo"]["batch"]
    check(len(items) >= count + more, "Not enough questions")
    found = dict(rollouts=items[:count], grpo=items[count:count + more])
    for name, chosen in found.items():
        check(program.ids_hash(chosen) == plan["questions_sha256"][name], f"The {name} questions differ from the plan")
    wanted = {i for ids in plan["prompts"].values() for i in ids}
    examples = sql_hidden.prepare([x for x in spider_data.load_part("supervised") if x["id"] in wanted], runner)
    check({e["id"] for e in examples} == wanted, "An example is missing")
    return *(sql_hidden.prepare(found[k], runner) for k in ("rollouts", "grpo")), {e["id"]: e for e in examples}


def runner_test():
    """This system's SQLite must name the tables of a query, and keep its own ones closed. Another version could answer differently."""
    from sql_hidden_runner import HiddenRunner
    with TemporaryDirectory() as folder, HiddenRunner() as runner:
        path = Path(folder) / "t.sqlite"
        connection = sqlite3.connect(path)
        connection.executescript("CREATE TABLE a (id INTEGER PRIMARY KEY AUTOINCREMENT, b INT); CREATE TABLE b (x INT); INSERT INTO a (b) VALUES (1); INSERT INTO b VALUES (1);")
        connection.close()
        for sql, tables in {"SELECT count(*) FROM a": {"a"}, "SELECT a.b FROM a, (SELECT 1) AS c, b": {"a", "b"}, "WITH b AS (SELECT 1 AS x) SELECT count(*) FROM b": set(),
                            "SELECT b FROM a WHERE id IN (SELECT x FROM b)": {"a", "b"}}.items():
            found = runner.run(path, sql)
            check(found.ok and set(found.tables) == tables, f"SQLite {sqlite3.sqlite_version} names other tables for {sql}: {found.tables}")
        for sql in ("SELECT name FROM sqlite_sequence", "SELECT * FROM sqlite_master", "SELECT name FROM pragma_table_info('a')"):
            check(runner.run(path, sql).closed, f"SQLite {sqlite3.sqlite_version} does not close {sql}")


# ---- One card ----

def longest_episode(tok, tasks, examples):
    """Tokens of the longest episode that can happen: a token has at least one byte."""
    from sql_agent import MAX_NEW, encode, observation_text
    import sql_hidden
    frame = len(encode(tok, observation_text("\nNo room for more output in this episode." + sql_hidden.closing(0))))
    return max(len(sql_hidden.prompt_ids(tok, t, examples)) for t in tasks) + MAX_NEW + sql_hidden.ALL_BYTES + sql_hidden.MAX_CALLS * frame


def worst_batch(model, tok, params, tasks, examples, plan):
    """Peak memory of the largest updates and samplings that can happen. The weights of `model` are of no use afterwards."""
    import torch
    from sql_agent import MAX_NEW
    import sql_agent_train as training
    import sql_hidden
    from sql_train import peak
    recipe, began, found = plan["grpo"], time.time(), []
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.)
    prompts = [sql_hidden.prompt_ids(tok, t, examples) for t in tasks]
    text, longest = max(prompts, key=len), longest_episode(tok, tasks, examples)
    fill = lambda length: (text * (length // len(text) + 1))[:length]
    one = lambda length: (fill(length), [0] * (length - MAX_NEW) + [1] * MAX_NEW)

    def measured(what, work):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        work()
        found.append(dict(what=what, **peak()))
        print(what, round(found[-1]["reserved"] / 2 ** 30, 2), "GiB", flush=True)
    update = lambda: training.grpo_update(model, opt, params, [one(longest)] + [one(training.PASS_TOKENS // 4)] * 4, torch.ones(5), tok.pad_token_id)
    measured("update 1", update)                       # Then the state of AdamW is there, as in every later update.
    model.eval()
    # No context is shorter than the shortest prompt, so more sequences than this never go into one batch.
    most = min(max(recipe["sequences"], plan["rollouts"]["sequences"]), training.INPUT_TOKENS // min(map(len, prompts)))
    for count, width in training.largest_batches(max(1, most), longest - MAX_NEW):
        measured(f"sampling {count} x {width}", lambda: training.generate(model, tok, [fill(width)] * count, MAX_NEW, recipe["temperature"]))
    measured("update 2", update)
    return dict(steps=found, longest=longest, reserved_gib=max(s["reserved"] for s in found) / 2 ** 30, seconds=time.time() - began)


def fresh_adapter(folder, model_path, plan, tasks, examples):
    """GRPO starts from the untrained model: a new LoRA, whose effect is zero. The memory test uses the same loaded model."""
    import sql_agent_train as training
    from sql_train import load_policy
    if (folder / "worst.json").exists():
        return folder / "start"
    training.seed_everything(plan["seed"])
    tok, model, _, params = load_policy(model_path, None, plan["grpo"]["dtype"])
    model.save_pretrained(folder / "start", selected_adapters=["default"], save_embedding_layers=False)
    _atomic_json(folder / "start/progress.json", dict(settings=dict(update=dict(dtype=plan["grpo"]["dtype"])), updates=0,
                                                      adapter_sha256=checksum(folder / "start/adapter_model.safetensors")))
    _atomic_json(folder / "worst.json", worst_batch(model, tok, params, tasks, examples, plan))
    return folder / "start"


def note_steps(folder):
    """The measurements of the finished updates, readable without torch. train() itself writes them only after the last update."""
    import torch
    _atomic_json(folder / "steps.json", dict(steps=torch.load(max(folder.glob("state-*.pt")), map_location="cpu", weights_only=False)["steps"]))      # Our own file.


def lane(name, folder, models, deadline, plan):
    """One prompt: memory, rollouts, updates. Goes on where the last session ended."""
    import sql_agent_train as training
    import sql_hidden
    from sql_hidden_runner import HiddenRunner
    from sql_train import load_tokenizer
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "failed.json").exists():
        raise SystemExit(program.STOP)
    if (folder / "grpo/metrics.json").exists():        # Finished. More rollouts now would change a result that is known.
        return
    last, limit = deadline - plan["limits"]["stop_margin_seconds"], plan["gates"]["reserved_gib"][1]
    os.environ["E13_STOP_AT"] = str(last)              # Read by pause_point before every update.
    with HiddenRunner() as runner:
        rollouts, updates, examples = questions(plan, runner)
        examples = [examples[i] for i in plan["prompts"][name]]
        try:
            with sql_hidden.installed(examples):
                start = fresh_adapter(folder, models / "base", plan, rollouts + updates, examples)
                training.release()
                reserved = read(folder / "worst.json")["reserved_gib"]
                check(reserved <= limit, f"The longest episode needs {reserved:.1f} GiB")
                # The updates keep their time, so a slow prompt gets fewer rollouts. The number depends on the time only, never on a result.
                clock = program.Clock(last - plan["grpo"]["updates"] * plan["limits"]["update_reserve_seconds"])
                try:                                   # play_all orders by the length of the schema. Without one, the order stays, and every part of it is a fair sample.
                    program.play_all(folder / "rollouts", models / "base", None, [dict(t, schema="") for t in rollouts], plan["rollouts"], clock, runner,
                                     examples=examples, group=plan["rollouts"]["group"], temperature=plan["rollouts"]["temperature"])
                except SystemExit:
                    print("No more time for rollouts", flush=True)          # The updates go on. They measure the time, and bring questions too.
                training.release()
                training.train(folder / "grpo", "grpo", models / "base", plan["seed"], updates, plan["grpo"], runner, start,
                               move=dict(card=plan["card"], tolerance=plan["replay_tolerance"], saved=lambda step: note_steps(folder / "grpo")))
                if sum(len(b["records"]) for b in program.batches(folder, "rollouts")) + len(updates) < plan["least"]["questions"]:
                    raise SystemExit(program.PAUSED)   # Hardly any time was left for rollouts.
        except (ValueError, RuntimeError) as error:
            if not (sql_main.fault(error) or sql_main.out_of_memory(error) or "longest episode" in str(error)):
                raise                                  # From outside. The next session goes on.
            freeze(folder / "failed.json", dict(error=str(error)[:300]))
            print("Failed:", str(error)[:300], flush=True)
            raise SystemExit(program.STOP) from None


def work(store, models, name, deadline):
    plan = read(PLAN)
    memory = program.memory_test() if not os.environ.get(DRY) else dict(passed=True)
    check(memory["passed"], f"The memory limit of the query process does not hold here: {memory}")
    runner_test()
    with scripted(plan) if os.environ.get(DRY) else nullcontext():
        lane(name, store / name, models, deadline, plan)
    print("Finished", name, flush=True)


# ---- A session ----

def log_of(store):
    return read(store / "log.json") if (store / "log.json").exists() else []


def spent(store):
    """Seconds of all sessions. `lost`: of sessions before this one that left no results."""
    return sum(s["seconds"] + s.get("lost", 0) for s in log_of(store))


def contents(store):
    """{file: hash} of everything that a session leaves, without the logs, which grow until its end."""
    return {p.relative_to(store).as_posix(): checksum(p) for p in sorted(store.rglob("*")) if p.is_file() and p.suffix != ".log" and p.name not in ("log.json", FILES, "report.json")}


def session(tmp, began, options):
    """One Kaggle session, with a process for each card. The time of all sessions together is limited."""
    tmp, store, after = Path(tmp).resolve(), Path(options["store"]), Path(options.get("after", "/kaggle/input"))
    plan = read(tmp / PLAN.name)
    earlier = [p.parent for p in after.rglob("pilot.json")] if after.exists() else []
    check(len(earlier) == bool(options.get("goes_on")), "The output of the last session is missing, or there are several")
    if earlier and not store.exists():
        shutil.copytree(earlier[0], store)
    store.mkdir(parents=True, exist_ok=True)
    code = {p.name: checksum(p) for p in sorted(tmp.iterdir()) if p.suffix in (".py", ".json")}
    freeze(store / "pilot.json", dict(plan=hashlib.sha256((tmp / PLAN.name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), code=code))
    (store / FILES).unlink(missing_ok=True)            # That of the session before.
    log, lost = log_of(store), options.get("lost", 0)
    hours, codes, over = plan["limits"]["hours"] - (spent(store) + lost) / 3600, None, threading.Event()
    check(hours > sql_main.RESERVE / 3600, "The time of the pilot is used up")

    def save():
        _atomic_json(store / "log.json", log + [dict(began=began, seconds=time.time() - began, lost=lost, codes=codes)])

    def keep():
        while not over.wait(LOG_SECONDS):              # So a session that dies is counted too.
            save()
    save()
    thread = threading.Thread(target=keep, daemon=True)
    thread.start()
    try:
        codes = sql_main.session(tmp, began, dict(store=str(store), hours=hours, lanes=[[name] for name in plan["prompts"]], program=PLAN.with_suffix(".py").name))
    finally:
        over.set()
        thread.join()
        save()
        _atomic_json(store / FILES, contents(store))
    return codes


def bundle():
    return sql_main.bundle("sql_hidden_pilot", "sql_hidden", "sql_hidden_runner", "sql_hidden_check")


def packed():
    """The archive of sql_main with the two files of settings that this pilot reads."""
    import io
    import zipfile
    memory, inner = io.BytesIO(), zipfile.ZipFile(io.BytesIO(bundle()))
    files = {name: inner.read(name) for name in inner.namelist()}
    files.update({p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in (PLAN, HERE / "sql_hidden_check.json")})
    with zipfile.ZipFile(memory, "w") as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_LZMA)     # sql_main stores its settings uncompressed.
    return memory.getvalue()


# ---- Result ----

def finished_steps(folder):
    """The measurements of all finished updates. The episodes of an update that broke off do not count."""
    path = next((p for p in (folder / "grpo/metrics.json", folder / "grpo/steps.json") if p.exists()), None)
    return read(path)["steps"] if path else []


def measured(folder, plan):
    """The numbers of one prompt, from the rollouts and the episodes of the finished updates together. After so few updates the model is almost the
    untrained one. None without any episode. A gate without a value is not passed."""
    import sql_hidden
    batches, steps = program.batches(folder, "rollouts"), finished_steps(folder)
    first = [r for b in batches for r in b["records"]]
    later = [json.loads(line) for s in steps for line in (folder / f"grpo/rollout-{s['step']:03}.jsonl").read_text(encoding="utf-8").splitlines()]
    records = first + later
    if not records:
        return None
    found, samples = sql_hidden.summary(records), [s for r in records for s in r["samples"]]
    looks, memory = found["lookups"], [s["reserved"] / 2 ** 30 for s in steps + batches] + [read(folder / "worst.json")["reserved_gib"]]
    mean = lambda key: sum(s[key] for s in steps) / len(steps) if steps else None
    return dict(
        questions=len(records), updates=len(steps), score=found["score"], last_query_right=found["last_query_right"], calls=looks["calls"], tokens=found["tokens"], longest=found["longest"],
        score_by_update=[s["score"] for s in steps], mixed_after_a_missing_table=looks["mixed_after_a_missing_table"], right=sum(s["reward"] for s in samples),
        mixed_questions=sorted(r["id"] for r in records if 0 < sum(s["reward"] for s in r["samples"]) < len(r["samples"])), asked=sorted(r["id"] for r in records),
        seconds=dict(rollouts=[round(b["seconds"]) for b in batches], updates=[round(s["seconds"]) for s in steps], sampling=mean("sample_s")),
        gates=dict(table_missing=looks["failures"]["table_missing"], different_tables=looks["different_tables"], mixed=found["mixed"],
                   guesses=1.0 if looks["guessed_of_right"] is None else looks["guessed_of_right"],                  # No right answer at all.
                   repeated=sql_hidden.lookups(later)["repeated"] if later else None, reserved_gib=max(memory), update_seconds=mean("seconds")))


def judged(values, plan):
    """{gate: passed} of one prompt. One that was stopped by the time limit fails the time gate, whatever its finished updates took."""
    passed = lambda value, side, limit: value is not None and (value >= limit - 1e-9 if side == "min" else value <= limit + 1e-9)
    return {k: passed(values["gates"][k], side, limit) and not (k == "update_seconds" and values.get("out_of_time")) for k, (side, limit) in plan["gates"].items()}


def result_of(store, name, plan):
    """The numbers of one prompt, dict(error), or None if there is no answer about it: its card or the session broke off too early.

    Out of time counts against the prompt only in the first session. A later one has less time, for reasons that are not the prompt's. There the
    finished updates decide, as after a crash, if they are enough."""
    folder, log = store / name, log_of(store)
    if (folder / "failed.json").exists():
        return read(folder / "failed.json")
    codes = (log[0]["codes"] if log else None) or []
    values, out = measured(folder, plan), dict(zip(plan["prompts"], codes)).get(name) == program.PAUSED
    if out:
        return dict(values, out_of_time=True) if values else dict(error="No time for a single batch")
    return values if values and all(values[k] >= least for k, least in plan["least"].items()) else None


def choose(found, plan):
    """The prompt of the full run, or None. 0 examples wins unless it fails, or unless 3 examples has clearly more mixed questions: the examples are
    demonstrations too, and an experiment without any is the cleaner one. A prompt without an answer cannot win."""
    none, three = "examples-0", "examples-3"
    good = {k: v is not None and "error" not in v and all(judged(v, plan).values()) for k, v in found.items()}
    if not good[none] or not good[three]:
        return none if good[none] else three if good[three] else None
    shared = set(found[none]["asked"]) & set(found[three]["asked"])
    mixed = {k: len(shared & set(found[k]["mixed_questions"])) / len(shared) for k in (none, three)}
    return three if mixed[three] - mixed[none] >= plan["choice"]["more_mixed"] - 1e-9 else none


def verdict(store):
    """go: a prompt passed, even if nothing is known about the other one. stop: both failed. incomplete: none passed, and one has no answer yet."""
    plan, store = read(PLAN), Path(store)
    found = {name: result_of(store, name, plan) for name in plan["prompts"]}
    chosen, unknown = choose(found, plan), [k for k, v in found.items() if v is None]
    updates = next((s["updates"] for s in plan["full_run"]["sizes"] if found[chosen]["gates"]["update_seconds"] <= s["seconds"]), None) if chosen else None
    return dict(verdict="go" if chosen else "incomplete" if unknown else "stop", unknown=unknown, prompt=chosen, updates=updates, hours=spent(store) / 3600,
                prompts={k: v if v is None or "error" in v else dict({a: b for a, b in v.items() if a not in ("asked", "mixed_questions")}, passed=judged(v, plan)) for k, v in found.items()})


def report(store):
    result = verdict(store)
    _atomic_json(Path(store) / "report.json", result)
    print(json.dumps(result, indent=1))
    return result


# ---- Dry run and local memory test ----

def on_cpu():
    """load_policy and play_all move the model to the GPU. Here it stays."""
    import torch
    move = torch.nn.Module.to
    return patch.object(torch.nn.Module, "to", lambda model, *a, **k: model if a == ("cuda",) else move(model, *a, **k))


class scripted:
    """Answers for the dry run, chosen by a fixed random order: a right search and query, one without the needed table, or the same call again and again."""

    def __init__(self, plan):
        self.random, self.tasks, self.card = random.Random(plan["seed"]), {}, plan["card"]

    def answer(self, tok, context):
        import sql_hidden
        after = tok.decode(context).rsplit("Question: ", 1)[-1]
        task, done = self.tasks.get(after.split("<|im_end|>")[0].strip()), after.split("<|im_start|>assistant")[1:-1]
        if task is None:                               # The memory test repeats parts of prompts.
            return "Done."
        ways = ([(tool, value) for tool, value, _ in sql_hidden.trace_calls(task)], [("list_tables", None), ("execute_sql", "SELECT 1")], [("list_tables", None)] * 9)
        # The second call decides, and the later ones follow it.
        way = 0 if not done else self.random.choice((0, 0, 1, 2)) if len(done) == 1 else 0 if "=describe_table>" in done[1] else 1 if "=execute_sql>" in done[1] else 2
        return sql_hidden.call_text(*ways[way][len(done)]) if len(done) < len(ways[way]) else "Done."

    def __enter__(self):
        import torch
        import sql_agent_train as training
        import sql_hidden
        torch.set_num_threads(1)
        original, plan_card = sql_hidden.prepare, self.card

        def prepare(*args, **options):
            tasks = original(*args, **options)
            self.tasks.update({t["question"]: t for t in tasks})
            return tasks

        def generate(model, tok, contexts, limit, temperature):
            return [(tok.encode(self.answer(tok, c) + "<|im_end|>", add_special_tokens=False), True) for c in contexts]
        machine = training.environment
        self.patches = [on_cpu(), patch.object(sql_hidden, "prepare", prepare), patch.object(training, "generate", generate),
                        patch.object(training, "environment", lambda: dict(machine(), gpu=plan_card))]                      # So train() works as on Kaggle.
        for p in self.patches:
            p.__enter__()

    def __exit__(self, *error):
        for p in reversed(self.patches):
            p.__exit__(*error)


def tiny_model(folder, tokenizer):
    """A random model of the same type with a few thousand weights, and the real tokenizer."""
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from sql_train import load_tokenizer
    tok = load_tokenizer(tokenizer)
    tok.save_pretrained(folder)
    torch.manual_seed(0)
    Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)).save_pretrained(folder)
    (Path(folder) / "model.safetensors.index.json").write_text("{}")


def dry(folder, models, spider):
    """The same archive, session, processes, files and report as on Kaggle. Only the packages, the model and its answers are others."""
    import io
    import zipfile
    folder = Path(folder).resolve()
    check(not folder.exists(), f"{folder} exists already")
    code = folder / "code"
    code.mkdir(parents=True)
    zipfile.ZipFile(io.BytesIO(packed())).extractall(code)
    tiny_model(code / "models/base", Path(models) / "base")

    def ready(tmp, options, deadline):
        # Only the parts that the kernel unpacks too. A missing database is an error here as there.
        parts = read(HERE / "spider_split.json")["parts"]
        names = ["train_spider.json"] + [f"database/{db}.sqlite" for part in ("supervised", "rl") for db in parts[part]["databases"]]
        (tmp / "spider/data/database").mkdir(parents=True)
        for name in names:
            shutil.copyfile(Path(spider) / "data" / name, tmp / "spider/data" / name)
        return sys.executable
    with patch.object(sql_main, "inputs_ready", ready), patch.dict(os.environ, {DRY: "1"}):
        codes = session(code, time.time(), dict(store=str(folder / NAME), after=str(folder / "none")))
    check(codes == [0] * len(codes), f"A card failed: {codes}. See the logs in {folder / NAME}")
    return report(folder / NAME)


def memory(models, spider, output):
    """How the memory grows with the length of an episode, in bfloat16, for GPUs of 8 GB. A T4 needs float32, where the weights alone take 7.0 GiB.
    The largest cases do not fit here. worst_batch tests them on the T4 before anything else."""
    import torch
    from sql_agent import MAX_NEW
    import sql_agent_train as training
    import sql_hidden
    from sql_hidden_runner import HiddenRunner
    from sql_train import load_policy, peak
    os.environ["SPIDER_DIR"] = str(Path(spider).resolve())
    plan, found = read(PLAN), {}
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((free - 2 ** 29) / total)        # Otherwise Windows would use the slow main memory.
    tok, model, _, params = load_policy(Path(models) / "base", None, "bfloat16")
    opt, weights = torch.optim.AdamW(params, lr=plan["grpo"]["lr"], weight_decay=0.), round(torch.cuda.memory_allocated() / 2 ** 30, 2)
    with HiddenRunner() as runner:
        rollouts, updates, examples = questions(plan, runner)
    chosen = {name: [examples[i] for i in ids] for name, ids in plan["prompts"].items()}
    longest = {name: longest_episode(tok, rollouts + updates, some) for name, some in chosen.items()}
    text = max((sql_hidden.prompt_ids(tok, t, chosen["examples-3"]) for t in rollouts), key=len)
    fill = lambda length: (text * (length // len(text) + 1))[:length]

    def measured(what, work):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            work()
            found[what] = {k: round(v / 2 ** 30, 2) for k, v in peak().items()}
        except torch.OutOfMemoryError:
            found[what] = None
            opt.zero_grad(set_to_none=True)
        print(what, found[what] or "does not fit here", flush=True)
    for length in (1000, 2000, 3000, 3500, *sorted(longest.values())):
        sequence = [(fill(length), [0] * (length - MAX_NEW) + [1] * MAX_NEW)]
        measured(f"update with an episode of {length}", lambda: training.grpo_update(model, opt, params, sequence, torch.ones(1), tok.pad_token_id))
    model.eval()
    for count, width in [(1, n - 32) for n in sorted(longest.values())] + [(8, 1000), (16, 1000), (24, 1000)]:
        measured(f"sampling {count} x {width}", lambda: training.generate(model, tok, [fill(width)] * count, 32, 0.8))
    result = dict(gpu=torch.cuda.get_device_name(), dtype="bfloat16", weights_gib=weights, longest_possible=longest, gib=found)
    _atomic_json(Path(output), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "dry", "memory", "report", "work"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--spider", type=Path)
    parser.add_argument("--store", type=Path, help="Only inside a session")
    parser.add_argument("--lanes", help="Only inside a session")
    parser.add_argument("--deadline", type=float, help="Only inside a session")
    args = parser.parse_args()
    if args.action == "show":
        print(json.dumps(read(PLAN)["limits"], indent=1), "\nPlan hash:", plan_hash())
    elif args.action == "work":
        work(args.store, args.models, args.lanes, args.deadline)
    elif args.action == "dry":
        dry(args.path, args.models, args.spider)
    elif args.action == "memory":
        memory(args.models, args.spider, args.path)
    else:
        report(args.path)
