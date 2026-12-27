"""The feasibility check of the multi-turn SQL experiment on one Kaggle T4. Rules, sizes and pins: sql_agent_plan.json.

    python sql_agent_check.py show                                              Estimated hours and the plan hash
    python sql_agent_check.py pins                                              Compare every pinned hash with its source, without the weights
    python sql_agent_check.py build FOLDER --owner NAME --approve PLAN_HASH     Write the private kernel. Uploads nothing
    python sql_agent_check.py build FOLDER ... --part 2                         Continue from the output of part 1
    python sql_agent_check.py report FOLDER                                     Print the results in a downloaded output

No command here starts a GPU job. The owner pushes the folder with the command that `build` prints.
"""
import argparse
import ast
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import urllib.request
import zipfile

from e10_data import HERE, SOURCES, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import spider_data
from spider_sql import MEMORY_MB, Runner
import sql_agent

PLAN = HERE / "sql_agent_plan.json"
NAME = "sql-agent-check"
STEPS = ("memory", "batching", "traces", "trained-greedy", "trained-sampled", "update", "base-0", "base-3", "official-0")
NEEDS = {"trained-greedy": "traces", "trained-sampled": "traces", "update": "trained-sampled"}
PAUSED, STOP = 75, 76          # Exit codes of a step: no time left, and a failed test after which nothing else makes sense.
KERNEL = '''"""Built by sql_agent_check.py."""
import base64, hashlib, io, sys, time, zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
BEGAN, BUNDLE, DIGEST = time.time(), "@BUNDLE@", "@DIGEST@"
with TemporaryDirectory() as tmp:
    packed = base64.b85decode(BUNDLE)
    assert hashlib.sha256(packed).hexdigest() == DIGEST
    zipfile.ZipFile(io.BytesIO(packed)).extractall(tmp)
    sys.path.insert(0, tmp)
    import sql_agent_check
    sql_agent_check.session(Path(tmp), BEGAN)
'''


def plan_hash():
    return hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def same_prompt(sha256="0a4295c84379a8300d21ceb17e2fe6ff08a25e10674e23aeec544b8fed034416"):
    """The plan of the check was approved for the first prompt and its rule for the answer. With another one it would measure something else."""
    check(hashlib.sha256(sql_agent.SYSTEM.encode()).hexdigest() == sha256, "Not started. The check is finished, and its plan belongs to an older prompt and answer rule")


# ---- Questions ----

def hashed(items, salt):
    return sorted(items, key=lambda x: hashlib.sha256(f"{salt}:{x['id']}".encode()).hexdigest())


def ids_hash(items):
    return hashlib.sha256("\n".join(x["id"] for x in items).encode()).hexdigest()


def fitting(tasks, tok):
    return [t for t in tasks if len(sql_agent.prompt_ids(tok, t)) <= sql_agent.MAX_PROMPT]


def held_out_items(plan):
    """One question for each different query, so that two wordings of one task do not count twice."""
    chosen = {}
    for item in hashed(spider_data.load_part("held_out"), plan["salt"]):
        chosen.setdefault((item["db_id"], item["query"]), item)
    return list(chosen.values())


def seen_held_out(plan, tok, runner):
    """The held-out questions that the check has scored. Their results have shaped the main experiment."""
    return fitting(sql_agent.prepare(held_out_items(plan), runner), tok)[:plan["scores"]["questions"]]


def load_tasks(plan, tok, runner):
    """The fixed questions of the check. They must match the hashes in the plan."""
    supervised = hashed(spider_data.load_part("supervised"), plan["salt"])
    examples = [next(x for x in supervised if x["id"] == i) for i in plan["examples"]]
    found = dict(held_out=seen_held_out(plan, tok, runner),
                 traces=fitting(sql_agent.prepare(supervised, runner), tok)[:plan["traces"]["updates"] * plan["traces"]["batch"]])
    for name, tasks in found.items():
        check(ids_hash(tasks) == plan["questions_sha256"][name], f"The {name} questions differ from the plan")
    return dict(found, examples=sql_agent.prepare(examples, runner))


# ---- Steps ----

COUNT = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 5000) "
WIDE = "x || " + "hex(" * 8 + "'" + "a" * 3000 + "'" + ")" * 8        # 768 KB, and different in each row.
HUNGRY = dict(distinct=f"{COUNT}SELECT count(DISTINCT {WIDE}) FROM c",
              sort=f"{COUNT}SELECT length(b) FROM (SELECT {WIDE} AS b FROM c ORDER BY b LIMIT 1 OFFSET 4000)",
              table=f"{COUNT}, m AS MATERIALIZED (SELECT {WIDE} AS b FROM c) SELECT count(*) FROM m a, m b WHERE a.b < b.b")


def memory_holds(codes, found, system):
    """Every query needs gigabytes and must stop because the allocation failed. A killed process or the time limit proves nothing.

    The peak is only known on Linux, and there it must be known.
    """
    return codes == {MEMORY_MB // 2: 0, MEMORY_MB + 100: 3} and all(
        f["then"] and f["status"] == "result_too_large" and f["error"] == "Out of memory"
        and (system != "linux" or f["peak_mb"] is not None and f["peak_mb"] <= MEMORY_MB) for f in found)


def memory_test():
    """The memory limit of the query process must hold on this system, and normal queries must still work after it."""
    probe = "import sys, sql_score\nsql_score.limit_memory({})\ntry:\n    bytearray({} * 2 ** 20)\nexcept MemoryError:\n    sys.exit(3)\n"
    codes = {size: subprocess.run([sys.executable, "-c", probe.format(MEMORY_MB, size)], cwd=HERE).returncode
             for size in (MEMORY_MB // 2, MEMORY_MB + 100)}
    found = []
    with TemporaryDirectory() as folder, Runner() as runner:
        path = Path(folder) / "t.sqlite"
        connection = sqlite3.connect(path)
        connection.executescript("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1), (2);")
        connection.close()
        for name, sql in HUNGRY.items():
            with Peak(runner.process.pid) as peak:
                result = runner.run(path, sql)
            found.append(dict(query=name, status=result.status, error=result.error, seconds=result.seconds, peak_mb=peak.mb, peak_from=peak.source,
                              then=runner.run(path, "SELECT x FROM t").rows == ((1,), (2,))))
    return dict(system=sys.platform, passed=memory_holds(codes, found, sys.platform), allocation_codes={str(k): v for k, v in codes.items()}, queries=found)


class Peak:
    """The largest address space of a process in MB, or None where it is unknown. gVisor, the system of Modal, has no VmPeak.

    There VmSize is read all the time, which can miss a short peak. The limit itself is tested by `codes` and the queries.
    """

    def __init__(self, pid):
        self.path, self.mb, self.source, self.stop = Path(f"/proc/{pid}/status"), None, None, threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def read(self):
        try:                                           # Gone if the process was killed.
            sizes = dict(line.split(":") for line in self.path.read_text().splitlines() if line.startswith(("VmPeak", "VmSize")))
        except OSError:
            return
        if sizes:
            self.source = "VmPeak" if "VmPeak" in sizes else "VmSize"
            self.mb = max(self.mb or 0, int(sizes[self.source].split()[0]) / 1024)

    def watch(self):
        while not self.stop.wait(0.002):
            self.read()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.read()


class Clock:
    """Stops the work before the deadline. A unit starts only if the slowest one so far would still fit."""

    def __init__(self, deadline):
        self.deadline, self.longest = deadline, 0

    def __enter__(self):
        if time.time() + 1.3 * self.longest >= self.deadline:
            raise SystemExit(PAUSED)
        self.began = time.time()

    def __exit__(self, *_):
        self.longest = max(self.longest, time.time() - self.began)


def play_all(folder, model_path, adapter, tasks, settings, clock, runner, *, examples=(), group=1, temperature=None):
    """Episodes for all tasks, saved after every batch."""
    import torch
    import sql_agent_train as training
    from sql_train import load_base, peak, step_seed
    freeze_to = dict(tasks=ids_hash(tasks), examples=[e["id"] for e in examples], group=group, temperature=temperature, settings=settings,
                     adapter=checksum(Path(adapter) / "adapter_model.safetensors") if adapter else None,
                     model=checksum(Path(model_path) / "model.safetensors.index.json"))
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / "settings.json", freeze_to)
    size, model = max(1, settings["sequences"] // group), None
    ordered = sorted(tasks, key=lambda t: len(t["schema"]))            # Similar lengths in a batch.
    for number, at in enumerate(range(0, len(ordered), size), 1):
        path = folder / f"batch-{number:03}.json"
        if path.exists():
            continue
        with clock:
            if model is None:
                tok, model = load_base(model_path, settings["dtype"])
                if adapter:
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
                model.to("cuda")
            training.seed_everything(step_seed(settings["seed"], number))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            records, sequences = training.play(model, tok, ordered[at:at + size], runner, group=group, temperature=temperature, examples=examples)
            _atomic_json(path, dict(records=records, seconds=time.perf_counter() - began, **peak(),
                                    sequences=sequences if temperature else None))


def update_test(folder, model_path, adapter, sampled, settings):
    """One GRPO update with the questions whose sampled episodes are the longest. The updated weights are thrown away.

    Every episode gets weight +1 or -1. In a real update questions with only right or only wrong answers are left out, so this
    is the slowest case. A small update before it lets AdamW allocate its state. There every weight is 1, because equal episodes with
    +1 and -1 would have no gradient.
    """
    import torch
    import sql_agent_train as training
    from sql_train import load_policy, peak
    groups = []
    for path in sorted(sampled.glob("batch-*.json")):
        data = read(path)
        size = len(data["sequences"]) // len(data["records"])
        groups += [data["sequences"][i:i + size] for i in range(0, len(data["sequences"]), size)]
    groups.sort(key=lambda g: -sum(len(ids) for ids, _ in g))
    tok, model, _, params = load_policy(model_path, adapter, settings["dtype"])
    opt = torch.optim.AdamW(params, lr=settings["lr"], weight_decay=0.)
    found = {}
    for name, part in (("shortest", groups[-1:]), ("longest", groups[:settings["batch"]])):
        sequences = [s for g in part for s in g]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        weights = [1., -1.] * (len(sequences) // 2) if name == "longest" else [1.] * len(sequences)
        stats = training.grpo_update(model, opt, params, sequences, torch.tensor(weights), tok.pad_token_id)
        found[name] = dict(stats, seconds=time.perf_counter() - began, episodes=len(sequences), all_tokens=sum(len(ids) for ids, _ in sequences),
                           longest=max(len(ids) for ids, _ in sequences), **peak())
    _atomic_json(folder / "update.json", found)


def step(name, root, models, deadline, plan=None):
    """Run one step, or continue it. It is finished when its folder has done.json."""
    plan, folder, clock = plan or read(PLAN), root / name, Clock(deadline)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        return
    began = time.time()
    if name == "memory":
        found = memory_test()
        _atomic_json(folder / "memory.json", found)
        if not found["passed"]:
            raise SystemExit(STOP)
    elif name == "update":
        check((root / "trained-sampled/done.json").exists(), "Needs the sampled episodes")
        with clock:
            update_test(folder, models / "base", root / "traces/adapter", root / "trained-sampled", plan["update"])
    else:
        import sql_agent_train as training
        from sql_train import load_tokenizer
        with Runner() as runner:
            tasks = load_tasks(plan, load_tokenizer(models / "base"), runner)
            if name == "batching":
                from sql_train import load_base
                ordered = sorted((sql_agent.trace(load_tokenizer(models / "base"), t) for t in tasks["traces"]), key=lambda s: len(s[0]))
                tok, model = load_base(models / "base", plan["traces"]["dtype"])
                found = training.batching_test(model.to("cuda"), tok, [ordered[i * (len(ordered) - 1) // 3] for i in range(4)],
                                               plan["batching"]["tolerance"])
                _atomic_json(folder / "batching.json", found)
                if not found["passed"]:
                    raise SystemExit(STOP)
            elif name == "traces":
                os.environ["E13_STOP_AT"] = str(deadline - 300)        # Read by pause_point before every update.
                training.train(folder, "traces", models / "base", plan["seed"], tasks["traces"], plan["traces"], runner)
            else:
                trained, held_out = name.startswith("trained"), tasks["held_out"]
                settings = dict(plan["sampled" if name == "trained-sampled" else "scores"], seed=plan["seed"])
                play_all(folder, models / ("official" if name.startswith("official") else "base"), root / "traces/adapter" if trained else None,
                         held_out[:plan["sampled"]["questions"]] if trained else held_out, settings, clock, runner,
                         examples=tasks["examples"] if name.endswith("-3") else (),
                         **(dict(group=settings["group"], temperature=settings["temperature"]) if name == "trained-sampled" else {}))
    _atomic_json(folder / "done.json", dict(seconds_last_session=time.time() - began))


# ---- Report ----

def batches(root, name):
    return [read(p) for p in sorted((root / name).glob("batch-*.json"))]


def memory_gib(parts):
    """The highest allocated memory, and what PyTorch held for it. The limit is for the second one."""
    return {f"{name}_gib": max(p[key] for p in parts) / 2 ** 30 for name, key in (("allocated", "peak"), ("reserved", "reserved"))}


def judged(go, values):
    """Every go / no-go rule with its value and verdict, and the verdict of all."""
    rules = {}
    for name, rule in go.items():
        value = values[name]
        rules[name] = dict(value=value, **rule, verdict="incomplete" if value is None else "pass" if
                           (value is True if "is" in rule else rule.get("min", value) <= value <= rule.get("max", value)) else "fail")
    verdicts = {r["verdict"] for r in rules.values()}
    return rules, "no-go" if "fail" in verdicts else "incomplete" if "incomplete" in verdicts else "go"


def report(root, plan=None):
    """Everything measured so far, and the go / no-go rules. A rule without its number is `incomplete`."""
    plan, scores, times, memory_used = plan or read(PLAN), {}, {}, {}
    for name in STEPS:
        parts = batches(root, name)
        if parts:
            scores[name] = dict(sql_agent.summary([r for p in parts for r in p["records"]]), questions=sum(len(p["records"]) for p in parts),
                                seconds=sum(p["seconds"] for p in parts), **memory_gib(parts),
                                finished=(root / name / "done.json").exists())
    saved = lambda path: read(root / path) if (root / path).exists() else None
    steps, update, memory = saved("traces/metrics.json"), saved("update/update.json"), saved("memory/memory.json")
    if steps:
        times["trace_update_seconds"] = sum(s["seconds"] for s in steps["steps"]) / len(steps["steps"])
        memory_used["traces"] = memory_gib(steps["steps"])
        times["trace_loss"] = [round(s["loss"], 4) for s in steps["steps"]]
    greedy, sampled = (scores.get(n) if scores.get(n, {}).get("finished") else None for n in ("trained-greedy", "trained-sampled"))
    batching = saved("batching/batching.json")
    values = dict(memory_limit=memory and memory["passed"], batching=batching and batching["passed"],
                  greedy_score=greedy and greedy["score"], mixed_questions=sampled and sampled["mixed"],
                  later_query_changes_result=sampled and sampled["changed"], peak_gib=None, hours_per_run=None)
    memory_used.update({name: {k: s[k] for k in ("allocated_gib", "reserved_gib")} for name, s in scores.items()})
    if update:
        memory_used["update"] = memory_gib(list(update.values()))
    if update and sampled and steps:                                       # The steps that a real run has too.
        run, longest = plan["run"], update["longest"]
        values["peak_gib"] = max(memory_used[n]["reserved_gib"] for n in ("traces", "trained-sampled", "update"))
        episodes = run["batch"] * run["group"]
        mean = sum(s["length"] for p in batches(root, "trained-sampled") for r in p["records"] for s in r["samples"]) / sampled["episodes"]
        times["sampling_seconds_per_update"] = sampled["seconds"] / sampled["episodes"] * episodes
        times["update_seconds"] = longest["seconds"] / longest["all_tokens"] * mean * episodes
        values["hours_per_run"] = run["updates"] * (times["sampling_seconds_per_update"] + times["update_seconds"]) / 3600
    rules, verdict = judged(plan["go"], values)
    copied, limit = sampled and sampled["right_copied"], plan["review"]["right_copied"]
    review = dict(right_copied=copied, **limit, needed=copied is not None and copied > limit["max"])
    return dict(verdict=verdict, review=review, rules=rules, scores=scores,
                times=times, memory_gib=memory_used, update=update, memory=memory, batching=batching, sessions=saved("sessions.json"), plan_sha256=plan_hash())


# ---- Inside the kernel ----

def fetch(tmp, plan, deadline, parts=("supervised", "held_out")):
    """Pinned public files: both models, and the Spider archive. Only the training questions and the needed databases are unpacked."""
    def curl(url, path, sha256):
        if not path.exists():
            subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(path), url], check=True, timeout=max(1, deadline - time.time()))
        check(checksum(path) == sha256, f"{path.name} is not the pinned file")
    for name, model in plan["models"].items():
        folder = tmp / "models" / name
        folder.mkdir(parents=True, exist_ok=True)
        for file, sha256 in model["files"].items():
            curl(f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{file}", folder / file, sha256)
    archive = tmp / "spider.zip"
    curl(plan["data"]["url"], archive, plan["data"]["sha256"])
    unpack_spider(archive, tmp / "spider", parts)


def unpack_spider(archive, target, parts=("supervised", "held_out")):
    """Never unpacks a file of dev or test."""
    split = read(spider_data.SPLIT)["parts"]
    names = {db for part in parts for db in split[part]["databases"]}
    (target / "data/database").mkdir(parents=True)
    with zipfile.ZipFile(archive) as source:
        for member, path in [("train_spider.json", "train_spider.json")] + [
                (f"database/{n}/{n}.sqlite", f"database/{n}.sqlite") for n in sorted(names)]:
            with source.open(f"spider/{member}") as data, open(target / "data" / path, "wb") as out:
                shutil.copyfileobj(data, out)


def session(tmp, began, out=Path("/kaggle/working"), inputs=Path("/kaggle/input")):
    """One Kaggle session. The time of all sessions together is limited, and a report is written whatever happens."""
    plan, root = read(tmp / PLAN.name), out / NAME
    previous = [p.parent for p in inputs.rglob("sessions.json")] if inputs.exists() else []
    check(len(previous) <= 1, "More than one earlier output")
    if previous and not root.exists():
        shutil.copytree(previous[0], root)
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "plan.json", {p.name: checksum(p) for p in sorted(tmp.iterdir()) if p.suffix in (".py", ".json")})     # Plan and code.
    log = read(root / "sessions.json") if (root / "sessions.json").exists() else []
    deadline = began + plan["limits"]["seconds"] - sum(s["seconds"] for s in log) - plan["limits"]["reserve_seconds"]
    entry = dict(began=began, seconds=0, steps={}, error=None)

    def save():
        entry["seconds"] = time.time() - began
        _atomic_json(root / "sessions.json", log + [entry])
    save()
    env = dict(os.environ, PYTHONPATH=str(tmp), SPIDER_DIR=str(tmp / "spider"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               CUDA_VISIBLE_DEVICES="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    python = sys.executable
    try:
        from e13_kernel import install
        python = install(tmp, dict(hard=deadline - began), began)
        (tmp / "models").mkdir(exist_ok=True)
        (tmp / "model").rename(tmp / "models/official")                # install has already downloaded it.
        fetch(tmp, plan, deadline)
        for name in STEPS:
            left = deadline - time.time()
            if left <= 60:
                break
            if name in NEEDS and not (root / NEEDS[name] / "done.json").exists():
                entry["steps"][name] = f"skipped, needs {NEEDS[name]}"
                continue
            with open(root / f"{name}.log", "a") as output:
                try:
                    code = subprocess.run([str(python), "sql_agent_check.py", "step", str(root), "--name", name, "--models", str(tmp / "models"),
                                           "--deadline", str(deadline)], cwd=tmp, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=left).returncode
                except subprocess.TimeoutExpired:
                    code = PAUSED
            entry["steps"][name] = {0: "done", PAUSED: "paused", STOP: "test failed, stopped"}.get(code, f"failed with code {code}")
            save()
            print(name, entry["steps"][name], round(time.time() - began), "s", flush=True)
            if code in (PAUSED, STOP) or code and name in ("memory", "batching"):      # A crash of these two tests nothing, too.
                break
    except Exception as error:
        entry["error"] = f"{type(error).__name__}: {error}"[:1000]
    save()
    subprocess.run([str(python), "sql_agent_check.py", "report", str(root)], cwd=tmp, env=env, timeout=plan["limits"]["reserve_seconds"])


# ---- On the owner's computer ----

def modules(*names):
    """The named modules and every local module they import, also inside functions. The task generator is not needed here."""
    found, todo = set(), list(names)
    while todo:
        name = todo.pop()
        if name in found or name in ("sql_tasks", "e13_session") or not (HERE / f"{name}.py").exists():
            continue
        found.add(name)
        for node in ast.walk(ast.parse((HERE / f"{name}.py").read_text(encoding="utf-8"))):
            todo += [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
    return sorted(found)


def download(url):
    with urllib.request.urlopen(url, timeout=60) as answer:                    # Follows redirects.
        return answer.read()


def check_pins(plan=None, get=download):
    """Compare every pinned hash of the plan with Hugging Face at the pinned revision. Needs the network, about 20 MB.

    Large files are not downloaded: Hugging Face lists their SHA-256. Small files are downloaded and hashed.
    """
    plan, wrong = plan or read(PLAN), []
    repository, _, rest = plan["data"]["url"].partition("/resolve/")
    revision, name = rest.split("/")
    sources = [("models", m["repository"], m["revision"], m["files"]) for m in plan["models"].values()]
    sources.append(("datasets", repository.removeprefix("https://huggingface.co/datasets/"), revision, {name: plan["data"]["sha256"]}))
    for kind, repository, revision, files in sources:
        listed = {f["path"]: f for f in json.loads(get(f"https://huggingface.co/api/{kind}/{repository}/tree/{revision}"))}
        for name, pinned in files.items():
            found, prefix = listed.get(name), "" if kind == "models" else "datasets/"
            if found is None:
                sha256 = "missing"
            elif "lfs" in found:
                sha256 = found["lfs"]["oid"]
            else:
                data = get(f"https://huggingface.co/{prefix}{repository}/resolve/{revision}/{name}")
                sha256 = hashlib.sha256(data).hexdigest() if len(data) == found["size"] else "wrong size"
            print("ok   " if sha256 == pinned else "WRONG", repository, name, flush=True)
            if sha256 != pinned:
                wrong.append(f"{repository} {name}: pinned {pinned}, found {sha256}")
    check(not wrong, "Wrong pins. " + "; ".join(wrong))


def bundle(*more):
    files = [f"{n}.py" for n in modules("sql_agent_check", "sql_agent_train", "e13_kernel", *SOURCES, *more)]
    files += [PLAN.name, "spider_split.json", "sql_probe.json", "e10_requirements.txt"]
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_LZMA) as archive:
        for name in files:
            archive.writestr(zipfile.ZipInfo(name), (HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n"))
    return memory.getvalue()


def build(folder, owner, approve, part=1):
    """Write kernel.py and its metadata. This uploads and starts nothing."""
    if approve != plan_hash():
        raise SystemExit(f"Needs the owner's yes: --approve {plan_hash()}")
    check(part >= 1 and owner, "Need an owner and a part from 1")
    same_prompt()
    packed = bundle()
    script = KERNEL.replace("@BUNDLE@", base64.b85encode(packed).decode()).replace("@DIGEST@", hashlib.sha256(packed).hexdigest())
    check(len(script) < 800_000, "The script is too large for Kaggle")
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    slug = f"{NAME}-{part}"
    (folder / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
        enable_internet=True, machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[], model_sources=[],
        kernel_sources=[f"{owner}/{NAME}-{part - 1}"] if part > 1 else []), indent=1))
    print(f"{len(script) / 1000:.0f} KB. Nothing was uploaded. To start it, the owner runs:\n"
          f"kaggle kernels push -p {folder} -t {read(PLAN)['limits']['seconds']} --accelerator NvidiaTeslaT4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "pins", "build", "report", "step"))
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--owner")
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--part", type=int, default=1)
    parser.add_argument("--name", choices=STEPS, help="Only inside the kernel")
    parser.add_argument("--models", type=Path, help="Only inside the kernel")
    parser.add_argument("--deadline", type=float, help="Only inside the kernel")
    args = parser.parse_args()
    if args.action == "show":
        print(json.dumps(read(PLAN)["estimate"], indent=1), "\nPlan hash:", plan_hash())
    elif args.action == "pins":
        check_pins()
    elif args.action == "build":
        build(args.folder, args.owner, args.approve, args.part)
    elif args.action == "step":
        step(args.name, args.folder, args.models, args.deadline)
    else:
        found = report(args.folder)
        _atomic_json(args.folder / "report.json", found)
        print(json.dumps(found, indent=1))
