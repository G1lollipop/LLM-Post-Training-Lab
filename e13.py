"""E13 schedule, submission checks and training. See E13_RUNNER.md."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import time

from e10_data import HERE, SOURCES as BASE, check, checksum, freeze, order_hash, read
from e10_job import Ledger, supervise
from evaluate_gsm8k import _atomic_json
from sql_method import update_settings
from sql_probe import SOURCES, file_hash
from sql_score import load_file, task_hash

PLAN = HERE / "e13_plan.json"
PROBE = read(HERE / "sql_probe.json")
ARMS = ("grpo", "positive")
CLOUD = (*SOURCES, "sql_update", "e13", "e13_modal", "e13_stats")


def manifest():
    files = [f"{n}.py" for n in (*BASE, *CLOUD, "e10_modal", "e13_final", "e13_session", "e13_kaggle", "e13_kernel",
                                 "sql_tasks", "sql_structures", "sql_mutations")]
    files += ["sql_tasks.json", "sql_probe.json", "e10_requirements.txt"]
    return {**{n: file_hash(HERE / n) for n in files}, "e13_plan.json": file_hash(PLAN)}


def schedule(plan):
    seeds, rates = plan["seeds"], plan["tuning"]["rates"]
    months = list(plan["cost"]["hard_limit_usd"]) if "cost" in plan else ["main"]
    main = [seed for month in months for seed in seeds[month]]
    check(len(set(main)) == len(main) == 10 and seeds["tuning"] not in main, "Expected ten distinct pairs")
    check(tuple(plan["arms"]) == ARMS and sorted(set(rates)) == rates and rates[0] > 0, "Invalid arms or rates")
    if "platform" in plan:
        platform = plan["platform"]
        check(set(platform["dtype"].values()) == {"float32"} and not platform["autocast"]
              and not platform["grad_scaler"], "E13 requires float32 without mixed precision")
        for phase, recipe in (("warmup", plan["warmup"]), ("grpo", plan["online"])):
            check(update_settings(phase, dict(recipe, dtype="float32"))["dtype"] == "float32", "Wrong precision")
    jobs = {"start": (months[0], seeds["tuning"], None)}
    for i, rate in enumerate(rates):
        jobs[f"tune-{i+1}"] = (months[0], seeds["tuning"], rate)
    for month in months:
        for seed in seeds[month]:
            jobs[f"pair-{seed}"] = (month, seed, None)
    jobs["final"] = (months[-1], None, None)
    return jobs


def phases(plan, job):
    if job == "start":
        return ["warmup", "dev-warmup"]
    if job.startswith("tune-"):
        return [phase for arm in ARMS for phase in (arm, "dev-" + arm)]
    if job == "final":
        seeds = plan["roster"] if "roster" in plan else plan["seeds"]["main"]
        return [f"pair-{seed}/{arm}" for seed in seeds for arm in ("warmup", *ARMS)]
    pairs = [name for name in schedule(plan) if name.startswith("pair-")]
    return ["warmup", *(ARMS if pairs.index(job) % 2 == 0 else reversed(ARMS))]


def history(store):
    """Append-only reservations. An ambiguous launch blocks the whole queue, even across months."""
    check(store.get("plan") == file_hash(PLAN), "Missing or incorrect queue initialization")
    rows = []
    check((len(store)-1) % 3 == 0, "Unsettled launch. Reconcile before continuing")
    for i in range((len(store)-1)//3):
        ticket = store.get(f"claim-{i}")
        result = store.get(f"result-{i}")
        check(ticket and ticket["index"] == i and store.get(f"started-{i}") and result
              and result["ticket"] == task_hash(ticket), "Missing or unsettled slot. Reconcile before continuing")
        rows.append((ticket, result))
    return rows


def next_job(plan, rows, sources):
    jobs = iter(schedule(plan))
    name = next(jobs)
    for ticket, result in rows:
        check(ticket["sources"] == sources and ticket["job"] == name, "Code, plan or queue changed")
        check(not result.get("no_rate"), "No eligible learning rate. Stop for review.")
        if result["done"]:
            name = next(jobs, None)
    return name


def preflight(stats, rows, job, month, approved, spent, sources):
    """spent is the owner's current cumulative workspace charge for this experiment this month."""
    plan, cost = stats.PLAN, stats.COST
    check(job == next_job(plan, rows, sources) and job is not None, "Only the next unfinished job can run")
    stage, seed, rate = schedule(plan)[job]
    kind = job.split("-")[0]
    prior = [(t, r) for t, r in rows if t["job"] == job]
    months = list(cost["hard_limit_usd"])
    check(month == stage or (kind == "pair" and months.index(month) > months.index(stage)), "Wrong month")
    check(not rows or months.index(month) >= months.index(rows[-1][0]["month"]), "Cannot move back a month")
    limit = cost["limits"]
    used = sum(r["seconds"] for _, r in prior)
    remaining = limit["seconds"][kind] - used
    check(len(prior) < limit["attempts"] and remaining >= 1, "Attempt or time limit reached")
    monthly = [(t, r) for t, r in rows if t["month"] == month]
    floor = max((t["spent"] + r.get("elapsed", r["seconds"]) * stats.price(True) for t, r in monthly), default=0.)
    check(math.isfinite(spent) and spent >= 0, "Enter cumulative monthly charges")
    spent = max(spent, floor)
    left = dict(used=used, attempts=limit["attempts"]-len(prior))
    check(approved == cost["hard_limit_usd"][month] and stats.may_start(month, kind, spent, **left),
          "Approval missing or job and reserve exceed the monthly cap")
    for period in months:
        first = "tune" if period == months[0] else "pair"
        measured = next((t["job"] for t, _ in rows if t["month"] == period and t["kind"] == first), None)
        elapsed = sum(r["seconds"] for t, r in rows if t["job"] == measured)
        check(elapsed <= stats.seconds(first) * cost["stop_if_slower_than"], "Too slow. Stop for review")
    return dict(index=len(rows), job=job, kind=kind, seed=seed, rate=rate, month=month, spent=spent,
                approved=approved, sources=sources, attempt=len(prior)+1, remaining=remaining,
                reserved=stats.ceiling(kind, **left), lost=prior[-1][1].get("lost") if prior else None,
                previous={t["job"]: r["seal"] for t, r in rows if r["done"]})


def practice(plan, seed):
    """Construct the upload locally from verified sets. No user-supplied prompts or files."""
    from sql_data import build_set
    sets, messages = {}, {}
    names = ["warmup", "online"]
    if seed == plan["seeds"]["tuning"]:
        names.extend(plan["tuning"]["sets"])
    for name in names:
        training = name in ("warmup", "online")
        tasks, prompts = build_set(name, seed if training else None)
        sets[f"{name}:{seed}" if training else name] = tasks
        messages.update(prompts)
    return json.dumps(dict(sets=sets, messages=messages), sort_keys=True).encode()


def verify_tasks(path, digest, seed, plan):
    data = load_file(path, digest)
    keys = {f"warmup:{seed}", f"online:{seed}"}
    if seed == plan["seeds"]["tuning"]:
        keys.update(plan["tuning"]["sets"])
    check(set(data["sets"]) == keys, "Wrong seed or development sets")
    check(set(data["messages"]) == {t["id"] for tasks in data["sets"].values() for t in tasks}, "Wrong prompts")


def development(records):
    """Average answers within tasks, tasks within structures, then structures equally."""
    import e13_stats
    result = {}
    for mode, rows in records.items():
        groups = defaultdict(list)
        new = set()
        for row in rows:
            groups[row["structure"]].append(fmean(a.get("hidden", 0) for a in row["samples"]))
            if row["set"] == "dev_new":
                new.add(row["structure"])
        overall = fmean(map(fmean, groups.values()))
        if mode == "sampled":
            overall = e13_stats.tuning_score([dict(structure=r["structure"],
                                                   samples=[a.get("hidden", 0) for a in r["samples"]]) for r in rows])
        result[mode] = dict(all=overall, new=fmean(fmean(groups[s]) for s in sorted(new)))
    return result


def checked_summary(folder, arm, tasks, plan):
    """Rebuild the two summaries from the exact ordered development batches, including after a resume."""
    base = folder / f"dev-{arm}"
    if (folder / arm / "nonfinite.json").exists():
        check(read(base / "summary.json") is None, "Divergent arm has a score")
        return None
    records = {}
    for mode, count in (("greedy", 1), ("sampled", plan["tuning"]["samples"])):
        size = PROBE["evaluation"]["sequences"] // count
        records[mode] = []
        paths = sorted(base.glob(f"{mode}-*.json"))
        for i, (path, at) in enumerate(zip(paths, range(0, len(tasks), size), strict=True), 1):
            batch = read(path)
            rows = batch["records"]
            check(path.name == f"{mode}-{i:03}.json" and
                  batch["sha256"] == task_hash([folder.name, base.name, path.name, rows]),
                  "Changed development batch")
            for row, task in zip(rows, tasks[at:at+size], strict=True):
                check(all(row[k] == task[k] for k in ("id", "set", "structure")) and len(row["samples"]) == count,
                      "Development roster or answer count changed")
                for a in row["samples"]:
                    check(a["score"] in (0, 1) and (a["score"] == 1) == ("hidden" in a)
                          and a.get("hidden", 0) in (0, 1) and (a["ended"] or a["score"] == 0),
                          "Inconsistent development scores")
            records[mode].extend(rows)
    summary = development(records)
    check(summary == read(base / "summary.json"), "Development summary changed")
    return summary


def selection(stats, root):
    plan = stats.PLAN
    table = {}
    for name in schedule(plan):
        if name.startswith(("start", "tune-")):
            folder = root / name
            data = load_file(folder / "tasks.json", read(folder / "ticket.json")["payload"])["sets"]
            tasks = data["dev_new"] + data["dev_seen"]
            table[name] = {arm: checked_summary(folder, arm, tasks, plan)
                           for arm in (("warmup",) if name == "start" else ARMS)}
    start = table["start"]["warmup"]["sampled"]["all"]
    scores = [[row[a]["sampled"]["all"] if row[a] else math.nan
               for name, row in table.items() if name != "start"] for a in ARMS]
    index = stats.pick_shared(scores, start)
    rates = plan["tuning"]["rates"]
    return dict(rate=rates[index], rate_index=index, scores=table, edge=index in (0, len(rates)-1),
                plan_sha256=file_hash(PLAN), score_sha256={
                    f"{name}/{a}": checksum(root / name / f"dev-{a}/summary.json") for name in table for a in table[name]})


def recipe_for(plan, ticket, phase):
    recipe = dict(plan["warmup" if phase == "warmup" else "online"])
    if phase != "warmup":
        recipe["lr"] = ticket["rate"]
    if "method" in ticket:
        recipe["dtype"] = plan["platform"]["dtype"]["model"]
        if phase != "warmup" and ticket["method"] == "fast":
            del recipe["micro"]
            recipe["update"] = plan["update_choice"]["fast"]
    return recipe


def run_phase(folder, model, phase):
    import sql_train
    from sql_data import tasks_from
    folder = Path(folder)
    plan, ticket = read(PLAN), read(folder / "ticket.json")
    seed, job = ticket["seed"], ticket["job"]
    check(phase in phases(plan, job), "Unknown phase")
    if job == "final":
        answer_batches(folder, model, phase, plan, ticket)
        return
    path = folder / "tasks.json"
    verify_tasks(path, ticket["payload"], seed, plan)

    def tasks(name):
        return tasks_from(path, name, ticket["payload"])

    if phase == "warmup":
        sql_train.train(folder / phase, phase, model, seed, tasks(phase), recipe_for(plan, ticket, phase), keep_finite=True)
    elif phase.startswith("dev-"):
        arm = folder / phase[4:]
        summary = None
        if not (arm / "nonfinite.json").exists():
            recipe = dict(PROBE["evaluation"], group=plan["tuning"]["samples"])
            if "method" in ticket:
                recipe["dtype"] = plan["platform"]["dtype"]["model"]
            rows = sql_train.evaluate(folder / phase, model, arm / "adapter", tasks("dev_new") + tasks("dev_seen"),
                                      recipe, seed + 10000)
            summary = development(rows)
        (folder / phase).mkdir(exist_ok=True)
        freeze(folder / phase / "summary.json", summary)
    else:
        source = folder.parent / "start" if job.startswith("tune-") else folder
        sql_train.train(folder / phase, phase, model, seed, tasks("online"),
                        recipe_for(plan, ticket, phase), source / "warmup/adapter", keep_finite=True)


def verify_training(folder, ticket, plan):
    """Check the actual saved updates and the two first rollouts before sealing the job."""
    path = folder / "tasks.json"
    verify_tasks(path, ticket["payload"], ticket["seed"], plan)
    data = read(path)["sets"]
    first, shared = [], set()
    for phase in phases(plan, ticket["job"]):
        if phase.startswith("dev-"):
            checked_summary(folder, phase[4:], data["dev_new"] + data["dev_seen"], plan)
            continue
        base = folder / phase
        progress = read(base / "adapter/progress.json")
        settings = read(base / "settings.json")
        recipe = recipe_for(plan, ticket, phase)
        key = "warmup" if phase == "warmup" else "online"
        tasks = data[f"{key}:{ticket['seed']}"][:recipe["updates"] * recipe["batch"]]
        check(settings == progress["settings"] and settings["seed"] == ticket["seed"] and
              settings["phase"] == phase and settings["recipe"] == recipe and
              settings["update"] == update_settings(phase, recipe) and
              settings["order_sha256"] == order_hash([t["id"] for t in tasks]), "Training settings changed")
        check(progress["adapter_sha256"] == checksum(base / "adapter/adapter_model.safetensors"), "Adapter changed")
        steps = read(base / "metrics.json")["steps"]
        check(progress["updates"] == len(steps), "Missing updates")
        if steps:
            state = base / f"state-{len(steps):03}.pt"
            check(checksum(state) == read(state.with_suffix(".sha256")), "Changed optimizer state")
        failed = base / "nonfinite.json"
        if failed.exists():
            check(phase in ARMS and read(failed)["step"] == len(steps)+1, "Invalid divergence record")
        else:
            check(len(steps) == recipe["updates"], "Incomplete training")
        if phase in ARMS:
            source = folder.parent / "start" if ticket["kind"] == "tune" else folder
            check(settings["start_sha256"] == checksum(source / "warmup/adapter/adapter_model.safetensors"),
                  "Wrong start")
            shared.add(task_hash({k: v for k, v in settings.items() if k != "phase"}))
            rows = steps + ([read(failed)] if failed.exists() else [])
            for i, step in enumerate(rows, 1):
                check(step["step"] == i and checksum(base / f"rollout-{i:03}.jsonl") == step["sha256"],
                      "Missing or changed rollout")
            first.append((rows[0]["sha256"], read(base / "first_tokens.json")["sha256"]))
    # Seed, recipe, task order, model and start adapter. The prompts are fixed by the hash of the task file.
    check(len(shared) <= 1, "The arms have different settings or starts")
    if len(set(first)) > 1:
        freeze(folder / "first_rollout.json", moved_rollouts(folder))


def moved_rollouts(folder):
    """Record how the two first rollouts differ. Allowed only if the arms sampled them in other sessions or on other T4s.
    The two arms of a tuning rate always use both T4s. A main pair does so only after a pause."""
    paths = [folder / arm / "placement.json" for arm in ARMS]
    places = [read(p) for p in paths] if all(p.exists() for p in paths) else [None] * 2
    check(None not in places and places[0] != places[1], "Initial samples or rewards differ")
    left, right = [[json.loads(line) for line in (folder / arm / "rollout-001.jsonl").read_text(encoding="utf-8").splitlines()]
                   for arm in ARMS]
    check([(r["id"], len(r["samples"])) for r in left] == [(r["id"], len(r["samples"])) for r in right],
          "First tasks differ")
    pairs = [(a, b) for l, r in zip(left, right) for a, b in zip(l["samples"], r["samples"])]
    return dict(placement=dict(zip(ARMS, places)), answers=len(pairs), different=sum(a["text"] != b["text"] for a, b in pairs))


def seal(folder):
    """Hash results without comparing training outcomes."""
    return {p.relative_to(folder).as_posix(): checksum(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in ("ledger.json", "seal.json") and p.suffix not in (".log", ".tmp")}


def verify_seal(folder, expected):
    check(read(folder / "ledger.json")["attempts"][-1]["state"] == "done", "Unfinished job")
    check(checksum(folder / "seal.json") == expected and seal(folder) == read(folder / "seal.json"),
          "Completed artifacts changed")


def collect(folder, plan, ticket):
    prompts = read(folder / "tasks.json")
    ids = [p["id"] for p in prompts]
    check(len(ids) == len(set(ids)) and ids and checksum(folder / "tasks.json") == ticket["payload"],
          "Invalid final roster or prompts")
    result = {}
    size = PROBE["evaluation"]["sequences"]
    for phase in phases(plan, "final"):
        answers = []
        expected = [f"{i:04}.json" for i in range(0, len(ids), size)]
        check(sorted(p.name for p in (folder / phase).glob("*.json")) == expected, "Missing or extra answer batch")
        for name in expected:
            batch = read(folder / phase / name)
            check(batch["phase"] == phase and batch["prompts"] == ticket["payload"]
                  and batch["sha256"] == task_hash(batch["answers"]), "Changed batch")
            answers.extend(batch["answers"])
        check([a["id"] for a in answers] == ids and all(type(a["ended"]) is bool and isinstance(a["text"], str)
                                                       for a in answers), "Wrong answers or task order")
        result[phase] = answers
    return result


def run_job(stats, root, model, ticket, payload, owner, commit, verify_model, execute=supervise):
    """One claimed attempt. Job directories and cumulative time survive the funding boundary."""
    plan = stats.PLAN
    job, kind = ticket["job"], ticket["kind"]
    folder = root / job
    limits = plan["cost"]["limits"]
    cap = limits["seconds"][kind]
    path = folder / "ledger.json"
    entries = read(path)["attempts"] if path.exists() else []
    lost = ticket["lost"]
    if lost and "start" in lost:
        check(not entries and not any(folder.glob("*")), "Missing ledger conflicts with existing work")
        folder.mkdir(parents=True, exist_ok=True)
        entries = [lost]
        _atomic_json(path, dict(cap=cap, attempts=entries))
    check(len(entries)+1 == ticket["attempt"] and (entries or not folder.exists()), "Ledger and claim disagree")
    if lost and "start" not in lost:
        check(entries[-1]["state"] == "running" and entries[-1]["owner"] == lost["owner"]
              and entries[-1]["beat"] <= lost["beat"], "Lost owner or time changed")
        entries[-1].update(state="lost", beat=lost["beat"])
        _atomic_json(path, dict(cap=cap, attempts=entries))
    check(all(e["state"] in ("failed", "lost") for e in entries), "Attempt already finished or unresolved")
    check(math.isclose(cap - sum(e["beat"]-e["start"] for e in entries), ticket["remaining"]), "Time changed")
    folder.mkdir(parents=True, exist_ok=True)
    # Start charging at submission, including startup, image checks and opening the ledger.
    ledger = Ledger(path, owner, cap, limits["attempts"], commit, clock=lambda: ticket.get("submitted", time.time()))
    ledger.clock = time.time
    state = "failed"
    try:
        ledger.beat()
        verify_model(model, plan["model"]["name"])
        for name, digest in ticket["previous"].items():
            verify_seal(root / name, digest)
        fixed = {k: ticket[k] for k in ("job", "kind", "sources", "seed", "rate", "payload", "previous")}
        if "method" in ticket:
            fixed["method"] = ticket["method"]
        choice_path = root / plan["tuning"]["selection_file"]
        if kind in ("pair", "final"):
            choice = read(choice_path)
            check(choice == selection(stats, root), "Selection changed")
            fixed.update(rate=choice["rate"], selection=task_hash(choice))
        freeze(folder / "ticket.json", fixed)
        tasks = folder / "tasks.json"
        if not tasks.exists():
            temporary = tasks.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(tasks)
        check(checksum(tasks) == fixed["payload"], "Changed payload")
        if kind != "final":
            verify_tasks(tasks, fixed["payload"], fixed["seed"], plan)
        for phase in phases(plan, job):
            ledger.beat()
            command = [sys.executable, "-u", str(HERE / "e13.py"), str(folder), str(model), phase]
            code = execute(command, ledger, folder / "job.log")
            check(not code, f"{job} phase failed. Inspect the private log")
        if kind == "final":
            collect(folder, plan, fixed)
        else:
            verify_training(folder, fixed, plan)
        if job == f"tune-{len(plan['tuning']['rates'])}":
            try:
                freeze(choice_path, selection(stats, root))
            except stats.NoEligibleRate:
                ledger.entries[-1]["no_rate"] = True
                raise
        freeze(folder / "seal.json", seal(folder))
        ledger.beat()
        ledger.entries[-1]["seal"] = checksum(folder / "seal.json")
        state = "done"
    finally:
        ledger.close(state)


def answer_batches(folder, model, phase, plan, ticket):
    import sql_train
    from e12_rollout import _generate, load_adapter
    prompts = read(folder / "tasks.json")
    check(checksum(folder / "tasks.json") == ticket["payload"], "Changed final prompts")
    adapter = folder.parent / phase / "adapter"
    output = folder / phase
    output.mkdir(parents=True, exist_ok=True)
    policy = None
    size, cap = PROBE["evaluation"]["sequences"], plan["online"]["cap"]
    for i in range(0, len(prompts), size):
        batch, path = prompts[i:i+size], output / f"{i:04}.json"
        if path.exists():
            continue
        sql_train.pause_point()
        if policy is None:
            tok, base = sql_train.load_base(model, plan["platform"]["dtype"]["model"] if "method" in ticket else "bfloat16")
            policy = load_adapter(base, adapter).to("cuda").eval()
        ids = [tok.encode(tok.apply_chat_template(t["messages"], tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False), add_special_tokens=False) for t in batch]
        answers = [dict(id=t["id"], text=tok.decode(tokens, skip_special_tokens=True), ended=ended)
                   for t, (tokens, ended) in zip(batch, _generate(policy, tok, ids, cap, None), strict=True)]
        freeze(path, dict(phase=phase, prompts=ticket["payload"], answers=answers, sha256=task_hash(answers)))


if __name__ == "__main__":
    run_phase(*sys.argv[1:])
