"""Check a finished E12 pilot, replay every saved episode, and apply the decision rule in E12_PLAN.md."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from e10_data import check, checksum, order_hash, read
from e12_data import PLAN, plan_hash, source_hashes, tasks_for
from e12_env import replay
from e12_stats import analyze, verdict
from e12_tasks import overlap
from evaluate_gsm8k import _atomic_json


def verify_records(records, tasks, tools):
    """Every saved episode must follow from its model turns alone."""
    check([r["id"] for r in records] == [t["id"] for t in tasks], "Wrong tasks")
    for record, task in zip(records, tasks):
        for sample in record["samples"]:
            saved = {k: v for k, v in sample.items() if k != "tokens"}
            check(replay(saved, task["answer"], tools) == saved, "Replay differs")


def load_eval(folder, adapter_sha, tools):
    settings, summary, tasks = read(folder / "settings.json"), read(folder / "summary.json"), tasks_for("final")
    check(summary["settings_sha256"] == checksum(folder / "settings.json") and settings["plan_sha256"] == plan_hash()
          and settings["adapter_sha256"] == adapter_sha and settings["tools"] == tools
          and settings["order_sha256"] == order_hash([t["id"] for t in tasks]), f"Wrong settings in {folder}")
    rows, seconds = [], 0.0
    for name, sha in sorted(summary["files"].items()):
        check(checksum(folder / name) == sha, f"Changed predictions in {folder}")
        batch = read(folder / name)
        rows += batch["rows"]
        seconds += batch["seconds"]
    verify_records(rows, tasks, tools)
    return rows, seconds


def describe(rows, seconds):
    out = {}
    for band in ("hard", "easy"):
        samples = [r["samples"][0] for r in rows if r["band"] == band]
        good, tokens = sum(s["reward"] for s in samples), sum(s["tokens"] for s in samples)
        invalid = [s for s in samples if s["status"] in ("forged", "repeated_call")
                   or (s["called"] and s["observation"]["type"] == "error")]
        out[band] = dict(tasks=len(samples), success=good / len(samples),
                         call_rate=sum(s["called"] for s in samples) / len(samples),
                         invalid_action_rate=len(invalid) / len(samples),
                         no_answer=sum(s["status"] == "no_answer" for s in samples),
                         capped=sum(s["status"] == "capped" for s in samples), mean_tokens=tokens / len(samples),
                         tokens_per_success=tokens / good if good else None)
    out["unnecessary_call_rate"] = out["easy"]["call_rate"]
    total = sum(r["samples"][0]["reward"] for r in rows)
    out["batched_seconds_per_success"] = seconds / total if total else None
    return out


def by_template(rows, band, templates):
    return [fmean(r["samples"][0]["reward"] for r in rows if r["band"] == band and r["template"] == t)
            for t in templates]


def contrast(new, old, band, templates):
    """new: one row set per seed. old: the matching sets, or one shared reference."""
    old = old if len(old) == len(new) else old * len(new)
    return analyze([[a - b for a, b in zip(by_template(x, band, templates), by_template(y, band, templates))]
                    for x, y in zip(new, old)])


def training(folder, phase, seed, start_sha):
    plan = read(PLAN)
    progress, tasks = read(folder / "adapter/progress.json"), tasks_for("traces" if phase == "traces" else "online", seed)
    settings, steps = progress["settings"], read(folder / "metrics.json")["steps"]
    sha = checksum(folder / "adapter/adapter_model.safetensors")
    check(sha == progress["adapter_sha256"] and settings["start_sha256"] == start_sha and settings["seed"] == seed
          and settings["phase"] == phase and settings["plan_sha256"] == plan_hash()
          and settings["order_sha256"] == order_hash([t["id"] for t in tasks])
          and [s["step"] for s in steps] == list(range(1, progress["updates"] + 1)), f"Wrong training record {folder}")
    if phase != "traces":
        check(len(steps) == plan["grpo"]["updates"], "Wrong number of updates")
    if phase == "online":
        for step in steps:
            path, at = folder / f"rollout-{step['step']:03}.jsonl", (step["step"] - 1) * plan["grpo"]["batch"]
            check(checksum(path) == step["sha256"], "Changed rollout")
            verify_records([json.loads(line) for line in path.read_bytes().splitlines()],
                           tasks[at:at + plan["grpo"]["batch"]], True)
    out = dict(updates=len(steps), seconds=sum(s["seconds"] for s in steps), tokens=sum(s["tokens"] for s in steps),
               gate=progress["gate"], adapter_sha256=sha)
    if phase == "online":
        out.update(mixed_groups=sum(s["mixed"] for s in steps), reward=[round(s["reward"], 4) for s in steps],
                   final_kl=steps[-1]["kl"])
    return sha, out


def report(root):
    plan, status = read(PLAN), read(root / "status.json")
    job = read(root / "job.json")
    check(job["stage"] == "pilot" and job["plan_sha256"] == plan_hash() and job["sources"] == source_hashes(),
          "Plan or code drift")
    seeds = plan["seeds"]
    wanted = ["original-off", "original-on", "sft3000-off", "sft3000-on"]
    wanted += [f"seed-{s}-{arm}" for s in seeds for arm in ("traces", "online", "more")]
    missing = [n for n in wanted if not (root / "eval" / n / "summary.json").exists()]
    check(not missing, f"No verdict until every arm is finished. Missing: {', '.join(missing)}")
    shas, trained = {"original": None, "sft3000": sft_hash()}, {}
    for s in seeds:
        for phase in ("traces", "online", "more"):
            before = None if phase == "traces" else shas[f"seed-{s}-traces"]
            name = f"seed-{s}-{phase}"
            shas[name], trained[name] = training(root / f"seed-{s}" / phase, phase, s, before)
    rows, arms, environments = {}, {}, []
    for name in wanted:
        tools = not name.endswith("-off")
        model = name.rsplit("-", 1)[0] if name.endswith(("-off", "-on")) else name
        rows[name], seconds = load_eval(root / "eval" / name, shas[model], tools)
        arms[name] = describe(rows[name], seconds)
        environments.append(read(root / "eval" / name / "environment.json"))
    check(all(e == environments[0] for e in environments), "Arms ran on different software")
    split = overlap()
    templates, novel = split["templates"]["eval"], split["eval_templates_with_new_structure"]

    def per_seed(arm):
        return [rows[f"seed-{s}-{arm}"] for s in seeds]
    pairs = dict(tool_access=([rows["original-on"]], [rows["original-off"]]),
                 tool_access_sft3000=([rows["sft3000-on"]], [rows["sft3000-off"]]),
                 traces=(per_seed("traces"), [rows["original-on"]]), online=(per_seed("online"), per_seed("traces")),
                 more_traces=(per_seed("more"), per_seed("traces")), online_vs_more=(per_seed("online"), per_seed("more")))
    contrasts = {name: {band: contrast(*pair, band, templates) for band in ("hard", "easy")}
                 for name, pair in pairs.items()}
    contrasts["online"]["hard_new_structure"] = contrast(*pairs["online"], "hard", novel)
    primary = contrasts["online"]["hard"]
    return dict(plan_sha256=plan_hash(), environment=environments[0], verdict=verdict(primary["low"], primary["high"]),
                primary=primary, contrasts=contrasts, arms=arms, training=trained,
                phase_seconds={k: v["seconds"] for k, v in status["jobs"].items()})


def sft_hash():
    """Hash of SFT-3000 from the E10 plan, which the runner verified before training."""
    import e10_data
    return read(e10_data.PLAN)["model"]["sft_files"]["adapter_model.safetensors"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Aggregate JSON without tasks or completions")
    args = parser.parse_args()
    data = report(args.run)
    if args.output:
        check(not args.output.exists(), "Output exists")
        _atomic_json(args.output, data)
    for name, arm in data["arms"].items():
        print(f"{name:16} hard {arm['hard']['success']:6.1%}  easy {arm['easy']['success']:6.1%}  calls "
              f"{arm['hard']['call_rate']:6.1%} hard {arm['easy']['call_rate']:6.1%} easy  "
              f"{arm['hard']['mean_tokens']:.0f} tokens")
    for name, bands in data["contrasts"].items():
        for band, r in bands.items():
            print(f"{name} ({band}): {100 * r['delta']:+.1f} pp, 95% interval {100 * r['low']:+.1f} to {100 * r['high']:+.1f}")
    print("Verdict:", data["verdict"])


if __name__ == "__main__":
    main()
