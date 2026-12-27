"""One E14 run in its own process: supervised training, then greedy answers for the held-out structures.

Started only by e14_run.py. It saves after every update and answer batch, so a repeated run loses at most one of them.
"""
import argparse
import json
import os
from pathlib import Path
import threading
import time
import traceback

import psutil
import torch

import e14_design as design
from e10_data import check, checksum, environment, freeze, order_hash, read
from e10_train import prune, seed_everything
from e12_train import trace_update
from evaluate_gsm8k import _atomic_json
from night_worker import restore, save_state
from sql_score import score
from sql_train import demonstration, load_policy, peak, sample, step_seed

STOPPED, HOPELESS = 75, 76


class Stop:
    """True after a stop file, a stop request of the runner, or the death of the runner. Then a clean stop has
    `grace` seconds, and after that the process ends itself, which always frees the GPU. Finished work is on disk."""
    def __init__(self, root, parent, grace, leave=os._exit):
        self.files, self.parent = [Path(root) / n for n in ("STOP", "stop.request")], psutil.Process(parent)
        self.grace, self.leave, self.event = grace, leave, threading.Event()
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        while self.parent.is_running() and not any(f.exists() for f in self.files):
            time.sleep(1)
        self.event.set()
        time.sleep(self.grace)
        self.leave(STOPPED)

    def __call__(self):
        if self.event.is_set():
            raise SystemExit(STOPPED)


def execute(folder, run, data, model_path, job_sha256, pause=lambda: None):
    """Train and answer. Repeating the call resumes it. A finished run is left alone."""
    folder, plan = Path(folder), read(design.PLAN)
    if (folder / "done.json").exists():
        return
    recipe, evaluation = plan["training"], plan["evaluation"]
    tasks, size, last = design.training_tasks(run, data), recipe["batch"], recipe["updates"]
    check(last * size == len(tasks), "The updates must use every example once")
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(run=run, recipe=recipe, order_sha256=order_hash([t["id"] for t in tasks]), job_sha256=job_sha256)
    freeze(folder / "settings.json", config)
    freeze(folder / "environment.json", environment())
    pause()
    seed_everything(run["seed"])            # The three arms of a fold and replicate start from the same random LoRA.
    tok, model, names, params = load_policy(model_path, None, plan["model"]["dtype"])
    optimizer = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.)
    state, states = dict(config, names=names), sorted(folder.glob("state-*.pt"))
    steps = restore(states[-1], state, params, optimizer) if states else []
    while len(steps) < last:
        pause()
        done, began = len(steps), time.perf_counter()
        seed_everything(step_seed(run["seed"], done + 1))
        batch = [demonstration(tok, t) for t in tasks[done * size:(done + 1) * size]]
        stats = trace_update(model, optimizer, params, batch, tok.pad_token_id, recipe["micro"])
        steps.append(dict(stats, step=done + 1, seconds=time.perf_counter() - began, **peak()))
        save_state(folder / f"state-{done + 1:03}.pt", state, steps, params, optimizer)
        prune(folder, done + 1, ())
        print(json.dumps({k: steps[-1][k] for k in ("step", "seconds", "reserved")}), flush=True)
    _atomic_json(folder / "metrics.json", dict(steps=steps))
    adapter = folder / "adapter"
    model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
    held_out, answers = design.evaluation_tasks(run, data), {}
    check(not {t["structure"] for t in held_out} & {t["structure"] for t in tasks}, "A held-out structure in training")
    for number, at in enumerate(range(0, len(held_out), evaluation["batch"]), 1):
        path = folder / f"answers-{number:03}.json"
        if not path.exists():
            pause()
            began, batch = time.perf_counter(), held_out[at:at + evaluation["batch"]]
            _atomic_json(path, dict(records=answer(model, tok, batch, evaluation["cap"]), seconds=time.perf_counter() - began))
            print(json.dumps(dict(answers=number, seconds=read(path)["seconds"])), flush=True)
        answers[path.name] = checksum(path)
    _atomic_json(folder / "done.json", dict(run=run, job_sha256=job_sha256, answers=answers, updates=len(steps),
                                            adapter_sha256=checksum(adapter / "adapter_model.safetensors")))
    for path in folder.glob("state-*.pt"):  # Restart points of this finished run. The adapter stays.
        path.unlink()


def hopeless(error):
    """True for a failure of the training itself. It has fixed seeds, so another attempt would fail in the same way."""
    text = str(error)
    return isinstance(error, (ValueError, RuntimeError)) and (
        text in ("Nonfinite loss", "Nonfinite weights", "Zero gradient") or "is non-finite" in text)


def guarded(folder, work):
    """Run `work`. A hopeless failure is written down, and the exit code tells the runner not to try again."""
    try:
        work()
    except Exception as error:
        if not hopeless(error):
            raise
        traceback.print_exc()
        _atomic_json(Path(folder) / "failed.json", dict(error=str(error)))
        raise SystemExit(HOPELESS) from error


def answer(model, tok, tasks, cap):
    """One greedy answer per task. Correct means the right result on all 8 databases. A capped answer scores 0."""
    answers, _ = sample(model, tok, tasks, group=1, cap=cap, temperature=None)
    ended = [i for i, a in enumerate(answers) if a["ended"]]
    results = dict(zip(ended, score([tasks[i] for i in ended], [answers[i]["text"] for i in ended], hidden=True), strict=True))
    return [dict(id=t["id"], structure=t["structure"], **a, **results.get(i, dict(score=0, status="capped")))
            for i, (t, a) in enumerate(zip(tasks, answers, strict=True))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--parent", type=int, required=True)
    args = parser.parse_args()
    plan = read(design.PLAN)
    stop = Stop(args.root, args.parent, plan["limits"]["stop_seconds"] - 10)
    torch.set_num_threads(plan["limits"]["cpu_cores"])
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
          and plan["limits"]["gpu"] in torch.cuda.get_device_name(), "E14 runs only on the local RTX 5060 Laptop GPU")
    chosen = design.runs()[args.run]
    folder = args.root / design.run_name(chosen)
    guarded(folder, lambda: execute(folder, chosen, design.load(args.tasks), args.inputs / plan["model"]["path"],
                                    checksum(args.root / "job.json"), stop))
