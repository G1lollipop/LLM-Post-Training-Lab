"""Inference-only feasibility probe for E12. Uses train and dev templates, never the evaluation templates."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch

from e10_data import check, checksum, read
import e12_env
import e12_rollout
from e12_rollout import load_adapter, load_base, rollout
from e12_tasks import generate, set_hash
from evaluate_gsm8k import _atomic_json


PARTS = ("off", "on", "groups", "forced")
OPENING = "<tool_call>\n<function=calculator>\n<parameter=expression>\n"


class ForcedCall(e12_env.Episode):
    """The prompt already opened the call. This estimates a policy that has learned to call."""
    def step(self, text, ended):
        return super().step(text if self.turns else OPENING + text, ended)


@contextmanager
def forced_call():
    def prompt(tok, question, tools):
        return e12_env.prompt_text(tok, question, tools) + OPENING
    with patch.object(e12_rollout, "Episode", ForcedCall), patch.object(e12_rollout, "prompt_text", prompt):
        yield


def rate(rows, test):
    return round(sum(map(test, rows)) / len(rows), 4) if rows else None


def summarize(records, tools):
    """Rates per difficulty band. A valid call is one the calculator answered with a result."""
    out = {}
    for band in ("hard", "easy"):
        groups = [r["samples"] for r in records if r["band"] == band]
        rows = [s for g in groups for s in g]
        if not rows:
            continue
        rewards = [sum(s["reward"] for s in g) for g in groups]
        called = [s for s in rows if s["called"]]
        out[band] = dict(tasks=len(groups), samples=len(rows), success=rate(rows, lambda s: s["reward"]),
                         status=dict(Counter(s["status"] for s in rows)),
                         tokens=round(sum(s["tokens"] for s in rows) / len(rows), 1))
        if tools:
            out[band].update(call_rate=rate(rows, lambda s: s["called"]),
                             valid_call_rate=rate(rows, lambda s: s["called"] and s["observation"]["type"] == "result"),
                             success_when_called=rate(called, lambda s: s["reward"]),
                             errors=dict(Counter(s["observation"]["code"] for s in called
                                                 if s["observation"]["type"] == "error")))
        if len(groups[0]) > 1:
            out[band]["mixed_groups"] = round(sum(0 < r < len(g) for r, g in zip(rewards, groups)) / len(groups), 4)
    return out


def gpu_idle():
    text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    memory, load = map(int, text.splitlines()[0].split(","))
    return memory < 1500 and load < 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."), help="Folder with .models and results/sft/3000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("original", "sft3000"), default=["original", "sft3000"])
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--per-template", type=int, nargs=2, default=(3, 2), metavar=("HARD", "EASY"))
    parser.add_argument("--group-tasks", type=int, default=48)
    parser.add_argument("--cap", type=int, default=256)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--stream", default="probe")
    args = parser.parse_args()
    check(gpu_idle(), "The GPU is in use")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = generate(args.split, dict(hard=args.per_template[0], easy=args.per_template[1]), seed=0, stream=args.stream)
    for name in args.models:
        tok, model = load_base(args.inputs)
        if name == "sft3000":
            model = load_adapter(model, args.inputs / "results/sft/3000")
        model.to("cuda").eval()
        for part in args.parts:
            path = args.output / f"{name}-{part}.json"
            check(not path.exists(), f"{path} exists")
            torch.manual_seed(42)
            torch.cuda.reset_peak_memory_stats()
            grouped = part in ("groups", "forced")
            chosen = [t for t in tasks if t["band"] == "hard"][:args.group_tasks] if grouped else tasks
            width = args.batch // 4 if grouped else args.batch
            records, seconds = [], []
            for at in range(0, len(chosen), width):
                began = time.perf_counter()
                with forced_call() if part == "forced" else nullcontext():
                    records += rollout(model, tok, chosen[at:at + width], tools=part != "off", cap=args.cap,
                                       group=4 if grouped else 1, sample=0.8 if grouped else None)[0]
                seconds.append(round(time.perf_counter() - began, 1))
            result = dict(model=name, part=part, split=args.split, cap=args.cap, tasks_sha256=set_hash(chosen),
                          code={f: checksum(Path(__file__).with_name(f)) for f in ("e12_env.py", "e12_tasks.py", "e12_rollout.py")},
                          seconds=seconds, peak_bytes=torch.cuda.max_memory_allocated(),
                          summary=summarize(records, part != "off"), records=records)
            _atomic_json(path, result)
            print(json.dumps({k: result[k] for k in ("model", "part", "seconds", "summary")}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
