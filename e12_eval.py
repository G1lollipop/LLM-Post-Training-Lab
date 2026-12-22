"""Resumable greedy E12 evaluation. Prints speed only, so scores stay unread until the report."""
import argparse
import json
from pathlib import Path
import time

import torch

from e10_data import freeze, order_hash, read
from e10_train import seed_everything
from e12_data import PLAN, checksum, check, environment, pause_if_needed, plan_hash, tasks_for
from e12_rollout import load_adapter, load_base, rollout
from evaluate_gsm8k import _atomic_json


def evaluate(output, adapter, *, tools, inputs=".", tasks="final"):
    """`adapter` is a folder, or None for the original model."""
    output, plan = Path(output), read(PLAN)
    if (output / "summary.json").exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    rows, size = tasks_for(tasks), plan["evaluation"]["batch"]
    sha = checksum(Path(adapter) / "adapter_model.safetensors") if adapter else None
    freeze(output / "settings.json", dict(tasks=tasks, order_sha256=order_hash([t["id"] for t in rows]), tools=tools,
                                          adapter_sha256=sha, cap=plan["cap"], batch=size, plan_sha256=plan_hash()))
    freeze(output / "environment.json", environment())
    seed_everything(0)
    tok, model = load_base(inputs)
    if adapter:
        model = load_adapter(model, adapter)
    model.to("cuda").eval()
    files = {}
    for at in range(0, len(rows), size):
        path = output / f"batch-{at // size + 1:03}.json"
        if not path.exists():
            pause_if_needed()
            began = time.perf_counter()
            records, _ = rollout(model, tok, rows[at:at + size], tools=tools, cap=plan["cap"])
            _atomic_json(path, dict(seconds=time.perf_counter() - began, rows=records))
        check([r["id"] for r in read(path)["rows"]] == [t["id"] for t in rows[at:at + size]], "Batch order mismatch")
        files[path.name] = checksum(path)
        print(json.dumps(dict(batch=len(files), seconds=round(read(path)["seconds"], 1))), flush=True)
    _atomic_json(output / "summary.json", dict(files=files, settings_sha256=checksum(output / "settings.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="Leave out for the original model")
    parser.add_argument("--tools", choices=("on", "off"), required=True)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument("--tasks", choices=("final", "gate_calls"), default="final")
    args = parser.parse_args()
    evaluate(args.output, args.adapter, tools=args.tools == "on", inputs=args.inputs, tasks=args.tasks)
