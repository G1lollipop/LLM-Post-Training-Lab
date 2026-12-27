"""One resumable segment of an E10 training run. The update code is the unchanged E8 worker."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from e10_data import SELECTION_SEED, check, checksum, environment, freeze, load, order_hash, plan_hash
from evaluate_gsm8k import _atomic_json, _atomic_jsonl, _question_hash, render_prompt
from night_worker import restore, save_state, update
from preference_data import BATCH, CAP, GROUP, SFT, load_policy
from train_grpo import LR, MICRO, TEMP, advantages, rollout


def settings(training_seed, order):
    """Recipe in the vocabulary of the E8 record in night_results.json, plus the split seeds."""
    return dict(seed=training_seed, selection_seed=SELECTION_SEED, group=GROUP, batch=BATCH, cap=CAP,
                temperature=TEMP, top_p=1, top_k=0, lr=LR, prompt="v3", thinking=False, rank=8,
                sft_sha256=checksum(SFT / "adapter_model.safetensors"), optimizer="AdamW wd=0 clip=1",
                beta=0.0, micro=MICRO, order_sha256=order_hash(order), plan_sha256=plan_hash())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prune(folder, step, keep):
    """Keep the last two restart points and every milestone."""
    for path in folder.glob("state-*.pt"):
        number = int(path.stem.split("-")[1])
        if number < step - 1 and number not in keep:
            path.unlink()


def train(folder, training_seed, until, rows, milestones=(8, 16, 32, 64)):
    """Train from the last saved step to `until`, then export the adapter."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    order = [_question_hash(r["question"]) for r in rows]
    recipe = settings(training_seed, order)
    freeze(folder / "settings.json", recipe)
    freeze(folder / "environment.json", environment())
    cuda = torch.cuda.is_available()
    check(not cuda or torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 required")
    tok, model = load_policy(trainable=True)
    model.load_adapter(str(SFT), adapter_name="reference", is_trainable=False, local_files_only=True)
    model.set_adapter("default")
    model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    check(all(".default." in n and "lora_" in n for n in names), "Reference not frozen")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    config = dict(settings=recipe, names=names)
    # load_policy seeds Torch with 42. Every random draw in training comes after this line.
    seed_everything(training_seed)
    steps = []
    states = sorted(folder.glob("state-*.pt"))
    if states:
        steps = restore(states[-1], config, params, opt)
    check(len(steps) <= until and until * BATCH <= len(rows), "Invalid training target")
    for index in range(len(steps), until):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        batch = rows[index * BATCH:(index + 1) * BATCH]
        records, examples = rollout(model, tok, batch)
        for record, row in zip(records, batch, strict=True):
            record["prompt_sha256"] = _question_hash(render_prompt(tok, row["question"], "v3"))
        sampled = time.time()
        path = folder / f"rollout-{index + 1:03}.jsonl"
        _atomic_jsonl(path, records)
        rewards = torch.tensor([[s["reward"] for s in r["samples"]] for r in records], dtype=torch.float)
        stats = update(model, opt, params, examples, advantages(rewards).flatten(),
                       tok.pad_token_id, 0., MICRO)
        check(index or abs(stats["kl"]) <= 1e-5, "Initial KL mismatch")
        if cuda:
            torch.cuda.synchronize()
        sums = rewards.sum(1)
        stats.update(step=index + 1, tokens=sum(len(ids) - s for ids, s in examples),
                     reward=rewards.mean().item(), mixed=int(((sums > 0) & (sums < GROUP)).sum()),
                     capped=sum(s["status"] == "capped" for r in records for s in r["samples"]),
                     rollout_s=sampled - start, seconds=time.time() - start, sha256=checksum(path),
                     peak=torch.cuda.max_memory_allocated() if cuda else 0,
                     reserved=torch.cuda.max_memory_reserved() if cuda else 0)
        steps.append(stats)
        save_state(folder / f"state-{index + 1:03}.pt", config, steps, params, opt)
        prune(folder, index + 1, milestones)
        _atomic_json(folder / "metrics.json", dict(steps=steps))
        print(json.dumps({k: stats[k] for k in ("step", "tokens", "mixed", "seconds")}), flush=True)
    adapter = folder / f"step-{until}"
    model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
    _atomic_json(adapter / "progress.json", dict(method="grpo", examples=until * BATCH, settings=recipe,
                 steps=steps, adapter_sha256=checksum(adapter / "adapter_model.safetensors")))
    return adapter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--dataset", type=Path, default=Path(".data/gsm8k/train.jsonl"))
    args = parser.parse_args()
    train(args.output, args.training_seed, args.until, load(args.dataset)["train"])
