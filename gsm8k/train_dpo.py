"""One-pass sigmoid DPO with cached SFT-3000 reference log probabilities."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import _atomic_json, _prepare_output, _question_hash, render_prompt
from gsm8k_metrics import parse_gold, parse_prediction
from preference_data import (CAP, COUNT, GROUP, ROOT, checksum, choose, load_policy, source)
from train_gsm8k import collate

BETA = 0.1
LR = 1e-5
PAIRS_PER_STEP = 4


def read_pairs(folder, tok):
    rows, sha, digest = source()
    settings = json.loads((folder / "settings.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    if settings["sft_sha256"] != sha or settings["dataset_sha256"] != digest:
        raise ValueError("Sampling model or dataset mismatch")
    if settings["prompt"] != "v3" or settings["thinking"]:
        raise ValueError("Sampling prompt mismatch")
    files = sorted(folder.glob("batch-*.jsonl"))
    if {p.name: checksum(p) for p in files} != summary["files"]:
        raise ValueError("Sample checksums differ")
    records = [json.loads(line) for p in files for line in p.read_bytes().splitlines()]
    if len(records) != COUNT:
        raise ValueError("Incomplete sampling run")
    pairs, selected = [], []
    counts = Counter()
    quality = Counter()
    lengths = []
    for row, rec in zip(rows, records):
        candidates = rec["candidates"]
        if rec["question_sha256"] != _question_hash(row["question"]) or len(candidates) != GROUP:
            raise ValueError("Sampling order or group size mismatch")
        gold = parse_gold(row["answer"])
        for c in candidates:
            ids = c["ids"]
            if (not ids or len(ids) > CAP or tok.eos_token_id in ids[:-1]
                    or c["eos"] != (ids[-1] == tok.eos_token_id)
                    or (not c["eos"] and len(ids) != CAP)
                    or tok.decode(ids, skip_special_tokens=True).strip() != c["text"]):
                raise ValueError("Candidate token or termination mismatch")
            value = parse_prediction(c["text"])
            if not c["eos"]:
                quality["capped"] += 1
            elif value is None:
                quality["invalid"] += 1
            else:
                quality["correct" if value == gold else "wrong"] += 1
        category, pair = choose(candidates, gold)
        if category != rec["category"] or pair != rec["pair"]:
            raise ValueError("Pair selection mismatch")
        counts[category] += 1
        if pair is None:
            continue
        prompt = tok.encode(render_prompt(tok, row["question"], "v3"), add_special_tokens=False)
        pairs.append([(prompt + candidates[i]["ids"], len(prompt)) for i in pair])
        selected.append(rec["question_sha256"])
        lengths.append([len(candidates[i]["ids"]) for i in pair])
    if not pairs or counts != summary["categories"]:
        raise ValueError("Empty or inconsistent preference set")
    stats = dict(settings=settings, categories=dict(counts), quality=dict(quality),
                 chosen_mean_tokens=sum(a for a, b in lengths) / len(pairs),
                 rejected_mean_tokens=sum(b for a, b in lengths) / len(pairs),
                 mean_absolute_gap=sum(abs(a-b) for a, b in lengths) / len(pairs),
                 chosen_longer=sum(a > b for a, b in lengths),
                 chosen_shorter=sum(a < b for a, b in lengths),
                 sample_summary_sha256=checksum(folder / "summary.json"))
    return pairs, selected, stats


def sequence_logps(hidden, labels, head, chunk=256):
    """Sum next-token log probabilities over each completion including EOS."""
    y = labels[:, 1:]
    keep = y != -100
    x = hidden[:, :-1][keep]
    targets = y[keep]

    def logps(features, ids):
        return -F.cross_entropy(head(features).float(), ids, reduction="none")

    parts = [checkpoint(logps, a, b, use_reentrant=False) if torch.is_grad_enabled()
             else logps(a, b) for a, b in zip(x.split(chunk), targets.split(chunk))]
    return torch.stack([t.sum() for t in torch.cat(parts).split(keep.sum(1).tolist())])


def objective(policy, reference, beta=BETA):
    ratio = policy - reference.detach()
    margin = beta * (ratio[:, 0] - ratio[:, 1])
    return -F.logsigmoid(margin).mean(), margin


def train(samples, output):
    _prepare_output(output)
    tok, model = load_policy(trainable=True)
    pairs, selected, stats = read_pairs(samples, tok)
    print(stats, flush=True)
    base = model.get_base_model()
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in n for n,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Expected trainable LoRA weights only")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    groups = [pairs[i:i+PAIRS_PER_STEP] for i in range(0, len(pairs), PAIRS_PER_STEP)]

    def forward(group):
        batch = [example for pair in group for example in pair]
        x, mask, labels = (t.cuda() for t in collate(batch, tok.pad_token_id))
        hidden = base.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        return sequence_logps(hidden, labels, base.lm_head).view(-1, 2)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # Load the trainable SFT adapter once. Cache every reference score before any update.
    with torch.no_grad():
        reference = [forward(group).detach() for group in groups]
    _atomic_json(output / "reference.json", dict(question_hashes=selected,
                 logps=torch.cat(reference).tolist(), sft_sha256=stats["settings"]["sft_sha256"]))
    model.train()
    steps = []
    for i, (group, ref) in enumerate(zip(groups, reference), 1):
        optimizer.zero_grad(set_to_none=True)
        scores = forward(group)
        if i == 1:
            torch.testing.assert_close(scores.detach(), ref, rtol=0, atol=1e-4)
        loss, margin = objective(scores, ref)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        if norm == 0:
            raise RuntimeError("Zero gradient")
        optimizer.step()
        steps.append(dict(step=i, pairs=len(group), loss=loss.item(),
                          margin=margin.mean().item(), grad_norm=norm))
        print(steps[-1], flush=True)
    model.eval()
    with torch.no_grad():
        after = torch.cat([forward(group) for group in groups])
        final_loss, margins = objective(after, torch.cat(reference))
    if not torch.isfinite(final_loss):
        raise RuntimeError("Non-finite final loss")
    model.save_pretrained(output, save_embedding_layers=False)
    progress = dict(method="dpo", examples=len(pairs), beta=BETA, lr=LR,
                    pairs_per_step=PAIRS_PER_STEP, sampling=stats, steps=steps,
                    final_train_loss=final_loss.item(), positive_margins=(margins>0).sum().item(),
                    mean_margin=margins.mean().item(), elapsed_s=time.perf_counter()-start,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    adapter_sha256=checksum(output / "adapter_model.safetensors"))
    _atomic_json(output / "progress.json", progress)
    print("DPO complete", len(pairs), final_loss.item(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=ROOT / "samples")
    parser.add_argument("--output", type=Path, default=ROOT / "adapter")
    args = parser.parse_args()
    train(args.samples, args.output)
