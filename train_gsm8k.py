"""One deterministic pass of completion-only LoRA SFT with nested checkpoints."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from evaluate_gsm8k import (DEFAULT_MODEL, _atomic_json, _prepare_output, _question_hash,
                            load_training_examples, render_prompt, select_dev_holdout)
from fetch_gsm8k import DESTINATION
from gsm8k_metrics import parse_gold

SIZES = (100, 500, 1000, 3000, 7217)
GROUP = 20
LR = 1e-4
SEED = 42


def training_pool(examples):
    excluded = {item["question_sha256"] for item in select_dev_holdout(examples)}
    pool = [r for r in examples if _question_hash(r["question"]) not in excluded]
    return sorted(pool, key=lambda r: _question_hash("sft:42:" + r["question"]))


def target_text(answer):
    parse_gold(answer)
    # Drop GSM8K calculator annotations, retaining the surrounding worked solution.
    return re.sub(r"<<[^<>]*>>", "", answer).strip()


def encode(tokenizer, row):
    prompt = render_prompt(tokenizer, row["question"], "v3")
    source = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(target_text(row["answer"]), add_special_tokens=False)
    return source + target + [tokenizer.eos_token_id], len(source)


def batches(group, budget):
    # Length bucketing stays inside each optimizer update.
    batch = []
    for example in sorted(group, key=lambda x: len(x[0])):
        if batch and (len(batch) + 1) * len(example[0]) > budget:
            yield batch
            batch = []
        batch.append(example)
    if batch:
        yield batch


def collate(batch, pad):
    import torch
    width = max(len(ids) for ids, _ in batch)
    inputs = torch.full((len(batch), width), pad, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    mask = torch.zeros_like(inputs)
    for i, (ids, start) in enumerate(batch):
        inputs[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = 1
        labels[i, start:len(ids)] = inputs[i, start:len(ids)]
    return inputs, mask, labels


def completion_loss(hidden, labels, head, denominator, chunk=256):
    """Project only positions predicting assistant tokens. Recompute logits on backward."""
    import torch
    from torch.utils.checkpoint import checkpoint
    shifted = labels[:, 1:]
    active = shifted != -100
    features = hidden[:, :-1][active]
    targets = shifted[active]

    def summed_ce(x, y):
        return torch.nn.functional.cross_entropy(head(x).float(), y, reduction="sum")

    return sum(checkpoint(summed_ce, x, y, use_reentrant=False)
               for x, y in zip(features.split(chunk), targets.split(chunk))) / denominator


def train(args):
    import torch
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    _prepare_output(args.output)
    examples, digest = load_training_examples(DESTINATION)
    pool = training_pool(examples)
    hashes = [_question_hash(r["question"]) for r in pool]
    if len(set(hashes)) != 7217 or len(pool) != 7217:
        raise ValueError("Unexpected training split")
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL, local_files_only=True, dtype=torch.bfloat16,
        use_kernels=False, attn_implementation="sdpa")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                           target_modules="all-linear", lora_dropout=0.0))
    model.to("cuda").train()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in n for n,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Expected only trainable LoRA parameters")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    config = dict(seed=SEED, model=DEFAULT_MODEL, dataset_sha256=digest,
                  prompt_version="v3", thinking=False, group_size=GROUP, lr=LR,
                  padded_token_budget=args.budget, trainable=sum(p.numel() for p in params),
                  torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                  ordered_question_hashes=hashes[:args.until])
    _atomic_json(args.output / "training.json", config)
    print(f"Training {args.until} rows, {config['trainable']} trainable parameters", flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    seen_tokens = 0
    for offset in range(0, args.until, GROUP):
        group = [encode(tok, row) for row in pool[offset:min(args.until, offset + GROUP)]]
        count = sum(len(ids) - start_at for ids, start_at in group)
        seen_tokens += count
        optimizer.zero_grad(set_to_none=True)
        group_loss = 0.0
        for batch in batches(group, args.budget):
            x, mask, labels = (t.cuda() for t in collate(batch, tok.pad_token_id))
            hidden = base.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
            loss = completion_loss(hidden, labels, base.lm_head, count)
            loss.backward()
            group_loss += loss.detach().item()
            del x, mask, labels, hidden, loss
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        if not norm:
            raise RuntimeError("Zero gradient")
        optimizer.step()
        torch.cuda.synchronize()
        total = offset + len(group)
        stats = dict(examples=total, step=offset // GROUP + 1, loss=group_loss, grad_norm=norm,
                     target_tokens=seen_tokens, elapsed_s=time.perf_counter()-start,
                     peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved())
        with (args.output / "steps.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(stats, allow_nan=False), file=f)
        if total <= 100 or total % 500 == 0 or total == args.until:
            print(stats, flush=True)
        if total in SIZES:
            folder = args.output / str(total)
            model.save_pretrained(folder, save_embedding_layers=False)
            with (folder / "adapter_model.safetensors").open("rb") as f:
                stats["adapter_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            _atomic_json(folder / "progress.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/sft"))
    parser.add_argument("--until", type=int, choices=SIZES, default=100)
    parser.add_argument("--budget", type=int, default=4608)
    train(parser.parse_args())
