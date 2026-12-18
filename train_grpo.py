"""Single-update, on-policy GRPO from the SFT-3000 LoRA checkpoint."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from evaluate_gsm8k import _atomic_json, _atomic_jsonl, _prepare_output, _question_hash, render_prompt
from gsm8k_metrics import parse_gold, parse_prediction
from preference_data import BATCH, CAP, COUNT, GROUP, SEED, SFT, checksum, load_policy, source
from train_gsm8k import collate

ROOT = Path("results/grpo")
LR = 1e-5
TEMP = 0.8
MICRO = 8


def outcome(text, ended, gold):
    if not ended:
        return "capped"
    value = parse_prediction(text)
    if value is None:
        return "invalid"
    return "correct" if value == gold else "wrong"


def advantages(rewards):
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    return centered / (rewards.std(dim=1, keepdim=True) + 1e-4)


def surrogate(logps, lengths, adv):
    # One update per fresh batch: the behavior policy is the current policy.
    ratio = (logps - logps.detach()).exp()
    terms = torch.minimum(ratio * adv.repeat_interleave(lengths),
                          ratio.clamp(0.8, 1.2) * adv.repeat_interleave(lengths))
    return -sum(part.mean() for part in terms.split(lengths.tolist())) / len(adv)


def token_stats(hidden, ref_hidden, labels, head, chunk=64):
    """Return differentiable action logps and detached distribution diagnostics."""
    targets = labels[:, 1:]
    mask = targets != -100
    x = hidden[:, :-1][mask]
    ref = ref_hidden[:, :-1][mask]
    y = targets[mask]

    def action(h, t):
        return -F.cross_entropy(head(h).float() / TEMP, t, reduction="none")

    logps = []
    entropy = kl = 0.0
    for h, r, t in zip(x.split(chunk), ref.split(chunk), y.split(chunk)):
        logps.append(checkpoint(action, h, t, use_reentrant=False))
        with torch.no_grad():
            lp = F.log_softmax(head(h).float() / TEMP, -1)
            lr = F.log_softmax(head(r).float() / TEMP, -1)
            prob = lp.exp()
            entropy = entropy - (prob * lp).sum()
            kl = kl + (prob * (lp - lr)).sum()
    return torch.cat(logps), mask.sum(1), entropy.item(), kl.item()


@torch.no_grad()
def rollout(model, tok, batch, *, group_size=GROUP):
    model.eval()
    prompts = [render_prompt(tok, r["question"], "v3") for r in batch]
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    generated = model.generate(**inputs, do_sample=True, temperature=TEMP, top_p=1.0, top_k=0,
                               num_return_sequences=group_size, max_new_tokens=CAP, use_cache=True,
                               eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    ids = generated[:, inputs.input_ids.shape[1]:].tolist()
    records, examples = [], []
    for i, row in enumerate(batch):
        prefix = tok.encode(prompts[i], add_special_tokens=False)
        gold = parse_gold(row["answer"])
        samples = []
        for tokens in ids[i*group_size:(i+1)*group_size]:
            ended = tok.eos_token_id in tokens
            if ended:
                tokens = tokens[:tokens.index(tok.eos_token_id)+1]
            text = tok.decode(tokens, skip_special_tokens=True).strip()
            status = outcome(text, ended, gold)
            samples.append(dict(ids=tokens, text=text, status=status, reward=int(status == "correct")))
            examples.append((prefix + tokens, len(prefix)))
        records.append(dict(question_sha256=_question_hash(row["question"]), samples=samples))
    return records, examples


def update(model, optimizer, params, examples, adv, pad):
    base = model.get_base_model()
    chunks = [collate(examples[i:i+MICRO], pad) for i in range(0, len(examples), MICRO)]
    model.set_adapter("reference", inference_mode=True)
    with torch.no_grad():
        refs = [base.model(input_ids=x.cuda(), attention_mask=m.cuda(), use_cache=False).last_hidden_state
                for x, m, _ in chunks]
    model.set_adapter("default")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    entropy = kl = tokens = 0
    for i, ((x, mask, labels), ref) in enumerate(zip(chunks, refs)):
        hidden = base.model(input_ids=x.cuda(), attention_mask=mask.cuda(), use_cache=False).last_hidden_state
        logps, lengths, h, k = token_stats(hidden, ref, labels.cuda(), base.lm_head)
        a = adv[i*MICRO:i*MICRO+len(x)].cuda()
        loss = surrogate(logps, lengths, a) * len(x) / len(examples)
        loss.backward()
        entropy += h
        kl += k
        tokens += len(logps)
        del hidden, logps, loss
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if adv.any():
        if norm == 0:
            raise RuntimeError("Unexpected zero gradient on a mixed batch")
        optimizer.step()
    return dict(grad_norm=norm, tokens=tokens, entropy=entropy/tokens, kl=kl/tokens)


def train(root, *, indices=None):
    rows, sft_sha, digest = source()
    if indices is not None:
        if (not indices or len(indices) % BATCH or len(set(indices)) != len(indices)
                or any(i < 0 or i >= COUNT for i in indices)):
            raise ValueError("Expected complete batches of distinct training indices")
        rows = [rows[i] for i in indices]
    _prepare_output(root)
    tok, model = load_policy(trainable=True)
    model.load_adapter(str(SFT), adapter_name="reference", is_trainable=False, local_files_only=True)
    model.set_adapter("default")
    model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(".default." not in n or "lora_" not in n
                         for n,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Unexpected trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    settings = dict(seed=SEED, sft_sha256=sft_sha, dataset_sha256=digest, group_size=GROUP,
                    prompts_per_step=BATCH, max_new_tokens=CAP, temperature=TEMP, top_p=1.0,
                    top_k=0, beta=0.0, lr=LR, prompt_version="v3", thinking=False,
                    microbatch=MICRO, trainable=sum(p.numel() for p in params))
    _atomic_json(root / "settings.json", settings)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps = []
    for offset in range(0, len(rows), BATCH):
        t0 = time.perf_counter()
        records, examples = rollout(model, tok, rows[offset:offset+BATCH])
        path = root / f"rollout-{offset:03d}.jsonl"
        _atomic_jsonl(path, records)
        rewards = torch.tensor([[c["reward"] for c in r["samples"]] for r in records], dtype=torch.float)
        adv = advantages(rewards)
        t1 = time.perf_counter()
        stats = update(model, optimizer, params, examples, adv.flatten(), tok.pad_token_id)
        torch.cuda.synchronize()
        if offset == 0 and abs(stats["kl"]) > 1e-5:
            raise RuntimeError("Initial reference and policy differ")
        stats.update(step=len(steps)+1, reward=rewards.mean().item(),
                     zero_groups=int((adv.abs().sum(1)==0).sum()), rollout_s=t1-t0,
                     update_s=time.perf_counter()-t1, rollout_sha256=checksum(path))
        steps.append(stats)
        _atomic_json(root / "metrics.json", {"steps": steps})
        print(stats, flush=True)
    folder = root / "adapter"
    model.save_pretrained(folder, selected_adapters=["default"], save_embedding_layers=False)
    progress = dict(method="grpo", examples=len(rows), settings=settings, steps=steps,
                    elapsed_s=time.perf_counter()-start, peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                    adapter_sha256=checksum(folder / "adapter_model.safetensors"))
    _atomic_json(folder / "progress.json", progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    train(parser.parse_args().output)
