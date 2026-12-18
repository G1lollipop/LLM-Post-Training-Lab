"""One local E7 probe or one resumable E8/E9 segment."""
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from evaluate_gsm8k import (_atomic_json, _atomic_jsonl, _question_hash, DEFAULT_MODEL,
                            load_training_examples, render_prompt, select_dev_holdout)
from fetch_gsm8k import DESTINATION
from preference_data import BATCH, CAP, GROUP, SEED, SFT, checksum, load_policy
from train_grpo import LR, TEMP, advantages, rollout, surrogate, token_stats
from train_gsm8k import collate, training_pool, SIZES


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    rows, digest = load_training_examples(DESTINATION)
    dev = select_dev_holdout(rows)
    pool = training_pool(rows)
    order = [_question_hash(r["question"]) for r in pool]
    ids = [r["question_sha256"] for r in dev]
    old = read(SFT.parent / "training.json")
    baseline = read(Path("results/gsm8k-v3/manifest.json"))
    evidence = read(Path("sft_results.json"))
    check(ids == baseline["selection"]["question_hashes"] and len(set(ids + order)) == 7473
          and order == old["ordered_question_hashes"] and len(order) == 7217
          and digest == old["dataset_sha256"] == evidence["training"]["dataset_sha256"]
          == baseline["dataset"]["sha256"], "Partition mismatch")
    for name, sha in evidence["base_weights"].items():
        check(checksum(Path(DEFAULT_MODEL) / name) == sha, "Base mismatch")
    adapters = {}
    for n, record in zip(SIZES, evidence["checkpoints"], strict=True):
        folder = SFT.parent / str(n)
        sha = checksum(folder / "adapter_model.safetensors")
        check(record["examples"] == n and record["adapter_sha256"] == sha
              == read(folder / "progress.json")["adapter_sha256"]
              and read(folder / "adapter_config.json")["r"] == 8, "Adapter mismatch")
        adapters[str(n)] = [sha, checksum(folder / "adapter_config.json")]
    selection = random.Random(SEED).sample(pool[3128:], 1024)
    manifest = dict(train=[_question_hash(r["question"]) for r in selection], dev=ids,
                    dataset=digest, base=evidence["base_weights"], adapters=adapters,
                    seed=SEED, group=GROUP, batch=BATCH, cap=CAP, temperature=TEMP,
                    top_p=1, top_k=0, lr=LR, prompt="v3", thinking=False, rank=8,
                    sft_sha256=adapters["3000"][0], optimizer="AdamW wd=0 clip=1")
    return manifest, dev, selection


def save_state(path, config, steps, parameters, optimizer):
    tmp = path.with_suffix(".tmp")
    state = dict(config=config, steps=steps, cursor=len(steps)*BATCH,
                 weights=[p.detach().cpu() for p in parameters], optimizer=optimizer.state_dict(),
                 python=random.getstate(), numpy=np.random.get_state(),
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def restore(path, config, parameters, optimizer):
    # Only load locally created, trusted optimizer snapshots.
    s = torch.load(path, map_location="cpu", weights_only=False)
    check(s["config"] == config and s["cursor"] == len(s["steps"])*BATCH
          and path.stem == f'state-{len(s["steps"]):03}', "Incompatible checkpoint")
    with torch.no_grad():
        for p, w in zip(parameters, s["weights"], strict=True):
            p.copy_(w)
    optimizer.load_state_dict(s["optimizer"])
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["cpu"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"])
    return s["steps"]


def forward_kl(hidden, reference, head):
    lp = (head(hidden).float()/TEMP).log_softmax(-1)
    with torch.no_grad():
        lr = (head(reference).float()/TEMP).log_softmax(-1)
    return (lp.exp() * (lp - lr)).sum()


def penalty(hidden, reference, labels, head):
    mask = labels[:, 1:] != -100
    x, y = (h[:, :-1][mask] for h in (hidden, reference))
    return sum(checkpoint(forward_kl, a, b, head, use_reentrant=False)
               for a, b in zip(x.split(64), y.split(64)))


def update(model, opt, params, examples, adv, pad, beta, micro):
    base = model.get_base_model()
    chunks = [collate(examples[i:i+micro], pad) for i in range(0, len(examples), micro)]
    total = sum(len(ids)-start for ids, start in examples)
    model.set_adapter("reference", inference_mode=True)
    with torch.no_grad():
        refs = [base.model(input_ids=x.cuda(), attention_mask=m.cuda(), use_cache=False).last_hidden_state
                for x, m, _ in chunks]
    model.set_adapter("default")
    model.train()
    check([id(p) for p in params] == [id(p) for p in model.parameters() if p.requires_grad],
          "Trainable set changed")
    opt.zero_grad(set_to_none=True)
    entropy = kl = tokens = 0
    for i, ((x, m, labels), ref) in enumerate(zip(chunks, refs)):
        hidden = base.model(input_ids=x.cuda(), attention_mask=m.cuda(), use_cache=False).last_hidden_state
        labels = labels.cuda()
        logps, lengths, h, k = token_stats(hidden, ref, labels, base.lm_head)
        a = adv[i*micro:i*micro+len(x)].cuda()
        loss = surrogate(logps, lengths, a) * len(x) / len(examples)
        if beta:
            loss = loss + beta * penalty(hidden, ref, labels, base.lm_head) / total
        check(torch.isfinite(loss).item() and math.isfinite(h+k), "Nonfinite loss")
        loss.backward()
        entropy += h
        kl += k
        tokens += len(logps)
        del hidden, logps, loss
    check(tokens == total, "Token mask mismatch")
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
    check(norm > 0 or not adv.any(), "Zero mixed gradient")
    if norm > 0:
        opt.step()
        check(torch.stack([p.isfinite().all() for p in params]).all().item(), "Nonfinite weights")
    return dict(grad_norm=norm, applied=norm > 0, entropy=entropy/total, kl=kl/total)


@torch.no_grad()
def entropy_only(model, examples, pad, micro):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = 0
    for i in range(0, len(examples), micro):
        x, m, labels = collate(examples[i:i+micro], pad)
        out = base.model(input_ids=x.cuda(), attention_mask=m.cuda(), use_cache=False)
        for hidden in out.last_hidden_state[:, :-1][labels.cuda()[:, 1:] != -100].split(64):
            lp = (base.lm_head(hidden).float()/TEMP).log_softmax(-1)
            h -= (lp.exp()*lp).sum().item()
    return h


def run(root, arm, end, micro):
    plan = read(root / "plan.json")
    manifest, dev, selection = inputs()
    check(manifest == plan["inputs"], "Inputs changed")
    folder = root / arm
    folder.mkdir(exist_ok=True)
    probe = arm.startswith("cold-")
    rows = dev[:64] if probe else selection
    steps = []
    if probe:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.bfloat16,
                    local_files_only=True, use_kernels=False, attn_implementation="sdpa")
        size = arm.split("-")[1]
        if size != "0":
            model = PeftModel.from_pretrained(model, str(SFT.parent / size), local_files_only=True)
        model.to("cuda").eval()
    else:
        beta = plan["arms"][arm]
        tok, model = load_policy(trainable=True)
        model.load_adapter(str(SFT), adapter_name="reference", is_trainable=False, local_files_only=True)
        model.set_adapter("default")
        model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        names, params = zip(*[(n,p) for n,p in model.named_parameters() if p.requires_grad])
        check(all(".default." in n and "lora_" in n for n in names), "Reference not frozen")
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
        config = dict(plan=checksum(root / "plan.json"), beta=beta, names=names, inputs=manifest)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not probe:
        states = sorted(folder.glob("state-*.pt"))
        if states:
            steps = restore(states[-1], config, params, opt)
    for index in range(len(steps), end):
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        estimate = max([s["seconds"] for s in steps[-3:]] or [100])
        if start + estimate*1.2 > plan["stop"]:
            sys.exit(75)
        offset = index*BATCH
        batch = rows[offset:offset+BATCH]
        check(len(batch) == BATCH, "Short batch")
        records, examples = [], []
        width = min(BATCH, micro*2)
        for j in range(0, BATCH, width):
            rec, ex = rollout(model, tok, batch[j:j+width])
            records.extend(rec)
            examples.extend(ex)
        for r, row in zip(records, batch, strict=True):
            r["prompt_sha256"] = _question_hash(render_prompt(tok, row["question"], "v3"))
        t1 = time.time()
        path = folder / f"rollout-{index+1:03}.jsonl"
        _atomic_jsonl(path, records)
        rewards = torch.tensor([[s["reward"] for s in r["samples"]] for r in records], dtype=torch.float)
        tokens = sum(len(ids)-start_at for ids,start_at in examples)
        if probe:
            stats = dict(entropy=entropy_only(model, examples, tok.pad_token_id, micro)/tokens)
        else:
            stats = update(model, opt, params, examples, advantages(rewards).flatten(),
                           tok.pad_token_id, beta, micro)
            check(index or abs(stats["kl"]) <= 1e-5, "Initial KL mismatch")
        torch.cuda.synchronize()
        sums = rewards.sum(1)
        stats.update(step=index+1, tokens=tokens, reward=rewards.mean().item(),
                     mixed=int(((sums>0)&(sums<GROUP)).sum()), micro=micro,
                     capped=sum(s["status"]=="capped" for r in records for s in r["samples"]),
                     rollout_s=t1-start, seconds=time.time()-start, sha256=checksum(path),
                     peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        steps.append(stats)
        if not probe:
            save_state(folder / f"state-{index+1:03}.pt", config, steps, params, opt)
        _atomic_json(folder / "metrics.json", dict(steps=steps))
        print(stats, flush=True)
    if not probe:
        adapter = folder / f"step-{end}"
        model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
        _atomic_json(adapter / "progress.json", dict(method="grpo", examples=end*BATCH,
                     settings=dict(**manifest, beta=beta), steps=steps,
                     adapter_sha256=checksum(adapter / "adapter_model.safetensors")))


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        sys.exit(42)
