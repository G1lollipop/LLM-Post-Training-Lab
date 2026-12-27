"""Sample a fixed set of GSM8K rollouts and construct outcome preferences."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from evaluate_gsm8k import (DEFAULT_MODEL, _atomic_json, _atomic_jsonl, _prepare_output,
                            _question_hash, load_training_examples, render_prompt)
from fetch_gsm8k import DESTINATION
from gsm8k_metrics import parse_gold, parse_prediction
from train_gsm8k import training_pool

SFT = Path("results/sft/3000")
ROOT = Path("results/dpo")
COUNT, GROUP, BATCH, CAP = 128, 4, 16, 256
SEED = 42


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source():
    rows, digest = load_training_examples(DESTINATION)
    pool = training_pool(rows)
    cfg = json.loads((SFT.parent / "training.json").read_bytes())
    if cfg["dataset_sha256"] != digest or cfg["ordered_question_hashes"] != [
            _question_hash(row["question"]) for row in pool]:
        raise ValueError("SFT training order mismatch")
    sha = checksum(SFT / "adapter_model.safetensors")
    progress = json.loads((SFT / "progress.json").read_bytes())
    if progress["examples"] != 3000 or progress["adapter_sha256"] != sha:
        raise ValueError("Expected SFT-3000")
    return pool[3000:3000 + COUNT], sha, digest


def load_policy(trainable=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, local_files_only=True,
        use_kernels=False, attn_implementation="sdpa")
    policy = PeftModel.from_pretrained(base, str(SFT), is_trainable=trainable,
                                       local_files_only=True)
    return tokenizer, policy.to("cuda").eval()


def choose(candidates, gold):
    """Keep one pair with the smallest absolute length gap, breaking ties by order."""
    good, bad = [], []
    for i, candidate in enumerate(candidates):
        value = parse_prediction(candidate["text"])
        if candidate["eos"] and value is not None:
            (good if value == gold else bad).append(i)
    if not good or not bad:
        if not good and not bad:
            return "no_valid", None
        label = "correct" if good else "wrong"
        prefix = "all_" if len(good or bad) == len(candidates) else "valid_only_"
        return prefix + label, None
    _, i, j = min((abs(len(candidates[i]["ids"]) - len(candidates[j]["ids"])), i, j)
                  for i in good for j in bad)
    return "mixed", [i, j]


def generate(output):
    import torch
    rows, sha, digest = source()
    _prepare_output(output)
    tok, policy = load_policy()
    settings = dict(sft_sha256=sha, dataset_sha256=digest, seed=SEED, temperature=0.8,
                    top_p=0.95, top_k=0, max_new_tokens=CAP, group_size=GROUP,
                    question_count=COUNT, batch_size=BATCH, prompt="v3", thinking=False)
    _atomic_json(output / "settings.json", settings)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    counts = Counter()
    for offset in range(0, COUNT, BATCH):
        batch = rows[offset:offset+BATCH]
        prompts = [render_prompt(tok, row["question"], "v3") for row in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = policy.generate(
                **inputs, do_sample=True, temperature=settings["temperature"],
                top_p=settings["top_p"], top_k=settings["top_k"], num_return_sequences=GROUP,
                max_new_tokens=CAP, use_cache=True, eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id)
        responses = generated[:, inputs.input_ids.shape[1]:].tolist()
        records = []
        for i, row in enumerate(batch):
            candidates = []
            for ids in responses[i*GROUP:(i+1)*GROUP]:
                eos = tok.eos_token_id in ids
                if eos:
                    ids = ids[:ids.index(tok.eos_token_id)+1]
                candidates.append(dict(ids=ids, eos=eos, text=tok.decode(ids, skip_special_tokens=True).strip()))
            category, pair = choose(candidates, parse_gold(row["answer"]))
            counts[category] += 1
            records.append(dict(question_sha256=_question_hash(row["question"]),
                                candidates=candidates, category=category, pair=pair))
        _atomic_jsonl(output / f"batch-{offset:03d}.jsonl", records)
        print(offset + len(batch), dict(counts), flush=True)
    _atomic_json(output / "summary.json", dict(categories=dict(counts), elapsed_s=time.perf_counter()-start,
                 peak_allocated=torch.cuda.max_memory_allocated(),
                 files={f.name: checksum(f) for f in sorted(output.glob("batch-*.jsonl"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "samples")
    generate(parser.parse_args().output)
