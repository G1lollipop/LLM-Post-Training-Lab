"""Resumable greedy evaluation with the E8 prompt, decoding settings and strict scorer."""
import argparse
import json
from pathlib import Path
import time

import torch

from e10_data import check, checksum, environment, freeze, load, order_hash, plan_hash, read
from evaluate_gsm8k import DEFAULT_MODEL, _atomic_json, _question_hash, render_prompt, trim_generated_tokens
from gsm8k_metrics import parse_gold, parse_prediction

CAP = 384
SEED = 42
# E8 scored the development slices in batches of 32. Keep that for the secondary comparison.
BATCHES = dict(fresh=64, dev192=32, dev64=32, timing=64)


def question_sets(parts):
    """`timing` holds the 128 training candidates from E2-E6. The smoke run uses it to measure speed."""
    return dict(fresh=parts["fresh"], dev192=parts["dev"][64:], dev64=parts["dev"][:64],
                timing=parts["seen"][-128:])


def score(text, gold):
    value = parse_prediction(text)
    return dict(valid=value is not None, correct=value is not None and value == gold)


def load_model(adapter, device):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("CUDA with native BF16 required")
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.bfloat16, local_files_only=True,
                                                use_kernels=False, attn_implementation="sdpa")
    sha = checksum(adapter / "adapter_model.safetensors")
    check(read(adapter / "progress.json")["adapter_sha256"] == sha, "Adapter checksum mismatch")
    model = PeftModel.from_pretrained(base, str(adapter), local_files_only=True)
    model.config.use_cache = True
    return tok, model.eval().to(device), sha


def generate(model, tok, rows, device, cap):
    prompts = [render_prompt(tok, r["question"], "v3") for r in rows]
    encoded = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    eos = model.generation_config.eos_token_id
    eos = tok.eos_token_id if eos is None else eos
    eos = [eos] if isinstance(eos, int) else eos
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=cap, do_sample=False, num_beams=1,
                                use_cache=True, pad_token_id=tok.pad_token_id)
    records = []
    for row, prompt, ids in zip(rows, prompts, output[:, encoded["input_ids"].shape[1]:].tolist(), strict=True):
        visible, _, capped = trim_generated_tokens(ids, eos, tok.pad_token_id, cap)
        text = tok.decode(visible, skip_special_tokens=True).strip()
        records.append(dict(question_sha256=_question_hash(row["question"]), prompt_sha256=_question_hash(prompt),
                            completion=text, tokens=len(visible), capped=capped,
                            **score(text, parse_gold(row["answer"]))))
    return records


def evaluate(output, adapter, sets, *, device="cuda", cap=CAP):
    """Score named question sets. Finished batches survive a restart. Prints speed, not accuracy."""
    output, adapter = Path(output), Path(adapter)
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / "environment.json", environment())
    tok, model, sha = load_model(adapter, device)
    for name, rows in sets.items():
        folder, width = output / name, BATCHES[name]
        folder.mkdir(exist_ok=True)
        ids = [_question_hash(r["question"]) for r in rows]
        freeze(folder / "settings.json", dict(
            set=name, questions=len(rows), order_sha256=order_hash(ids), adapter_sha256=sha, batch=width,
            cap=cap, greedy=True, prompt="v3", thinking=False, seed=SEED, plan_sha256=plan_hash()))
        files = {}
        for start in range(0, len(rows), width):
            path = folder / f"batch-{start // width + 1:03}.json"
            if not path.exists():
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                began = time.perf_counter()
                records = generate(model, tok, rows[start:start + width], device, cap)
                _atomic_json(path, dict(seconds=time.perf_counter() - began, rows=records,
                                        peak=torch.cuda.max_memory_allocated() if device == "cuda" else 0))
            batch = read(path)
            check([r["question_sha256"] for r in batch["rows"]] == ids[start:start + width], "Batch order mismatch")
            files[path.name] = checksum(path)
            print(json.dumps(dict(set=name, batch=len(files), seconds=batch["seconds"])), flush=True)
        _atomic_json(folder / "summary.json", dict(files=files, settings_sha256=checksum(folder / "settings.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", choices=BATCHES, required=True)
    parser.add_argument("--dataset", type=Path, default=Path(".data/gsm8k/train.jsonl"))
    args = parser.parse_args()
    chosen = question_sets(load(args.dataset))
    evaluate(args.output, args.adapter, {name: chosen[name] for name in args.sets})
