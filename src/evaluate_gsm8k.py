"""Greedy, local-only GSM8K development evaluation on a pinned train holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from fetch_gsm8k import DESTINATION, EXPECTED, REVISION


HOLDOUT_SIZE = 256
SELECTION_SEED = 42
DEFAULT_MODEL = ".models/Qwen3.5-0.8B"
PROMPT_TEMPLATE = (
    "Solve this grade-school math problem. Think through it briefly, then put "
    "the final numerical answer on the last line in exactly this format: #### <number>. "
    "Do not write anything after that line.\n\nQuestion: {question}"
)
PROMPTS = {
    "v1": PROMPT_TEMPLATE,
    "v3": (
        "Solve this grade-school math problem. Show the calculations step by step, "
        "using one short equation per step, then put the final numerical answer on "
        "its own last line. Use exactly four # signs, one space, and the number, "
        "with no units or trailing punctuation.\n"
        "Required last line format:\n#### <number>\n\nQuestion: {question}"
    ),
    "v2": (
        "Solve this grade-school math problem. Think through it briefly, then put "
        "the final numerical answer on its own last line. Use exactly four # signs, "
        "one space, and the number, with no units or trailing punctuation.\n"
        "Required last line format:\n#### <number>\n\nQuestion: {question}"
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _question_hash(question: str) -> str:
    return _sha256(question.encode("utf-8"))


def _selection_hash(question: str) -> str:
    return _sha256(f"{SELECTION_SEED}:{question}".encode("utf-8"))


def _json_default(value: Any) -> Any:
    if isinstance(value, (Path, Decimal)):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        stream.flush()
    temporary.replace(path)


def _prepare_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError("Choose an empty --output directory to preserve existing results")


def load_training_examples(path: Path) -> tuple[list[dict[str, str]], str]:
    raw = path.read_bytes()
    digest = _sha256(raw)
    if digest != EXPECTED:
        raise ValueError(f"Unexpected GSM8K training file SHA-256: {digest}; expected {EXPECTED}")
    lines = raw.splitlines()
    if len(lines) != 7473:
        raise ValueError(f"Expected 7,473 pinned training rows, found {len(lines)}")

    unique: dict[str, str] = {}
    for line_number, line in enumerate(lines, start=1):
        row = json.loads(line)
        question, answer = row.get("question"), row.get("answer")
        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str):
            raise ValueError(f"Invalid question/answer fields at line {line_number}")
        if question in unique and unique[question] != answer:
            raise ValueError(f"Duplicate question has conflicting answers at line {line_number}")
        unique[question] = answer
    examples = [{"question": question, "answer": answer} for question, answer in unique.items()]
    return examples, digest


def select_dev_holdout(examples: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Select the first 256 unique questions under the fixed SHA-256 ordering."""
    unique: dict[str, str] = {}
    for example in examples:
        question, answer = example["question"], example["answer"]
        if question in unique and unique[question] != answer:
            raise ValueError("Duplicate question has conflicting answers")
        unique[question] = answer
    ordered = sorted(
        unique.items(),
        key=lambda pair: (_selection_hash(pair[0]), _question_hash(pair[0])),
    )
    if len(ordered) < HOLDOUT_SIZE:
        raise ValueError(f"Need at least {HOLDOUT_SIZE} unique questions, found {len(ordered)}")
    return [
        {
            "id": f"gsm8k-dev-{index:03d}",
            "question": question,
            "answer": answer,
            "question_sha256": _question_hash(question),
            "selection_sha256": _selection_hash(question),
        }
        for index, (question, answer) in enumerate(ordered[:HOLDOUT_SIZE], start=1)
    ]


def dev_window(holdout, offset, limit):
    if offset < 0 or limit < 1 or offset + limit > len(holdout):
        raise ValueError("Requested window falls outside the development holdout")
    return holdout[offset:offset + limit]


def render_prompt(tokenizer: Any, question: str, version: str = "v1", thinking: bool = False) -> str:
    content = PROMPTS[version].format(question=question)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def answer_tokens(ids: list[int], end_think: int | None) -> tuple[list[int], bool]:
    """Only score the final channel. An unfinished thinking block has no answer."""
    if end_think is None:
        return ids, False
    if end_think not in ids:
        return [], True
    return ids[len(ids) - ids[::-1].index(end_think):], False


def trim_generated_tokens(
    token_ids: Iterable[int], eos_token_ids: Iterable[int] | None, pad_token_id: int | None, max_new_tokens: int
) -> tuple[list[int], bool, bool]:
    eos_ids = set(eos_token_ids or ())
    visible: list[int] = []
    ended = False
    for value in token_ids:
        token_id = int(value)
        if token_id in eos_ids:
            visible.append(token_id)
            ended = True
            break
        if pad_token_id is not None and token_id == pad_token_id:
            break
        visible.append(token_id)
    capped = len(visible) >= max_new_tokens and not ended
    return visible, ended, capped


def _parse_gold_answer(text: str, parse_gold: Any) -> Decimal:
    value = parse_gold(text)
    if not isinstance(value, Decimal):
        raise ValueError("parse_gold did not return a Decimal")
    return value


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    strict_correct = sum(bool(row["strict_correct"]) for row in rows)
    fallback_correct = sum(bool(row["fallback_correct"]) for row in rows)
    strict_parsed = sum(row["strict_prediction"] is not None for row in rows)
    fallback_parsed = sum(row["fallback_prediction"] is not None for row in rows)
    fallback_only_correct = sum(
        row["strict_prediction"] is None and bool(row["fallback_correct"]) for row in rows
    )
    capped = sum(bool(row["capped"]) for row in rows)
    generated = sum(int(row["actual_new_tokens"]) for row in rows)
    return {
        "evaluated_count": count,
        "strict_correct_count": strict_correct,
        "strict_accuracy": strict_correct / count if count else None,
        "strict_parse_count": strict_parsed,
        "strict_parse_rate": strict_parsed / count if count else None,
        "fallback_correct_count": fallback_correct,
        "fallback_exact_match_accuracy": fallback_correct / count if count else None,
        "fallback_parse_count": fallback_parsed,
        "fallback_parse_rate": fallback_parsed / count if count else None,
        "fallback_only_correct_count": fallback_only_correct,
        "capped_count": capped,
        "unfinished_thinking_count": sum(bool(row.get("unfinished_thinking")) for row in rows),
        "nonempty_answer_count": sum(bool(row.get("completion")) for row in rows),
        "capped_rate": capped / count if count else None,
        "generated_tokens_total": generated,
        "generated_tokens_mean": generated / count if count else None,
    }


def _save_batch(output_dir: Path, batch_index: int, records: Sequence[Mapping[str, Any]]) -> str:
    filename = f"batch-{batch_index:04d}.jsonl"
    _atomic_jsonl(output_dir / filename, records)
    return filename


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    # Runtime imports keep --help and manifest-only tooling independent of torch.
    import torch
    import transformers
    from gsm8k_metrics import parse_fallback, parse_gold, parse_prediction
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started_at = _utc_now()
    run_started = time.perf_counter()
    output_dir = args.output.expanduser().resolve()
    _prepare_output(output_dir)

    examples, dataset_sha256 = load_training_examples(DESTINATION)
    holdout = select_dev_holdout(examples)
    manifest = {
        "format_version": 1,
        "created_at_utc": _utc_now(),
        "dataset": {
            "name": "GSM8K",
            "split": "train",
            "revision": REVISION,
            "path": str(DESTINATION),
            "sha256": dataset_sha256,
            "row_count": 7473,
            "unique_question_count": len(examples),
        },
        "selection": {
            "method": "sort unique questions by sha256(UTF8('42:' + question)), ascending",
            "seed_prefix": "42:",
            "holdout_size": HOLDOUT_SIZE,
            "question_hash_method": "sha256(UTF8(question))",
            "question_hashes": [item["question_sha256"] for item in holdout],
            "selection_hashes": [item["selection_sha256"] for item in holdout],
        },
    }
    _atomic_json(output_dir / "manifest.json", manifest)
    selected = dev_window(holdout, args.offset, args.limit)
    weights = {}
    for shard in sorted(Path(args.model).glob("*.safetensors")):
        with shard.open("rb") as stream:
            weights[shard.name] = hashlib.file_digest(stream, "sha256").hexdigest()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; GSM8K evaluation requires a CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The active CUDA device does not report BF16 support")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
    )
    tokenizer.padding_side = "left"
    end_think = None
    if args.thinking:
        end_think = tokenizer.get_vocab().get("</think>")
        if end_think is None or not render_prompt(tokenizer, "test", args.prompt_version, True).rstrip().endswith("<think>"):
            raise ValueError("Expected a Qwen chat template with native thinking support")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
        use_kernels=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    adapter_info = None
    if args.adapter:
        from peft import PeftModel
        with (args.adapter / "adapter_model.safetensors").open("rb") as stream:
            adapter_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        progress = json.loads((args.adapter / "progress.json").read_bytes())
        if progress["adapter_sha256"] != adapter_hash:
            raise ValueError("Adapter checkpoint checksum mismatch")
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
        adapter_info = {"path": str(args.adapter), "sha256": adapter_hash,
                        "training_examples": progress["examples"]}
        if progress.get("method") == "dpo":
            adapter_info["method"] = "dpo"
            adapter_info["reference_sha256"] = progress["sampling"]["settings"]["sft_sha256"]
        elif progress.get("method") == "grpo":
            adapter_info["method"] = "grpo"
            adapter_info["reference_sha256"] = progress["settings"]["sft_sha256"]
    model_load_seconds = time.perf_counter() - model_load_started
    model.config.use_cache = True
    model.eval()
    model.to("cuda")

    device_index = int(torch.cuda.current_device())
    device_properties = torch.cuda.get_device_properties(device_index)
    baseline_allocated = int(torch.cuda.memory_allocated(device_index))
    torch.cuda.reset_peak_memory_stats(device_index)
    torch.cuda.synchronize(device_index)
    evaluation_started = time.perf_counter()
    prediction_rows: list[dict[str, Any]] = []
    batch_files: list[str] = []
    generated_token_total = 0
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    for batch_number, start in enumerate(range(0, len(selected), args.batch_size), start=1):
        batch = selected[start : start + args.batch_size]
        prompts = [render_prompt(tokenizer, item["question"], args.prompt_version, args.thinking) for item in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        encoded = {key: value.to(device_index) for key, value in encoded.items()}
        torch.cuda.synchronize(device_index)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize(device_index)
        prompt_width = int(encoded["input_ids"].shape[1])
        batch_rows: list[dict[str, Any]] = []
        for offset, (item, prompt) in enumerate(zip(batch, prompts)):
            continuation = generated[offset, prompt_width:].tolist()
            visible_ids, ended_by_eos, capped = trim_generated_tokens(
                continuation,
                eos_ids,
                tokenizer.pad_token_id,
                args.max_new_tokens,
            )
            final_ids, unfinished = answer_tokens(visible_ids, end_think)
            completion = tokenizer.decode(final_ids, skip_special_tokens=True).strip()
            gold = _parse_gold_answer(item["answer"], parse_gold)
            strict_prediction = parse_prediction(completion)
            diagnostic_prediction = parse_fallback(completion)
            fallback_prediction = strict_prediction if strict_prediction is not None else diagnostic_prediction
            strict_correct = strict_prediction is not None and strict_prediction == gold
            fallback_correct = fallback_prediction is not None and fallback_prediction == gold
            row = {
                "id": item["id"],
                "index": args.offset + start + offset + 1,
                "question_sha256": item["question_sha256"],
                "selection_sha256": item["selection_sha256"],
                "question": item["question"],
                "prompt": prompt,
                "completion": completion,
                "unfinished_thinking": unfinished,
                "final_channel_tokens": len(final_ids),
                "gold": str(gold),
                "strict_prediction": str(strict_prediction) if strict_prediction is not None else None,
                "strict_correct": bool(strict_correct),
                "diagnostic_fallback_parse": str(diagnostic_prediction) if diagnostic_prediction is not None else None,
                "fallback_prediction": str(fallback_prediction) if fallback_prediction is not None else None,
                "fallback_correct": bool(fallback_correct),
                "actual_new_tokens": len(visible_ids),
                "ended_by_eos": ended_by_eos,
                "capped": capped,
                "batch_index": batch_number,
            }
            batch_rows.append(row)
            prediction_rows.append(row)
            generated_token_total += len(visible_ids)
        batch_files.append(_save_batch(output_dir, batch_number, batch_rows))
        print(
            f"Batch {batch_number}: {len(batch_rows)} questions; "
            f"{generated_token_total} generated tokens so far",
            flush=True,
        )

    evaluation_elapsed = time.perf_counter() - evaluation_started
    torch.cuda.synchronize(device_index)
    peak_allocated = int(torch.cuda.max_memory_allocated(device_index))
    peak_reserved = int(torch.cuda.max_memory_reserved(device_index))
    completed_at = _utc_now()
    try:
        config_sha256 = _sha256((Path(args.model) / "config.json").read_bytes())
    except OSError:
        config_sha256 = None

    summary = {
        "status": "completed",
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "elapsed_seconds": time.perf_counter() - run_started,
        "model_load_seconds": model_load_seconds,
        "evaluation_seconds": evaluation_elapsed,
        "generated_tokens_per_second": generated_token_total / evaluation_elapsed if evaluation_elapsed else None,
        "dataset": manifest["dataset"],
        "evaluation_split": "deterministic 256-question holdout selected from the pinned training split; official test data was not read",
        "holdout_manifest": str(output_dir / "manifest.json"),
        "holdout_manifest_question_count": HOLDOUT_SIZE,
        "evaluated_question_hashes": [item["question_sha256"] for item in selected],
        "prediction_batch_files": batch_files,
        "model": {
            "adapter": adapter_info,
            "requested_path": args.model,
            "model_class": type(model).__name__,
            "resolved_revision": getattr(model.config, "_commit_hash", None)
            or tokenizer.init_kwargs.get("_commit_hash"),
            "config_sha256": config_sha256,
            "weights_sha256": weights,
            "dtype": "bfloat16",
            "attention_implementation": "sdpa",
            "use_kernels": False,
        },
        "hardware": {
            "device_name": device_properties.name,
            "device_index": device_index,
            "compute_capability": list(torch.cuda.get_device_capability(device_index)),
            "total_memory_bytes": int(device_properties.total_memory),
        },
        "memory": {
            "baseline_allocated_bytes": baseline_allocated,
            "peak_allocated_bytes": peak_allocated,
            "peak_allocated_delta_bytes": max(0, peak_allocated - baseline_allocated),
            "peak_reserved_bytes": peak_reserved,
        },
        "settings": {
            **({"offset": args.offset} if args.offset else {}),
            "limit": args.limit,
            "holdout_size": HOLDOUT_SIZE,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "generation": {"do_sample": False, "num_beams": 1, "use_cache": True, "padding_side": "left"},
            "prompt_version": args.prompt_version,
            "prompt_template": PROMPTS[args.prompt_version],
            "enable_thinking": args.thinking,
            "chat_template": f"tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking={args.thinking})",
            "strict_parser": "parse_prediction: requires final-line #### number",
            "fallback_metric": "parse strict prediction first; otherwise use parse_fallback diagnostic last-number parser",
        },
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "metrics": _aggregate(prediction_rows),
    }
    _atomic_json(output_dir / "summary.json", summary)
    print(
        f"Completed {len(prediction_rows)} questions: "
        f"strict={summary['metrics']['strict_accuracy']:.3f}, "
        f"fallback={summary['metrics']['fallback_exact_match_accuracy']:.3f}; "
        f"summary={output_dir / 'summary.json'}",
        flush=True,
    )
    return summary


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a local causal LM on a fixed GSM8K train holdout.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local model path; loading is always local-only")
    parser.add_argument("--adapter", type=Path, help="Local SFT, DPO or GRPO adapter with progress metadata")
    parser.add_argument("--offset", type=int, default=0, help="Number of development questions to skip")
    parser.add_argument("--limit", type=_positive_int, default=64, help="Number of development questions to evaluate")
    parser.add_argument("--batch-size", type=_positive_int, default=8)
    parser.add_argument("--prompt-version", choices=PROMPTS, default="v1")
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen native thinking within the same generation budget")
    parser.add_argument("--max-new-tokens", type=_positive_int, default=384)
    parser.add_argument("--seed", type=int, default=42, help="Torch generation seed; holdout ordering is fixed at 42")
    parser.add_argument("--output", type=Path, default=Path("results/gsm8k-dev"), help="Output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.offset < 0 or args.offset + args.limit > HOLDOUT_SIZE:
        parser.error(f"--offset must be nonnegative and --offset + --limit must be at most {HOLDOUT_SIZE}")
    try:
        run_evaluation(args)
    except Exception as exc:
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
