"""Small, isolated SFT/DPO/GRPO optimizer-step benchmark for one CUDA GPU.

The parent process is intentionally lightweight. Each method/length pair runs
in a fresh child process so CUDA allocator state and failed runs do not leak
into later measurements.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import inspect
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"
METHODS = ("sft", "dpo", "grpo")
RESULT_MARKER = "@@BENCHMARK_RESULT@@"
DEPENDENCIES = ("torch", "transformers", "trl", "peft", "datasets", "accelerate")


def parse_csv_ints(value: str) -> list[int]:
    """Parse comma- or whitespace-separated positive integer lists."""
    items = [part for part in value.replace(",", " ").split() if part]
    if not items:
        raise ValueError("provide at least one integer")
    try:
        parsed = [int(item) for item in items]
    except ValueError as exc:
        raise ValueError(f"invalid integer list: {value!r}") from exc
    if any(item <= 0 for item in parsed):
        raise ValueError("all values must be positive integers")
    if len(set(parsed)) != len(parsed):
        raise ValueError("duplicate values are not allowed")
    return parsed


def parse_methods(value: str) -> list[str]:
    methods = [part.strip().lower() for part in value.replace(" ", ",").split(",") if part.strip()]
    if not methods:
        raise ValueError("provide at least one method")
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown method(s): {', '.join(unknown)}; choose from {', '.join(METHODS)}")
    if len(set(methods)) != len(methods):
        raise ValueError("duplicate methods are not allowed")
    return methods


def classify_failure(error: BaseException | str) -> str:
    """Classify CUDA allocation failures separately from other failures."""
    name = type(error).__name__.lower() if not isinstance(error, str) else ""
    message = str(error).lower()
    oom_markers = (
        "out of memory",
        "cuda_error_out_of_memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
    )
    return "oom" if "outofmemory" in name or any(marker in message for marker in oom_markers) else "failed"


def _value_sum(value: Any) -> int | None:
    """Sum a mask without importing torch; supports tensors and nested lists."""
    if value is None:
        return None
    if hasattr(value, "sum") and hasattr(value, "item"):
        try:
            return int(value.sum().item())
        except (TypeError, ValueError, RuntimeError):
            return None
    if isinstance(value, (list, tuple)):
        total = 0
        for item in value:
            part = _value_sum(item)
            if part is None:
                try:
                    part = int(bool(item))
                except (TypeError, ValueError):
                    return None
            total += part
        return total
    try:
        return int(bool(value))
    except (TypeError, ValueError):
        return None


def count_batch_tokens(batch: Mapping[str, Any]) -> int | None:
    """Count non-padding token positions from the masks TRL passes to a step.

    DPO batches have separate chosen/rejected masks. GRPO batches may expose
    prompt/completion masks. If attention masks exist, they take precedence
    over component masks so positions are not counted twice.
    """
    attention_keys = [
        key for key in batch
        if key == "attention_mask" or key.endswith("_attention_mask")
    ]
    mask_keys = attention_keys or [
        key for key in ("prompt_mask", "completion_mask") if key in batch
    ]
    if mask_keys:
        parts = [_value_sum(batch[key]) for key in mask_keys]
        return None if any(part is None for part in parts) else sum(parts)  # type: ignore[arg-type]

    # Last-resort count for trainer versions whose collator omits masks.
    labels = batch.get("labels")
    if labels is not None:
        if hasattr(labels, "ne") and hasattr(labels, "sum"):
            try:
                return int(labels.ne(-100).sum().item())
            except (TypeError, ValueError, RuntimeError):
                return None
        if isinstance(labels, (list, tuple)):
            return sum(1 for value in _flatten(labels) if value != -100)
    return None


def _flatten(values: Iterable[Any]) -> Iterable[Any]:
    for value in values:
        if isinstance(value, (list, tuple)):
            yield from _flatten(value)
        else:
            yield value


def summarize_steps(step_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    durations = [float(row["seconds"]) for row in step_rows if row.get("seconds") is not None]
    token_values = [int(row["tokens"]) for row in step_rows if row.get("tokens") is not None]
    total_seconds = sum(durations)
    total_tokens = sum(token_values)
    all_token_counts_known = len(token_values) == len(durations)
    return {
        "timed_optimizer_steps": len(durations),
        "total_step_seconds": total_seconds,
        "mean_optimizer_step_seconds": statistics.mean(durations) if durations else None,
        "median_optimizer_step_seconds": statistics.median(durations) if durations else None,
        "optimizer_steps_per_second": len(durations) / total_seconds if total_seconds > 0 else None,
        "processed_training_tokens": total_tokens if all_token_counts_known and durations else None,
        "training_tokens_per_second": (
            total_tokens / total_seconds if all_token_counts_known and total_seconds > 0 else None
        ),
        "tokens_per_optimizer_step": token_values if all_token_counts_known and durations else None,
    }


def extract_worker_result(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            try:
                parsed = json.loads(line[len(RESULT_MARKER):])
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def _parse_lengths(value: str) -> list[int]:
    try:
        values = parse_csv_ints(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if any(length < 8 for length in values):
        raise argparse.ArgumentTypeError("lengths must be at least 8 tokens")
    return values


def _parse_methods_arg(value: str) -> list[str]:
    try:
        return parse_methods(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run isolated SFT, DPO, and GRPO optimizer-step benchmarks on one CUDA GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hub model ID or local model directory")
    parser.add_argument("--revision", help="Optional Hub revision; the resolved model commit is recorded")
    parser.add_argument("--local-files-only", action="store_true", help="Do not access the Hub during model/tokenizer loading")
    parser.add_argument("--methods", type=_parse_methods_arg, default=list(METHODS), help="Comma-separated method list")
    parser.add_argument("--lengths", type=_parse_lengths, default=[128, 256, 512], help="Comma-separated token budgets")
    parser.add_argument("--steps", type=_positive_int, default=3, help="Measured optimizer steps per run")
    parser.add_argument("--warmup-steps", type=_nonnegative_int, default=1, help="Additional optimizer steps excluded from throughput")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=_positive_int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=_positive_int, default=1)
    parser.add_argument("--grpo-generations", type=_positive_int, default=2, help="Completions per prompt for GRPO")
    parser.add_argument("--lora-r", type=_positive_int, default=8)
    parser.add_argument("--lora-alpha", type=_positive_int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--attention-implementation", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--timeout-seconds", type=_positive_int, default=1800, help="Per-run child process timeout")
    parser.add_argument("--output", type=Path, help="Aggregate JSON output path (default: timestamped file under results/)")
    parser.add_argument("--_worker-method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-length", type=int, help=argparse.SUPPRESS)
    return parser


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")
    temporary.replace(path)


def _child_command(args: argparse.Namespace, method: str, length: int) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker-method", method,
        "--_worker-length", str(length),
        "--model", args.model,
        "--methods", method,
        "--lengths", str(length),
        "--steps", str(args.steps),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--batch-size", str(args.batch_size),
        "--gradient-accumulation-steps", str(args.gradient_accumulation_steps),
        "--grpo-generations", str(args.grpo_generations),
        "--lora-r", str(args.lora_r),
        "--lora-alpha", str(args.lora_alpha),
        "--lora-dropout", str(args.lora_dropout),
        "--attention-implementation", args.attention_implementation,
    ]
    if args.revision:
        command.extend(("--revision", args.revision))
    if args.local_files_only:
        command.append("--local-files-only")
    return command


def run_parent(args: argparse.Namespace) -> int:
    output_path = args.output or Path("results") / f"benchmark-{_timestamp_slug()}.json"
    output_path = output_path.expanduser().resolve()
    results: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": _utc_now(),
        "model": args.model,
        "revision_requested": args.revision,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "dependencies": installed_versions(),
        },
        "configuration": {
            "methods": args.methods,
            "lengths_tokens": args.lengths,
            "measured_optimizer_steps_per_run": args.steps,
            "warmup_optimizer_steps_per_run": args.warmup_steps,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "grpo_generations": args.grpo_generations,
            "precision": "bfloat16",
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
            "attention_implementation": args.attention_implementation,
            "local_files_only": args.local_files_only,
        },
        "caveats": [
            "Each method/length pair runs in a fresh subprocess; model download, load, tokenization, and trainer setup are excluded from step throughput.",
            "Lengths are requested sequence budgets. Realized batch token counts and generation lengths vary; the trainer-input token counts are recorded per measured optimizer step.",
            "SFT/DPO use synthetic text and preferences; GRPO uses a deterministic synthetic reward that varies within each generation group. Results measure mechanics, not task quality.",
            "CUDA kernels and some model operations may remain nondeterministic even with the recorded seed.",
        ],
        "runs": [],
    }
    logs_dir = output_path.parent / f"{output_path.stem}_logs"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(args.methods) * len(args.lengths)
    index = 0
    for method in args.methods:
        for length in args.lengths:
            index += 1
            print(f"[{index}/{total}] {method.upper()} requested length={length} tokens", flush=True)
            command = _child_command(args, method, length)
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout_seconds,
                    env=environment,
                    check=False,
                )
                stdout = completed.stdout or ""
                stderr = completed.stderr or ""
                run = extract_worker_result(stdout)
                if run is None:
                    run = {
                        "method": method,
                        "requested_length_tokens": length,
                        "status": "failed",
                        "error": f"worker exited with code {completed.returncode} without a result record",
                        "traceback": stderr[-12000:],
                    }
                elif completed.returncode != 0 and run.get("status") == "completed":
                    run["status"] = "failed"
                    run["error"] = f"worker exited with code {completed.returncode}"
                log_text = stdout + ("\n--- stderr ---\n" + stderr if stderr else "")
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                run = {
                    "method": method,
                    "requested_length_tokens": length,
                    "status": "timeout",
                    "error": f"child exceeded {args.timeout_seconds} seconds",
                    "traceback": stderr[-12000:],
                }
                log_text = stdout + ("\n--- stderr ---\n" + stderr if stderr else "")
            log_path = logs_dir / f"{method}-length-{length}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(log_text, encoding="utf-8", errors="replace")
            run["log_file"] = str(log_path)
            results["runs"].append(run)
            _write_json(output_path, results)
            print(
                f"    status={run.get('status')} steps={run.get('completed_optimizer_steps', '?')} "
                f"peak_allocated={_format_mib(run.get('memory', {}).get('peak_allocated_bytes'))} "
                f"result={output_path}",
                flush=True,
            )
    print(f"Wrote {len(results['runs'])} run records to {output_path}")
    return 0 if all(run.get("status") == "completed" for run in results["runs"]) else 1


def _format_mib(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value / (1024 * 1024):.0f} MiB"


def _seed_everything(seed: int, torch: Any) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _repeat_text(tokenizer: Any, target_tokens: int, salt: int) -> str:
    """Decode a sliced token sequence and verify its re-tokenized length."""
    seed_text = (
        f"Synthetic training record {salt}. This ordinary text is used only to "
        "exercise a local optimizer benchmark."
    )
    seed_ids = tokenizer(seed_text, add_special_tokens=False)["input_ids"]
    if not seed_ids:
        seed_ids = tokenizer("x", add_special_tokens=False)["input_ids"]
    if not seed_ids:
        raise RuntimeError("tokenizer produced no ordinary text tokens")
    enough_ids = seed_ids * math.ceil((target_tokens + 32) / len(seed_ids))
    best_text = ""
    best_length = 0
    low = max(1, target_tokens - 16)
    high = target_tokens + 32
    for count in range(low, high + 1):
        text = tokenizer.decode(
            enough_ids[:count],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        actual = _token_length(tokenizer, text)
        if actual <= target_tokens and actual >= best_length:
            best_text, best_length = text, actual
        if actual == target_tokens:
            return text
    if best_text:
        return best_text
    # Fallback for tokenizers whose decode/re-encode behavior is not stable.
    text = tokenizer.decode(
        enough_ids[:target_tokens],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return text


def _token_length(tokenizer: Any, text: str, cap: int | None = None) -> int:
    ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    return min(len(ids), cap) if cap is not None else len(ids)


def _token_stats(values: Sequence[int]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "mean": statistics.mean(values) if values else None,
        "max": max(values) if values else None,
    }


def _make_dataset(method: str, length: int, tokenizer: Any, Dataset: Any, count: int, seed: int) -> tuple[Any, dict[str, Any]]:
    records: list[dict[str, str]] = []
    requested_prompt = length if method == "sft" else max(4, length // 2)
    requested_completion = max(4, length - requested_prompt) if method != "sft" else 0
    measured: dict[str, list[int]] = {"prompt": [], "completion": [], "sequence": []}
    for row_index in range(count):
        prompt = _repeat_text(tokenizer, requested_prompt, seed + row_index)
        if method == "sft":
            text = prompt
            records.append({"text": text})
            measured["sequence"].append(_token_length(tokenizer, text, length))
        elif method == "dpo":
            chosen = _repeat_text(tokenizer, requested_completion, seed + row_index + 101)
            rejected = _repeat_text(tokenizer, requested_completion, seed + row_index + 211)
            records.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
            prompt_tokens = _token_length(tokenizer, prompt)
            chosen_tokens = _token_length(tokenizer, prompt + chosen, length)
            rejected_tokens = _token_length(tokenizer, prompt + rejected, length)
            measured["prompt"].append(prompt_tokens)
            measured["completion"].append(max(0, (chosen_tokens + rejected_tokens) // 2 - prompt_tokens))
            measured["sequence"].append(max(chosen_tokens, rejected_tokens))
        else:
            records.append({"prompt": prompt})
            measured["prompt"].append(_token_length(tokenizer, prompt))
    stats: dict[str, Any] = {
        "requested_total_budget_tokens": length,
        "requested_prompt_tokens": requested_prompt,
        "requested_completion_tokens": requested_completion or None,
        "dataset_token_length_estimates": {key: _token_stats(value) for key, value in measured.items()},
        "estimates_note": "Tokenizer estimates before TRL collation; observed non-padding trainer-input tokens are reported separately.",
    }
    return Dataset.from_list(records), stats


def _construct_config(config_class: Any, values: Mapping[str, Any], required: Sequence[str]) -> Any:
    parameters = inspect.signature(config_class).parameters
    missing = [key for key in required if key not in parameters]
    if missing:
        raise RuntimeError(
            f"Installed {config_class.__name__} does not expose required argument(s): {', '.join(missing)}. "
            "Use a TRL version compatible with the APIs documented in this benchmark."
        )
    compatible = {key: value for key, value in values.items() if key in parameters}
    return config_class(**compatible)


def _construct_trainer(trainer_class: Any, values: Mapping[str, Any]) -> Any:
    parameters = inspect.signature(trainer_class.__init__).parameters
    compatible = {key: value for key, value in values.items() if key in parameters}
    if "processing_class" in parameters:
        compatible["processing_class"] = values["processing_class"]
    elif "tokenizer" in parameters:
        compatible["tokenizer"] = values["processing_class"]
    else:
        raise RuntimeError(f"Installed {trainer_class.__name__} exposes neither processing_class nor tokenizer")
    for key in ("model", "args", "train_dataset", "peft_config"):
        if key not in parameters:
            raise RuntimeError(f"Installed {trainer_class.__name__} does not expose required argument {key!r}")
    if "reward_funcs" in values and "reward_funcs" not in parameters:
        raise RuntimeError("Installed GRPOTrainer does not expose reward_funcs")
    return trainer_class(**compatible)


class _TokenMeter:
    def __init__(self) -> None:
        self.pending: Any = None

    def reset(self) -> None:
        self.pending = None

    def observe(self, batch: Mapping[str, Any]) -> None:
        keys = [key for key in batch if key == "attention_mask" or key.endswith("_attention_mask")]
        if not keys:
            keys = [key for key in ("prompt_mask", "completion_mask") if key in batch]
        if keys:
            values = [batch[key] for key in keys]
            if values and all(hasattr(value, "sum") for value in values):
                increments = [value.sum() for value in values]
                subtotal = increments[0]
                for increment in increments[1:]:
                    subtotal = subtotal + increment
                self.pending = subtotal if self.pending is None else self.pending + subtotal
                return
        # Small CPU fallback; GPU path uses deferred scalar reductions above.
        count = count_batch_tokens(batch)
        if count is not None:
            self.pending = count if self.pending is None else self.pending + count

    def take(self) -> int | None:
        if self.pending is None:
            return None
        value = self.pending
        self.pending = None
        return int(value.item()) if hasattr(value, "item") else int(value)


def _make_timing_callback(torch: Any, warmup_steps: int, meter: _TokenMeter) -> tuple[Any, list[dict[str, Any]]]:
    from transformers import TrainerCallback

    rows: list[dict[str, Any]] = []

    class TimingCallback(TrainerCallback):
        step_started: float | None = None

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            meter.reset()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.step_started = time.perf_counter()
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - self.step_started if self.step_started is not None else None
            tokens = meter.take()
            if state.global_step > warmup_steps and elapsed is not None:
                rows.append({"optimizer_step": int(state.global_step), "seconds": elapsed, "tokens": tokens})
            return control

    return TimingCallback(), rows


def _memory_result(torch: Any, device: int | None, baseline_allocated: int | None) -> dict[str, int | None]:
    if device is None or not torch.cuda.is_available():
        return {
            "baseline_allocated_bytes": baseline_allocated,
            "peak_allocated_bytes": None,
            "peak_allocated_delta_bytes": None,
            "peak_reserved_bytes": None,
        }
    try:
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        baseline = baseline_allocated
        return {
            "baseline_allocated_bytes": baseline,
            "peak_allocated_bytes": peak_allocated,
            "peak_allocated_delta_bytes": max(0, peak_allocated - baseline) if baseline is not None else None,
            "peak_reserved_bytes": peak_reserved,
        }
    except Exception:
        return {
            "baseline_allocated_bytes": baseline_allocated,
            "peak_allocated_bytes": None,
            "peak_allocated_delta_bytes": None,
            "peak_reserved_bytes": None,
        }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    method = args._worker_method
    length = args._worker_length
    result: dict[str, Any] = {
        "method": method,
        "model": args.model,
        "revision_requested": args.revision,
        "requested_length_tokens": length,
        "requested_measured_optimizer_steps": args.steps,
        "requested_warmup_optimizer_steps": args.warmup_steps,
        "requested_total_optimizer_steps": args.steps + args.warmup_steps,
        "seed": args.seed,
        "precision": "bfloat16",
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_modules": "all-linear"},
        "status": "failed",
        "completed_optimizer_steps": 0,
        "timing": {},
        "throughput": {},
        "memory": {
            "baseline_allocated_bytes": None,
            "peak_allocated_bytes": None,
            "peak_allocated_delta_bytes": None,
            "peak_reserved_bytes": None,
        },
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform(), "dependencies": installed_versions()},
    }
    torch = None
    cuda_device: int | None = None
    baseline_allocated: int | None = None
    timer_rows: list[dict[str, Any]] = []
    try:
        import torch as torch_module
        torch = torch_module
        import transformers
        from datasets import Dataset
        from peft import LoraConfig, TaskType
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; this benchmark requires a CUDA GPU")
        torch.cuda.init()
        cuda_device = int(torch.cuda.current_device())
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The active CUDA device does not report BF16 support; no precision fallback is attempted")
        _seed_everything(args.seed, torch)
        properties = torch.cuda.get_device_properties(cuda_device)
        result["hardware"] = {
            "device_name": properties.name,
            "device_index": cuda_device,
            "compute_capability": list(torch.cuda.get_device_capability(cuda_device)),
            "total_memory_bytes": int(properties.total_memory),
        }
        tokenizer_kwargs: dict[str, Any] = {
            "local_files_only": args.local_files_only,
            "trust_remote_code": False,
        }
        model_kwargs: dict[str, Any] = {
            "local_files_only": args.local_files_only,
            "trust_remote_code": False,
            "attn_implementation": args.attention_implementation,
            # Avoid optional Hub kernel downloads; use Transformers/PyTorch kernels only.
            "use_kernels": False,
        }
        if args.revision:
            tokenizer_kwargs["revision"] = args.revision
            model_kwargs["revision"] = args.revision
        # Transformers 5 uses `dtype`; Transformers 4 uses `torch_dtype`.
        major_version = int(str(transformers.__version__).split(".", 1)[0])
        model_kwargs["dtype" if major_version >= 5 else "torch_dtype"] = torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
        if any(hasattr(model, name) for name in ("visual", "vision_tower", "vision_model")):
            raise RuntimeError("AutoModelForCausalLM returned a multimodal wrapper; expected the text-only causal LM class")
        if hasattr(model, "config"):
            model.config.use_cache = False
        result["model_class"] = type(model).__name__
        result["resolved_model_revision"] = (
            getattr(getattr(model, "config", None), "_commit_hash", None)
            or tokenizer.init_kwargs.get("_commit_hash")
        )
        result["dataset"] = {}
        generation_count = max(8, (args.steps + args.warmup_steps + 1) * args.batch_size * args.gradient_accumulation_steps)
        train_dataset, dataset_stats = _make_dataset(method, length, tokenizer, Dataset, generation_count, args.seed)
        result["sequence_budget"] = dataset_stats

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
        )
        common_config: dict[str, Any] = {
            "output_dir": tempfile.mkdtemp(prefix=f"post-training-benchmark-{method}-{length}-"),
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_steps": args.steps + args.warmup_steps,
            "learning_rate": 1e-4,
            "lr_scheduler_type": "constant",
            "optim": "adamw_torch",
            "bf16": True,
            "fp16": False,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "use_cache": False,
            "logging_strategy": "no",
            "save_strategy": "no",
            "report_to": "none",
            "disable_tqdm": True,
            "dataloader_num_workers": 0,
            "dataloader_pin_memory": False,
            "remove_unused_columns": False,
            "seed": args.seed,
            "data_seed": args.seed,
        }
        if method == "sft":
            config = _construct_config(
                SFTConfig,
                {**common_config, "max_length": length, "packing": False, "dataset_text_field": "text", "eos_token": tokenizer.eos_token},
                required=("max_steps", "max_length", "bf16", "gradient_checkpointing"),
            )
            trainer_class = SFTTrainer
            extra_trainer: dict[str, Any] = {}
        elif method == "dpo":
            config = _construct_config(
                DPOConfig,
                {**common_config, "max_length": length, "beta": 0.1},
                required=("max_steps", "max_length", "bf16", "gradient_checkpointing"),
            )
            trainer_class = DPOTrainer
            extra_trainer = {}
        else:
            prompt_tokens = max(4, length // 2)
            completion_tokens = max(4, length - prompt_tokens)
            grpo_batch_size = args.batch_size * args.grpo_generations
            config = _construct_config(
                GRPOConfig,
                {
                    **common_config,
                    "per_device_train_batch_size": grpo_batch_size,
                    "max_completion_length": completion_tokens,
                    "num_generations": args.grpo_generations,
                    "steps_per_generation": 1,
                    "beta": 0.0,
                    "use_vllm": False,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "shuffle_dataset": False,
                },
                required=("max_steps", "max_completion_length", "num_generations", "bf16", "gradient_checkpointing"),
            )
            result["sequence_budget"].update({
                "requested_prompt_tokens": prompt_tokens,
                "max_completion_length_tokens": completion_tokens,
                "requested_total_context_plus_completion_upper_bound_tokens": prompt_tokens + completion_tokens,
            })
            trainer_class = GRPOTrainer

            def synthetic_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
                # Position-based scores guarantee within-group variance and are seeded by row order.
                denominator = max(1, args.grpo_generations - 1)
                return [float(index % args.grpo_generations) / denominator for index, _ in enumerate(completions)]

            extra_trainer = {"reward_funcs": synthetic_reward}

        baseline_allocated = int(torch.cuda.memory_allocated(cuda_device))
        torch.cuda.reset_peak_memory_stats(cuda_device)
        meter = _TokenMeter()
        callback, timer_rows = _make_timing_callback(torch, args.warmup_steps, meter)
        trainer = _construct_trainer(
            trainer_class,
            {
                "model": model,
                "args": config,
                "train_dataset": train_dataset,
                "processing_class": tokenizer,
                "peft_config": lora_config,
                "callbacks": [callback],
                **extra_trainer,
            },
        )
        original_prepare_inputs = trainer._prepare_inputs

        def measured_prepare_inputs(inputs: Mapping[str, Any]) -> Mapping[str, Any]:
            prepared = original_prepare_inputs(inputs)
            if isinstance(prepared, Mapping):
                meter.observe(prepared)
            return prepared

        # GRPO receives raw prompt strings in training_step; _prepare_inputs performs
        # rollout generation and returns the tensor masks needed for token counting.
        trainer._prepare_inputs = measured_prepare_inputs
        train_output = trainer.train()
        state = getattr(trainer, "state", None)
        completed_steps = int(getattr(state, "global_step", getattr(train_output, "global_step", 0)))
        result["completed_optimizer_steps"] = completed_steps
        result["status"] = "completed" if completed_steps == args.steps + args.warmup_steps else "incomplete"
        result["timing"] = summarize_steps(timer_rows)
        result["timing"].update({
            "warmup_optimizer_steps_requested": args.warmup_steps,
            "measured_optimizer_steps_requested": args.steps,
            "step_timer": "TrainerCallback interval from on_step_begin through on_step_end; model/tokenizer load and preprocessing excluded.",
            "measured_step_rows": timer_rows,
        })
        result["throughput"] = {
            "training_tokens_per_second": result["timing"].get("training_tokens_per_second"),
            "training_tokens_per_optimizer_step": result["timing"].get("tokens_per_optimizer_step"),
            "token_count_definition": (
                "Sum of non-padding trainer input masks over optimizer steps (gradient-accumulation microbatches combined). "
                "DPO counts chosen and rejected sequences; GRPO counts the prompt/completion masks in policy training batches."
            ),
            "note": "This is policy-training input throughput, not generated-token decode throughput. GRPO generation time is included only if it falls within the TRL step callback interval for the installed version.",
        }
        result["memory"] = _memory_result(torch, cuda_device, baseline_allocated)
        result["train_metrics"] = {
            key: value for key, value in getattr(train_output, "metrics", {}).items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        del trainer, model, tokenizer, train_dataset
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        result["status"] = classify_failure(exc)
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=18)
        if timer_rows:
            result["timing"] = summarize_steps(timer_rows)
            result["timing"]["measured_step_rows"] = timer_rows
        if torch is not None:
            try:
                state = getattr(locals().get("trainer"), "state", None)
                if state is not None:
                    result["completed_optimizer_steps"] = int(state.global_step)
                if cuda_device is not None:
                    result["memory"] = _memory_result(torch, cuda_device, baseline_allocated)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.lora_dropout < 0 or args.lora_dropout >= 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if args._worker_method:
        if args._worker_length is None or args._worker_length < 8:
            parser.error("worker length must be at least 8 tokens")
        result = run_worker(args)
        print(RESULT_MARKER + json.dumps(result, ensure_ascii=False, default=_json_default), flush=True)
        return 0
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
