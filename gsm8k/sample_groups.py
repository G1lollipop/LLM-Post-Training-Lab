"""E4: collect one frozen-policy pool for matched GRPO group-size comparisons."""
import argparse
import time
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import _atomic_json, _atomic_jsonl, _prepare_output
from preference_data import CAP, COUNT, SEED, checksum, load_policy, source
from train_grpo import TEMP, rollout

ROOT = Path("results/group-size")
SIZES = (2, 4, 8, 16)
WIDTH = max(SIZES)
PROMPTS = 4  # Keep the 64 concurrent completions used in E3.


def collect(root):
    rows, sha, digest = source()
    _prepare_output(root)
    tok, model = load_policy()
    model.requires_grad_(False)
    settings = dict(sft_sha256=sha, dataset_sha256=digest, questions=COUNT, samples=WIDTH,
                    prompt_version="v3", thinking=False, prompts_per_batch=PROMPTS,
                    seed=SEED, temperature=TEMP, top_p=1.0, top_k=0, max_new_tokens=CAP)
    _atomic_json(root / "settings.json", settings)
    files = {}
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for offset in range(0, len(rows), PROMPTS):
        batch = rows[offset:offset + PROMPTS]
        records, _ = rollout(model, tok, batch, group_size=WIDTH)
        path = root / f"batch-{offset:03d}.jsonl"
        _atomic_jsonl(path, records)
        files[path.name] = checksum(path)
        print(f"{offset + len(batch)}/{COUNT} questions, {time.perf_counter()-start:.1f} s", flush=True)
    _atomic_json(root / "summary.json", dict(files=files, settings_sha256=checksum(root / "settings.json"),
                 elapsed_s=time.perf_counter()-start, peak_allocated=torch.cuda.max_memory_allocated(),
                 peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    collect(parser.parse_args().output)
