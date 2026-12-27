"""Check E2 artifacts against the SFT-3000 baseline and export aggregate scores."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import DEFAULT_MODEL, load_training_examples, select_dev_holdout
from fetch_gsm8k import DESTINATION
from preference_data import ROOT, checksum
from report_sft import compare, read_run
from report_validation import exact_mcnemar
from train_dpo import read_pairs


def report(root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    pairs, hashes, sampling = read_pairs(root / "samples", tok)
    progress = json.loads((root / "adapter/progress.json").read_bytes())
    reference = json.loads((root / "adapter/reference.json").read_bytes())
    adapter_sha = checksum(root / "adapter/adapter_model.safetensors")
    sft_sha = sampling["settings"]["sft_sha256"]
    if (progress["sampling"] != sampling or progress["adapter_sha256"] != adapter_sha
            or reference["question_hashes"] != hashes or reference["sft_sha256"] != sft_sha
            or len(reference["logps"]) != len(pairs) or progress["examples"] != len(pairs)
            or sum(step["pairs"] for step in progress["steps"]) != len(pairs)):
        raise ValueError("Preference training provenance mismatch")
    dev = select_dev_holdout(load_training_examples(DESTINATION)[0])
    results = {}
    for offset, size, baseline in [(0, 64, "results/sft/eval-3000"), (64, 192, "results/validation/3000")]:
        ref, before, previous = read_run(Path(baseline), dev, offset=offset, limit=size)
        current, after, metrics = read_run(root / f"eval{size}", dev, offset=offset, limit=size)
        adapter = current["model"]["adapter"]
        if (adapter["sha256"] != adapter_sha or adapter["reference_sha256"] != sft_sha
                or ref["model"]["adapter"]["sha256"] != sft_sha):
            raise ValueError("Evaluation adapter mismatch")
        changes = compare(ref, current, before, after)
        changes["exact_mcnemar_p"] = exact_mcnemar(changes["before_only"], changes["after_only"])
        results[str(size)] = dict(offset=offset, sft3000=previous, dpo=metrics, paired=changes)
    progress["updates"] = len(progress.pop("steps"))
    return dict(training=progress, development=results, base_weights=current["model"]["weights_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    content = json.dumps(report(args.root), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(content, file=stream)
    else:
        print(content)
