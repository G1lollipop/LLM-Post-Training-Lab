"""Render the score chart of EXPERIMENTS.md from the recorded result files with the standard library."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    return json.loads((ROOT / name).read_bytes())


def scores():
    """Greedy strict-correct counts on the 192 primary development questions."""
    sft = read("validation_results.json")["scores"]
    runs = [
        ("Original model", sft["0"]["metrics"]),
        ("SFT, 3,000 examples", sft["3000"]["metrics"]),
        ("SFT, 7,217 examples", sft["7217"]["metrics"]),
        ("SFT-3000, then DPO", read("dpo_results.json")["development"]["192"]["dpo"]),
        ("SFT-3000, then GRPO (8 updates)", read("grpo_results.json")["development"]["192"]["grpo"]),
        ("SFT-3000, then GRPO (64 updates)",
         read("night_results.json")["development"]["192"]["metrics"]["control-64"]),
    ]
    if any(metrics["count"] != 192 for _, metrics in runs):
        raise ValueError("Expected 192 questions per run")
    return [(name, metrics["strict_correct"]) for name, metrics in runs]


def render(rows):
    left, top, step, bar, scale = 270, 92, 38, 20, 4.4
    bottom = top + step * len(rows)
    reference = dict(rows)["SFT, 3,000 examples"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{bottom + 62}" '
        f'viewBox="0 0 780 {bottom + 62}" role="img" aria-labelledby="title">',
        '<title id="title">Correct answers out of 192 development questions: '
        + "; ".join(f"{name} {value}" for name, value in rows) + "</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="#191919">',
        '<text x="24" y="34" font-size="18" font-weight="600">First runs on 192 questions: '
        'SFT gave the clearest gain</text>',
        '<text x="24" y="58" fill="#666666">Correct answers on 192 GSM8K development questions, '
        'one training run per method</text>',
    ]
    for tick in range(0, 101, 25):
        x = left + tick * scale
        parts.append(f'<path d="M{x:g} {top}V{bottom}" stroke="#e4e4e4"/>')
        parts.append(f'<text x="{x:g}" y="{bottom + 20}" fill="#666666" text-anchor="middle">{tick}</text>')
    for i, (name, value) in enumerate(rows):
        y = top + step * i + (step - bar) // 2
        end = left + value * scale
        parts.append(f'<text x="{left - 12}" y="{y + 15}" text-anchor="end">{name}</text>')
        parts.append(f'<path d="M{left} {y}H{end - 4:g}q4 0 4 4v{bar - 8}q0 4 -4 4H{left}z" fill="#257de0"/>')
        parts.append(f'<text x="{end - 10:g}" y="{y + 15}" font-weight="600" fill="#ffffff" text-anchor="end">{value}</text>')
    x = left + reference * scale
    parts.append(f'<path d="M{x:g} {top}V{bottom}" stroke="#666666" stroke-width="1.5" stroke-dasharray="6 4"/>')
    parts.append(f'<text x="{x:g}" y="{top - 8}" fill="#666666" text-anchor="middle">SFT-3000: {reference}</text>')
    parts.append(f'<text x="24" y="{bottom + 46}" fill="#666666">93 vs 86 is not statistically significant '
                 '(exact paired p = .248). The axis stops at 100 of 192.</text>')
    return "\n".join(parts + ["</g></svg>", ""])


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_summary.svg"
    output.write_text(render(scores()), encoding="utf8", newline="\n")
