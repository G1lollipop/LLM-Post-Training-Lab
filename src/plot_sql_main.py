"""Render the score chart of the main SQL experiment from its committed result file with the standard library.

    python src/plot_sql_main.py [FILE.svg]
"""
import json
from pathlib import Path
import sys

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ARMS = (("sft", "SFT, the common start"), ("same", "SFT, then more SFT (control)"), ("grpo", "SFT, then GRPO"))
REFERENCES = (("base-0", "2B-Base, no examples"), ("base-3", "2B-Base, 3 examples"),
              ("official-0", "Official 2B, no examples"), ("official-3", "Official 2B, 3 examples"))
INK, SOFT, GRID, BLUE, GREY = "#191919", "#666666", "#e4e4e4", "#257de0", "#8a8a8a"


def rows(report):
    """Label, scores of the seeds in percent (one for a model without training), and whether this project trained it."""
    scores = report["scores"]
    return ([(label, [100 * scores[part]], False) for part, label in REFERENCES]
            + [(label, [100 * scores[f"s{seed}-{arm}"] for seed in report["seeds"]], True) for arm, label in ARMS])


def render(report):
    left, top, step, scale = 270, 88, 36, 4.6
    lines = rows(report)
    bottom = top + step * len(lines)
    mean = lambda values: sum(values) / len(values)
    main = report["comparisons"]["grpo minus same"]
    delta, low, high = (f"{100 * main[k]:+.1f}" for k in ("delta", "low", "high"))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{bottom + 66}" viewBox="0 0 780 {bottom + 66}" role="img" aria-labelledby="title">',
        f'<title id="title">Correct answers on Spider dev, {report["questions"]:,} questions: '
        + "; ".join(f"{label} {mean(values):.1f}%" for label, values, _ in lines) + "</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<g font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="14" fill="{INK}">',
        f'<text x="24" y="34" font-size="18" font-weight="600">Spider dev: GRPO minus the control is {delta} points ({low} to {high})</text>',
        f'<text x="24" y="58" fill="{SOFT}">Correct answers in percent, {report["questions"]:,} questions. Bar: mean. Dots: the five seeds. Blue: trained here</text>',
    ]
    for tick in range(0, 101, 20):
        x = left + tick * scale
        parts.append(f'<path d="M{x:g} {top - 8}V{bottom}" stroke="{GRID}"/>')
        parts.append(f'<text x="{x:g}" y="{bottom + 20}" fill="{SOFT}" text-anchor="middle">{tick}</text>')
    for i, (label, values, trained) in enumerate(lines):
        y, end = top + step * i + 4, left + mean(values) * scale
        parts.append(f'<text x="{left - 12}" y="{y + 15}" text-anchor="end">{label}</text>')
        parts.append(f'<path d="M{left} {y}H{end - 4:.1f}q4 0 4 4v12q0 4 -4 4H{left}z" fill="{BLUE if trained else GREY}"/>')
        if trained:
            parts += [f'<circle cx="{left + v * scale:.1f}" cy="{y + 10}" r="4" fill="{INK}" stroke="#ffffff" stroke-width="1.5"/>' for v in values]
        parts.append(f'<text x="{left + max(values) * scale + 12:.1f}" y="{y + 15}" font-weight="600">{mean(values):.1f}</text>')
    parts.append(f'<text x="24" y="{bottom + 48}" fill="{SOFT}">Range in the title: 95% interval over databases and seeds. GRPO used {report["compute"]["hours"]["grpo"] / report["compute"]["hours"]["same"]:.0f} times '
                 'the T4 time of the control.</text>')
    return "\n".join(parts + ["</g></svg>", ""])


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else REPORTS / "sql_main_results.svg"
    output.write_text(render(json.loads((REPORTS / "sql_main_results.json").read_bytes())), encoding="utf8", newline="\n")
