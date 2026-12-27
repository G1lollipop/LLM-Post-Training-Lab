"""The front pages: their numbers match the committed result files, and their links lead somewhere."""
import json
from pathlib import Path
import posixpath
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("README.md", "ROADMAP.md", "docs/EXPERIMENTS.md")


def read(name):
    return json.loads((ROOT / "reports" / name).read_bytes())


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def row(name, start):
    lines = [line for line in text(name).splitlines() if line.startswith(start)]
    if len(lines) != 1:
        raise AssertionError(f"{name}: {len(lines)} rows start with {start}")
    return lines[0]


def change(result, digits=1):
    delta, low, high = (f"{100 * result[k]:+.{digits}f}" for k in ("delta", "low", "high"))
    return delta, low, high


def anchors(page):
    """The anchors that GitHub makes for the headings of a page."""
    found, fenced = set(), False
    for line in page.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        heading = re.match(r"#+ +(.*)", line)
        if heading and not fenced:
            title = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading[1]).strip().lower()
            found.add(re.sub(r"[^\w\- ]", "", title).replace(" ", "-"))
    return found


class NumberTests(unittest.TestCase):
    def expect(self, line, *values):
        for value in values:
            self.assertIn(value, line)

    def test_gsm8k(self):
        test, e10 = read("official_test_results.json"), read("e10_results.json")["results"]["fresh"]
        line = row("README.md", "| [Official GSM8K test]")
        runs = [m["accuracy"] for n, m in test["models"].items() if n.startswith("grpo-seed-")]
        self.assertEqual(len(runs), 5)
        for share in (test["models"]["original"]["accuracy"], test["models"]["sft-3000"]["accuracy"], sum(runs) / 5):
            self.expect(line, f"{share:.1%}")
        self.expect(line, "{} ({} to {})".format(*change(test["primary"])), "Replicated")
        self.expect(row("README.md", "| [E10]"), "{} ({} to {})".format(*change(e10)), "Replicated")
        for name, result in (("| [Official GSM8K test]", test["primary"]), ("| [E10]", e10)):
            self.expect(row("ROADMAP.md", name), "{} points".format(change(result, 2)[0]), "(95%: {1} to {2})".format(*change(result, 2)))

    def test_e11_and_e12(self):
        for page, start in (("README.md", "| [E12]"), ("ROADMAP.md", "| [E12]"), ("docs/EXPERIMENTS.md", "| [E12]")):
            data, line = read("e12_results.json"), row(page, start)
            for result in (data["primary"], data["contrasts"]["online_vs_more"]["hard"]):
                delta, low, high = change(result)
                self.expect(line, delta.lstrip("+"), f"{low} to {high}")
        tokens = read("e11_results.json")["change"]["all"]["tokens_change"]
        self.expect(row("docs/EXPERIMENTS.md", "| [E11]"), f"{tokens['value']:+.1f} tokens", f"{tokens['low']:+.1f} to {tokens['high']:+.1f}")

    def test_e13_and_e14(self):
        e13, e14 = read("e13_results.json")["sets"]["final_new/all_eight"], read("e14_results.json")
        primary = e13["grpo_minus_positive"]
        self.assertEqual(primary["verdict"], "inconclusive")
        for page in PAGES:
            for name, result in (("| [E13]", primary), ("| [E14]", e14["primary"])):
                delta, low, high = change(result)
                self.expect(row(page, name), delta, f"{low} to {high}")
            self.assertIn("inconclusive", row(page, "| [E13]").lower())
        self.expect(row("README.md", "| [E13]"), f"{e13['grpo']:.1%}", f"{e13['positive']:.1%}")
        self.expect(row("README.md", "| [E14]"), f"{e14['means']['structures']:.1%}", f"{e14['means']['examples']:.1%}")


class LinkTests(unittest.TestCase):
    def test_relative_links_and_anchors(self):
        tracked = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
        for page in PAGES:
            for target in re.findall(r"\]\(([^)\s]+)\)", text(page)):
                if re.match(r"https?:", target):
                    continue
                name, _, anchor = target.partition("#")
                name = posixpath.normpath(posixpath.join(posixpath.dirname(page), name)) if name else page    # Links start at the page.
                with self.subTest(page, link=target):
                    self.assertIn(name, tracked)
                    if anchor:
                        self.assertIn(anchor, anchors(text(name)))


if __name__ == "__main__":
    unittest.main()
