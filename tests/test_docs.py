"""The front pages: their numbers match the committed result files, and their links lead somewhere."""
import json
from pathlib import Path
import posixpath
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("README.md", "docs/ROADMAP.md", "docs/EXPERIMENTS.md")
SQL_PAGE = "docs/sql-spider/SQL_MAIN_RESULTS.md"
LINKED = PAGES + (SQL_PAGE, "docs/README.md", "docs/REPRODUCE.md", *(f"docs/gsm8k/{name}.md" for name in (
    "E0_E1_SFT", "E2_E3_DPO_GRPO", "E4_E6_SAMPLING", "E7_E9_RESULTS", "E10_RESULTS", "OFFICIAL_TEST_RESULTS", "BENCHMARK")), "docs/sql-spider/SQL_BASELINES.md", "src/README.md", "gsm8k/README.md", "reports/README.md")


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


def section(page, start):
    """One section of a page, from its heading to the next one of the same level."""
    return re.split(r"\n## ", text(page).split(f"\n## {start}", 1)[1])[0]


def sql_tables(report):
    """The three tables of one test on the SQL page, as lists of rows, computed from its result file."""
    scores, seeds, found = report["scores"], report["seeds"], report["comparisons"]
    of = lambda arm: [100 * scores[f"s{s}-{arm}"] for s in seeds]
    mean = lambda values: sum(values) / len(values)
    models = [f"| {label} | {mean(of(arm)):.1f}% | {min(of(arm)):.1f} to {max(of(arm)):.1f} |"
              for arm, label in (("grpo", "**`grpo`**"), ("same", "**`same`**, the control"), ("sft", "`sft`"))]
    models += [f"| {label} | {100 * scores[part]:.1f}% | one model |" for part, label in (
        ("base-0", "2B-Base, untrained, 0 examples"), ("base-3", "2B-Base, untrained, 3 examples"),
        ("official-0", "Official 2B, 0 examples"), ("official-3", "Official 2B, 3 examples"))]
    by_seed = [f"| {s} | {a:.1f}% | {b:.1f}% | {c:.1f}% | {d:+.1f} |"
               for s, a, b, c, d in zip(seeds, of("sft"), of("grpo"), of("same"), (100 * x for x in found["grpo minus same"]["seed_changes"]))]
    changes = ["| {} | {} | {} to {} |".format(label, *change(found[name])) for name, label in (
        ("grpo minus same", "**`grpo` − `same`**"), ("grpo minus sft", "`grpo` − `sft`"), ("same minus sft", "`same` − `sft`"),
        ("grpo minus base-0", "`grpo` − 2B-Base, 0 examples"), ("grpo minus base-3", "`grpo` − 2B-Base, 3 examples"),
        ("grpo minus official-0", "`grpo` − official 2B, 0 examples"), ("grpo minus official-3", "`grpo` − official 2B, 3 examples"))]
    return models, by_seed, changes


def sql_tools(report):
    """Rows about second queries: shares of all questions, the mean over the seeds for a trained arm."""
    use, seeds = report["tool_use"], report["seeds"]
    names = [(f"`{a}`", [f"s{s}-{a}" for s in seeds]) for a in ("sft", "grpo", "same")]
    names += [(label, [part]) for part, label in (("base-0", "2B-Base, 0 examples"), ("base-3", "2B-Base, 3 examples"),
                                                  ("official-0", "Official 2B, 0 examples"), ("official-3", "Official 2B, 3 examples"))]
    share = lambda key, parts: 100 * sum(use[key][p] for p in parts) / len(parts)
    return [f"| {label} | " + " | ".join(f"{share(key, parts):.1f}%" for key in ("first_query_failed", "then_tried_another", "then_right")) + " |" for label, parts in names]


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
            self.expect(row("docs/ROADMAP.md", name), "{} points".format(change(result, 2)[0]), "(95%: {1} to {2})".format(*change(result, 2)))

    def test_e11_and_e12(self):
        for page, start in (("README.md", "| [E12]"), ("docs/ROADMAP.md", "| [E12]"), ("docs/EXPERIMENTS.md", "| [E12]")):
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

    def test_main_sql_tables(self):
        for name, start in (("sql_main_results.json", "Main test"), ("sql_main_held_out_results.json", "Second test")):
            report, part = read(name), section(SQL_PAGE, start)
            for table in sql_tables(report):
                self.assertIn("\n".join(table), part)
            self.assertIn("\n".join(sql_tools(report)), section(SQL_PAGE, "Tool use"))
            self.assertIn(f"{report['questions']:,} questions", part)
            scores, main = report["scores"], report["comparisons"]["grpo minus same"]
            self.assertIn(main["verdict"], part)
            gaps = [scores[f"s{s}-grpo"] - scores[f"s{s}-same"] for s in report["seeds"]]
            self.assertAlmostEqual(sum(gaps) / len(gaps), main["delta"], places=9)

    def test_main_sql_headline(self):
        result = read("sql_main_results.json")["comparisons"]["grpo minus same"]
        delta, low, high = change(result)
        for page, start in (("README.md", "| [Main SQL experiment]"), ("docs/ROADMAP.md", "| [Main SQL experiment]"), ("docs/EXPERIMENTS.md", "| [Main SQL experiment]")):
            self.expect(row(page, start), delta, f"{low} to {high}")
            self.assertIn(result["verdict"], row(page, start).lower())
        self.expect(section(SQL_PAGE, "Answer"), delta, f"{low} to {high}", result["verdict"])

    def test_main_sql_text(self):
        report, page = read("sql_main_results.json"), text(SQL_PAGE)
        scores, seeds, found = report["scores"], report["seeds"], report["comparisons"]
        mean = lambda arm: 100 * sum(scores[f"s{s}-{arm}"] for s in seeds) / len(seeds)
        main, hours = found["grpo minus same"], report["compute"]["hours"]
        self.assertTrue(all(c < 0 for c in main["seed_changes"]))    # "All five seeds are below their control."
        for name in ("grpo minus base-3", "grpo minus official-3"):
            delta, low, high = change(found[name])
            for part in (section(SQL_PAGE, "Answer"), section("README.md", "The main SQL experiment")):
                self.expect(part, delta.lstrip("+"), f"({low} to {high})")
        self.expect(row("README.md", "| [Main SQL experiment]"), f"{mean('grpo'):.1f}% after GRPO", f"{mean('same'):.1f}% after more SFT")
        self.expect(section("README.md", "The main SQL experiment"), f"{hours['grpo'] / hours['same']:.1f} times")
        counts = lambda arm: [report["details"][f"s{s}-{arm}"]["errors"]["wrong: only by the official score"] for s in seeds]
        wrong = lambda arm: (sum(counts(arm)) / len(seeds), min(counts(arm)), max(counts(arm)))
        self.assertEqual([s for s, a, b in zip(seeds, counts("grpo"), counts("same")) if a < b], [203])
        gaps = [found[f"share of the gap to the official model, {n} examples"] for n in (0, 3)]
        self.expect(section(SQL_PAGE, "Main test"), "{:+.1f} to {:+.1f}".format(100 * main["low90"], 100 * main["high90"]),
                    f"{gaps[0]:.1f} times the gap", f"{gaps[1]:.1f} times the gap",
                    f"{mean('same') - 100 * scores['base-3']:.1f} points above", f"{mean('same') - 100 * scores['official-3']:.1f} above",
                    "{:.0f} answers per `grpo` seed ({} to {})".format(*wrong("grpo")), "it was {:.0f} ({} to {})".format(*wrong("same")))
        self.expect(section("README.md", "Highlights"), *(f"{100 * scores[part]:.1f}%" for part in ("base-0", "base-3", "official-3")),
                    *(f"{mean(arm):.1f}% after" for arm in ("sft", "grpo")), f"{mean('same'):.1f}% after more SFT", "{} points ({} to {})".format(*change(main)))
        self.expect(section(SQL_PAGE, "Tool use"), "{} points ({} to {})".format(*change(report["tool_use"]["then_right_grpo_minus_same"])))
        shift = report["number_formats"]
        self.expect(page, *(f"{100 * shift['grpo_minus_same'][k]:+.1f}" for k in ("float32", "bfloat16")), f"{abs(100 * shift['shift']):.1f} point")

    def test_untrained_references_are_those_of_the_second_test(self):
        parts, scores = read("sql_baselines_results.json")["parts"], read("sql_main_held_out_results.json")["scores"]
        self.assertEqual({p: x["score"] for p, x in parts.items()}, {p: scores[p] for p in parts})

    def test_main_sql_compute_and_retries(self):
        training, retries = read("sql_main_training.json"), read("sql_main_retries.json")
        hours, models = training["hours"], retries["models"]
        for arm in ("grpo", "same"):
            self.assertAlmostEqual(hours[arm], read("sql_main_results.json")["compute"]["hours"][arm])
            self.assertAlmostEqual(hours[arm], sum(r["hours"] for n, r in training["runs"].items() if n.endswith("-" + arm)))
        part = section(SQL_PAGE, "Compute")
        self.expect(part, *(f"{h:.1f}" for h in hours.values()), f"{hours['grpo'] / hours['same']:.1f} times")
        for arm in hours:
            self.expect(part, f"{max(r['reserved_gib'] for n, r in training['runs'].items() if n.endswith('-' + arm)):.1f} GiB")
        untrained = [models[m] for m in ("base-0", "base-3", "official-0", "official-3")]
        again = lambda rows: (sum(r["further_after_error"] for r in rows), sum(r["first_error"] for r in rows))
        seeds = [retries["sampled_in_grpo"][f"s{s}"] for s in (201, 202, 203, 204)]
        self.assertEqual((again(seeds)[0], again([models["s205-grpo"]])), (1, (102, 102)))
        start = retries["start_of_grpo_s205"]
        self.assertEqual(start["first_update"]["further_after_error"], 1)
        self.expect(section(SQL_PAGE, "Why the models do not try again"), "{further_after_error} in the first eight, after {first_error} errors".format(**start["first_8_updates"]))
        repaired, last = models["s205-grpo"], retries["last_output_of_wrong"]["grpo"]
        self.expect(section(SQL_PAGE, "Why the models do not try again"), "{} of {} errors".format(*again(untrained)), "{} of {}".format(*again([models["sft"]])),
                    f"only {sum(r['further_after_error_other_text'] for r in untrained)} of them tried", f"{repaired['further_after_error'] - repaired['further_after_error_other_text']} of these only repeated",
                    f"{again(seeds)[1]:,} episodes", f"{sum(retries['supervised_examples'][a] for a in ('sft', 'same')):,} supervised",
                    f"repaired only {repaired['further_after_error_correct']} of them", f"{100 * repaired['further_after_error_correct'] / repaired['episodes']:.1f} points",
                    f"{100 * (last['error'] + last['empty']) / models['grpo']['episodes']:.1f} points",
                    f"{retries['first_errors_of_grpo']['no such column']} of {models['grpo']['first_error']}")


class LinkTests(unittest.TestCase):
    def test_relative_links_and_anchors(self):
        tracked = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
        for page in LINKED:
            for target in re.findall(r"\]\(([^)\s]+)\)", text(page)):
                if re.match(r"https?:", target):
                    continue
                name, _, anchor = target.partition("#")
                name = posixpath.normpath(posixpath.join(posixpath.dirname(page), name)) if name else page    # Links start at the page.
                with self.subTest(page, link=target):
                    self.assertTrue(name in tracked or any(t.startswith(name + "/") for t in tracked))    # A file or a folder.
                    if anchor:
                        self.assertIn(anchor, anchors(text(name)))


if __name__ == "__main__":
    unittest.main()
