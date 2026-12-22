"""Text detectors for the E11 length analysis.

Defined on 21 December 2026 after reading 14 answer pairs and 16 capped answers, and before
counting anything. Do not tune them on the counts: e11_labels.json measures their error.
"""
import re

import numpy as np

NUMBER = r"\d[\d,]*(?:\.\d+)?|\.\d+"
_BREAK = re.compile(r"\n+|(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bMrs\.)(?<=[.!?;])[ \t]+")
_FINAL = re.compile(r"(?:^|\n)[ \t]*####[^\n]*\s*\Z")
_OPERATOR = re.compile(r"(?:[+\-−*/÷×]|(?<=\s)x(?=\s)|(?<=\d)x(?=[\d$ ])|(?<=\s)of(?=\s))\s*(?=[$(]*(?:\d|\.\d))")
_TERM = re.compile(rf"(?P<number>{NUMBER})|(?P<operator>{_OPERATOR.pattern})")
_RESULT = re.compile(rf"\s*[-−]?\s*[$€£]?\s*[-−]?\s*(?P<result>{NUMBER})")
_NAMES = {"−": "-", "×": "*", "x": "*", "of": "*", "÷": "/"}

LONGEST_CYCLE = 400     # Characters.
CYCLE_SPAN = 60         # At least three copies in a row that together cover this many characters.
TEMPLATE_REPEATS = 4    # Sentences that are at least the third use of the same wording.


def body(text):
    """The answer without its final '####' line."""
    return _FINAL.sub("", text)


def sentences(text):
    """(start, end) of each step: a line, or a sentence when a line holds several."""
    text, spans, start = body(text), [], 0
    for match in list(_BREAK.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end() if match else end
    return spans


def calculations(sentence):
    """Each written calculation as (operands and operators, result).

    A calculation is an equals sign with a number after it, and before it at least one
    operator that joins two operands. '= 12 = 12' and 'x = 5' do not count.
    """
    found, parts = [], sentence.split("=")
    for left, right in zip(parts, parts[1:]):
        result = _RESULT.match(right)
        terms = [(m.lastgroup, m.group().strip()) for m in _TERM.finditer(left)]
        first = next((i for i, (kind, _) in enumerate(terms) if kind == "operator"), None)
        if result is None or first is None:
            continue
        key = [_NAMES.get(t, t.replace(",", "")) for _, t in terms[max(first - 1, 0):]]
        found.append((" ".join(key), result["result"].replace(",", "")))
    return found


def template(sentence):
    return re.sub(r"\s+", " ", re.sub(NUMBER, "#", sentence)).strip().lower()


def cycle_end(text):
    """End of the first run of three or more identical copies that covers CYCLE_SPAN characters."""
    codes, best = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32), None
    for period in range(1, min(LONGEST_CYCLE, len(codes) // 3) + 1):
        need = max(2 * period, CYCLE_SPAN - period)
        same = np.concatenate(([0], np.cumsum(codes[period:] == codes[:-period])))
        hits = np.flatnonzero(same[need:] - same[:-need] == need) if len(same) > need else []
        if len(hits):
            end = int(hits[0]) + need + period
            best = end if best is None else min(best, end)
    return best


def loop_end(text):
    """Where the loop rule first fires, reading left to right. None if it never does.

    Exact loop: three copies in a row. Drifting loop: the same sentences with new numbers.
    """
    text = body(text)
    ends = [cycle_end(text)]
    seen, repeats = {}, 0
    for start, end in sentences(text):
        key = template(text[start:end])
        seen[key] = seen.get(key, 0) + 1
        repeats += seen[key] >= 3
        if repeats >= TEMPLATE_REPEATS:
            ends.append(end)
            break
    return min((e for e in ends if e is not None), default=None)


def measure(text):
    """Counts for one answer. A repeated calculation has the same operands and result as an earlier one."""
    spans = sentences(text)
    per_sentence = [calculations(text[a:b]) for a, b in spans]
    seen, repeated = set(), 0
    for item in (c for found in per_sentence for c in found):
        repeated += item in seen
        seen.add(item)
    return dict(steps=len(spans), calculation_steps=sum(map(bool, per_sentence)),
                calculations=sum(map(len, per_sentence)), distinct=len(seen), repeated=repeated,
                words=len(re.findall(r"[^\W\d_]{2,}", body(text))), loop=loop_end(text) is not None)
