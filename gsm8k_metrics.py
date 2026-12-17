"""Numeric answer parsing helpers for GSM8K-style exact-match evaluation."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


# Commas are accepted only as complete three-digit groups. Plain integers may
# have any number of digits, and decimals require digits on both sides of the
# decimal point.
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_NUMBER_RE = re.compile(rf"[+-]?{_NUMBER}\Z")
_ANSWER_RE = re.compile(rf"####[ \t]+(?P<number>[+-]?{_NUMBER})\Z")

# This captures a complete number-like token, including malformed grouping, so
# fallback parsing cannot silently select a valid-looking suffix of it.
_NUMBERISH_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?")


def _decimal_number(token: str) -> Decimal:
    """Parse one fully matched numeric token, rejecting malformed formatting."""
    if not _NUMBER_RE.fullmatch(token):
        raise ValueError(f"invalid numeric answer: {token!r}")
    try:
        return Decimal(token.replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError(f"invalid numeric answer: {token!r}") from exc


def _last_nonempty_line(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("answer text must be a string")
    stripped = text.strip()
    if not stripped:
        raise ValueError("answer text is empty")
    return stripped.splitlines()[-1].strip()


def parse_gold(text: str) -> Decimal:
    """Parse the final ``#### number`` line in a GSM8K gold answer.

    Raises ``ValueError`` when the text is empty, the final nonblank line does
    not use the GSM8K answer marker, or its number is malformed.
    """
    line = _last_nonempty_line(text)
    match = _ANSWER_RE.fullmatch(line)
    if match is None:
        raise ValueError("gold answer must end with a standalone '#### number' line")
    return _decimal_number(match.group("number"))


def parse_prediction(text: str) -> Decimal | None:
    """Parse a prediction only when its final nonblank line is ``#### number``.

    Malformed answers and text without the marker return ``None``.
    """
    try:
        line = _last_nonempty_line(text)
        match = _ANSWER_RE.fullmatch(line)
        if match is None:
            return None
        return _decimal_number(match.group("number"))
    except ValueError:
        return None


def _has_numeric_continuation(text: str, start: int, end: int) -> bool:
    """Check neighboring characters for a partial or ambiguous number token."""
    if start > 0:
        previous = text[start - 1]
        if previous in ",+-":
            return True
        if previous == ".":
            return True

    if end < len(text):
        following = text[end]
        if following.isalnum() or following == "_":
            return True
        if following == "," and end + 1 < len(text) and text[end + 1] in ",0123456789":
            return True
        if following in "+-":
            return True
        if following == "/":
            return True
        if following == ".":
            after_dot = text[end + 1] if end + 1 < len(text) else ""
            if after_dot.isalnum() or (after_dot and after_dot in ",.+-"):
                return True
    # Fractions are ambiguous as a single numeric answer. Ignore either side
    # of a slash even when spaces surround it, so "1 / 2" cannot yield 2.
    if text[:start].rstrip().endswith("/") or text[end:].lstrip().startswith("/"):
        return True
    return False


def parse_fallback(text: str) -> Decimal | None:
    """Return the last well-formed numeric token for diagnostic evaluation.

    Unlike :func:`parse_prediction`, this accepts numbers anywhere in the
    text. Tokens embedded in identifiers, malformed comma groups, and partial
    pieces of dotted or signed number sequences are ignored.
    """
    if not isinstance(text, str) or not text:
        return None

    last_value: Decimal | None = None
    for match in _NUMBERISH_RE.finditer(text):
        token = match.group(0)
        if _has_numeric_continuation(text, match.start(), match.end()):
            continue
        try:
            last_value = _decimal_number(token)
        except ValueError:
            continue
    return last_value

