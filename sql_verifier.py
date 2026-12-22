"""Read-only, CPU-only SQLite execution verifier and JSON test-suite runner.

This module evaluates a candidate SQL query against a gold SQL query across
one or more isolated SQLite database instances using only the Python standard
library.

Defense-in-depth read-only enforcement
--------------------------------------
1. A lexical SQL tokenizer strips comments and literals, rejects empty or
   multi-statement strings, and requires a single top-level read query
   (``SELECT``, ``VALUES``, or ``WITH ... SELECT`` / ``VALUES``).
2. In-memory databases are created fresh for every query execution from
   ``schema_sql`` and ``seed_sql`` and then locked down with
   ``PRAGMA trusted_schema = OFF``, ``PRAGMA query_only = ON``,
   ``enable_load_extension(False)`` (when available), and a strict
   ``conn.set_authorizer`` allowlist permitting only ``SELECT``, ``READ``
   (on ``main``, ``temp``, or unnamed CTEs), ``RECURSIVE``, and non-blocked
   ``FUNCTION`` calls. File-backed databases passed via ``db_path`` are opened
   with read-only SQLite URI mode (``?mode=ro``) and locked down the same way.
3. Wall-clock timeouts use ``conn.set_progress_handler`` with
   ``time.monotonic()``, SQLite engine limits are applied via
   ``Connection.setlimit`` when available (Python 3.11+) for
   ``SQLITE_LIMIT_LENGTH``, ``SQLITE_LIMIT_SQL_LENGTH``,
   ``SQLITE_LIMIT_ATTACHED``, and ``SQLITE_LIMIT_LIKE_PATTERN_LENGTH``, input
   SQL byte length is checked against ``max_sql_length`` before tokenization,
   and materialized result sizes are capped by both ``max_rows`` (fetching at
   most ``max_rows + 1`` rows) and ``max_bytes``.

Outcome flag semantics
----------------------
Each per-DB result exposes ``syntax_valid``, ``execution_ok``, ``result_match``,
``error_type``, and ``error_message``:

- ``none``: ``(True, True, True)`` -- matched gold result.
- ``syntax_error``: ``(False, False, False)`` -- empty SQL, oversized input
  SQL exceeding ``max_sql_length``, unterminated literal/comment, incomplete
  input, unrecognized token, or SQLite syntax error.
- ``forbidden_statement``: ``(False, False, False)`` -- non-read-only SQL
  command, blocked pragma/DDL/DML, or blocked function call.
- ``multiple_statements``: ``(False, False, False)`` -- more than one
  statement or extra semicolon separator.
- ``missing_schema``: ``(True, False, False)`` -- parsed by SQLite, but
  references a missing table, view, column, function, or ambiguous column.
- ``runtime_error``: ``(True, False, False)`` -- other SQLite runtime error.
- ``timeout``: ``(True, False, False)`` -- exceeded wall-clock timeout.
- ``result_too_large``: ``(True, False, False)`` -- exceeded ``max_rows`` or
  ``max_bytes``.
- ``gold_error``: ``(cand_syntax_valid, cand_execution_ok, False)`` -- gold SQL
  failed, timed out, or overflowed on this database. Gold failure and candidate
  failure are never treated as a match.
- ``schema_mismatch``: ``(True, True, False)`` -- column count (arity) differs
  from gold (checked via ``cursor.description`` even on 0-row results).
- ``value_mismatch``: ``(True, True, False)`` -- same arity, but canonicalized
  row multisets differ.
- ``order_mismatch``: ``(True, True, False)`` -- ``order_sensitive=True`` and
  the row multiset matches gold, but row ordering differs.

Known SQLite limitations and trust boundaries
---------------------------------------------
- ``schema_sql`` and ``seed_sql`` run as scripts before connection lockdown
  and before the query timeout deadline starts. Callers must pass trusted
  setup SQL only.
- ``Connection.setlimit`` is applied when available (Python 3.11+) for
  ``SQLITE_LIMIT_LENGTH``, ``SQLITE_LIMIT_SQL_LENGTH``,
  ``SQLITE_LIMIT_ATTACHED``, and ``SQLITE_LIMIT_LIKE_PATTERN_LENGTH``; older
  Python builds fall back to pre-tokenization ``max_sql_length`` checks, the
  authorizer, progress handler, and post-fetch ``max_rows``/``max_bytes`` caps.
- ``set_progress_handler`` fires cooperatively between SQLite VM instructions,
  not inside a single C-level function call (for example a pathological
  ``LIKE`` pattern or large ``replace()`` call).
- Fetched chunks materialize before the Python byte cap inspects them, and
  result comparison runs after the query deadline.
- Engine limits alone do not guarantee hard process CPU or memory bounds; for
  untrusted adversarial workloads in production, run execution inside an
  OS-level time- and memory-limited subprocess.
- ``sqlite3_prepare_v2()`` combines parsing and schema binding and reports both
  as ``SQLITE_ERROR`` (code 1). Therefore ``missing_schema`` vs
  ``syntax_error`` vs ``runtime_error`` is classified using SQLite's standard
  error message patterns (including ``"incomplete input"`` and
  ``"unrecognized token:"`` as ``syntax_error``).
- ``db_path`` uses URI ``?mode=ro`` to prevent writes from this connection,
  though an external process could still modify the underlying file or WAL
  concurrently.
- ``VerificationResult.visible_summary()`` is a projection only: passing
  ``hidden_dbs`` to ``verify_sql()`` still executes them. Training-time
  callers should pass ``visible_dbs`` only and reserve ``hidden_dbs`` for
  evaluation.

Comparison semantics
--------------------
- Column names and aliases are ignored; column count (arity) is strictly
  enforced.
- ``order_sensitive=False`` (default) uses duplicate-preserving multiset
  comparison. ``order_sensitive=True`` requires identical row order.
- ``None`` (``NULL``), numbers, ``str`` (case- and whitespace-sensitive), and
  ``bytes`` (``BLOB``) carry distinct type tags so ``NULL``, ``0``, ``''``,
  ``'0'``, and ``b''`` never collide.
- Integers and floats compare numerically with configurable tolerance
  (default ``rel_tol=1e-9, abs_tol=1e-9``), so ``1`` equals ``1.0`` and minor
  floating-point drift matches. When both tolerances are ``0.0``, integer pairs
  and all finite integral floats (including values above ``2**53``) normalize
  to exact integer keys and compare with full precision. When tolerances are
  non-zero, ``math.isclose`` applies to float comparisons (so distinct large
  integral floats such as ``9007199254740994.0`` and ``9007199254740996.0``
  match under default ``rel_tol=1e-9``), while ``int``/``int`` pairs and
  ``int`` vs ``float`` comparisons with ``abs(int) > 2**53`` remain exact.
  ``-0.0`` normalizes to ``0.0``; ``NaN`` matches ``NaN``; ``+inf`` and
  ``-inf`` are distinct.
- For core ``INTEGER``, ``TEXT``, and ``NULL`` workloads requiring exact typed
  multiset comparison, pass ``VerifierConfig(float_rel_tol=0.0, float_abs_tol=0.0)``.
- Multiset matching runs an exact O(N) Counter pass first. When exact counts
  differ and tolerances are non-zero, full numeric groups sharing an identical
  non-numeric cell signature are checked in aligned order first, then reduced
  by isolating exact-count keys unreachable via ``_rows_equal`` from any
  differing key (avoiding both chaining/re-pairing false negatives and blowing
  up bipartite matching with distant identical rows). The active component is
  checked by sorted pairing and, up to 200 active rows, exact bipartite
  matching.

JSON test-case format
---------------------
A JSON file may be either a top-level array of case objects or an object with a
``"cases"`` array. Each case object requires:

- ``schema_sql`` (``str``): ``CREATE TABLE`` statements (may be ``""`` only if
  every database entry provides ``db_path``).
- ``databases`` (``list``): dataset entries; each entry is either a ``str``
  (treated as ``seed_sql`` with ``is_hidden=False``) or an object with
  ``seed_sql`` (``str``) or ``db_path`` (``str``), plus optional ``id`` /
  ``db_id`` (``str``), ``schema_sql`` (``str`` override), and ``is_hidden``
  (``bool``, default ``False``).
- ``gold_sql`` (``str``): non-empty reference query.
- ``candidate_sql`` (``str``): query to verify (may be ``""`` for negative
  syntax-error tests).
- ``expected_correct`` (``bool``): strict boolean expectation.
- ``reason`` (``str``): concise explanation of the test case.

Optional case fields:

- ``hidden_databases`` (``list``): additional dataset entries forced to
  ``is_hidden=True`` (explicit ``is_hidden=False`` here raises ``ValueError``).
- ``order_sensitive`` (``bool``, default ``False``): strict boolean.
- ``id`` (``str``): case identifier (defaults to ``case_<index>``).
- ``category`` (``str``): label for grouping (defaults to ``uncategorized``).

At least one database entry must exist across ``databases`` and
``hidden_databases``. Malformed JSON or invalid/missing required fields raise
``ValueError`` loudly.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Callable, Sequence


SQLITE_AUTH_ERROR_CODE = getattr(sqlite3, "SQLITE_AUTH", 23)
SQLITE_INTERRUPT_ERROR_CODE = getattr(sqlite3, "SQLITE_INTERRUPT", 9)
SQLITE_TOOBIG_ERROR_CODE = getattr(sqlite3, "SQLITE_TOOBIG", 18)

DEFAULT_MAX_SQL_LENGTH = 100_000
_MAX_LIKE_PATTERN_LENGTH = 4_096

_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    code
    for name in ("SQLITE_SELECT", "SQLITE_READ", "SQLITE_FUNCTION", "SQLITE_RECURSIVE")
    if (code := getattr(sqlite3, name, None)) is not None
)

_SQLITE_READ = getattr(sqlite3, "SQLITE_READ", 20)
_SQLITE_FUNCTION = getattr(sqlite3, "SQLITE_FUNCTION", 31)

_ALLOWED_READ_DBS = frozenset((None, "", "main", "temp"))

_BLOCKED_FUNCTIONS = frozenset(
    (
        "load_extension",
        "fts3_tokenizer",
        "randomblob",
        "zeroblob",
        "printf",
        "format",
        "edit",
        "writefile",
        "readfile",
    )
)

_ALLOWED_START_KEYWORDS = frozenset(("SELECT", "WITH", "VALUES"))
_ALLOWED_WITH_MAIN_KEYWORDS = frozenset(("SELECT", "VALUES"))

_FORBIDDEN_KEYWORDS = frozenset(
    (
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "CREATE",
        "DROP",
        "ALTER",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "EXPLAIN",
        "BEGIN",
        "COMMIT",
        "END",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
    )
)

_MISSING_SCHEMA_PREFIXES = (
    "no such table:",
    "no such column:",
    "no such view:",
    "no such index:",
    "no such trigger:",
    "no such function:",
    "no such module:",
    "no such collation sequence:",
    "ambiguous column name:",
)

_MISSING_SCHEMA_SUBSTRINGS = ("has no column named",)

_EXACT_FLOAT_INT_LIMIT = 1 << 53
_MAX_BIPARTITE_GROUP_SIZE = 200
_MAX_BFS_CHECKS = 200_000
_FETCH_CHUNK_SIZE = 256

EXECUTION_ERROR_TYPES = frozenset(
    (
        "syntax_error",
        "forbidden_statement",
        "multiple_statements",
        "missing_schema",
        "runtime_error",
        "timeout",
        "result_too_large",
        "gold_error",
    )
)


@dataclass(frozen=True)
class VerifierConfig:
    """Resource limits and numeric comparison tolerances for SQL verification."""

    timeout_seconds: float = 1.0
    max_rows: int = 10_000
    max_bytes: int = 10 * 1024 * 1024
    max_sql_length: int = DEFAULT_MAX_SQL_LENGTH
    progress_steps: int = 10_000
    float_rel_tol: float = 1e-9
    float_abs_tol: float = 1e-9

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        if isinstance(self.max_rows, bool) or not isinstance(self.max_rows, int) or self.max_rows < 1:
            raise ValueError("max_rows must be an integer >= 1")
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int) or self.max_bytes < 1:
            raise ValueError("max_bytes must be an integer >= 1")
        if (
            isinstance(self.max_sql_length, bool)
            or not isinstance(self.max_sql_length, int)
            or self.max_sql_length < 1
        ):
            raise ValueError("max_sql_length must be an integer >= 1")
        if (
            isinstance(self.progress_steps, bool)
            or not isinstance(self.progress_steps, int)
            or self.progress_steps < 1
        ):
            raise ValueError("progress_steps must be an integer >= 1")
        if (
            isinstance(self.float_rel_tol, bool)
            or not isinstance(self.float_rel_tol, (int, float))
            or not math.isfinite(self.float_rel_tol)
            or self.float_rel_tol < 0
        ):
            raise ValueError("float_rel_tol must be a non-negative finite number")
        if (
            isinstance(self.float_abs_tol, bool)
            or not isinstance(self.float_abs_tol, (int, float))
            or not math.isfinite(self.float_abs_tol)
            or self.float_abs_tol < 0
        ):
            raise ValueError("float_abs_tol must be a non-negative finite number")


@dataclass(frozen=True)
class DatabaseSpec:
    """Specification for one SQLite database instance."""

    db_id: str
    schema_sql: str = ""
    seed_sql: str = ""
    db_path: str | None = None
    is_hidden: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.db_id, str) or not self.db_id.strip():
            raise ValueError("db_id must be a non-empty string")
        if not isinstance(self.schema_sql, str):
            raise ValueError("schema_sql must be a string")
        if not isinstance(self.seed_sql, str):
            raise ValueError("seed_sql must be a string")
        if not isinstance(self.is_hidden, bool):
            raise ValueError("is_hidden must be a boolean")
        if self.db_path is not None:
            if not isinstance(self.db_path, str) or not self.db_path.strip():
                raise ValueError("db_path must be a non-empty string when provided")
            if self.schema_sql.strip() or self.seed_sql.strip():
                raise ValueError(
                    f"database {self.db_id!r} cannot specify both db_path and schema_sql/seed_sql"
                )
        elif not self.schema_sql.strip():
            raise ValueError(f"database {self.db_id!r} requires non-empty schema_sql or db_path")


@dataclass(frozen=True)
class _Token:
    kind: str  # "word", "semicolon", "lparen", "rparen", "comma", "other"
    value: str


@dataclass(frozen=True)
class _ExecutionOutcome:
    syntax_valid: bool
    execution_ok: bool
    error_type: str
    error_message: str
    column_count: int | None
    rows: tuple[tuple[Any, ...], ...]
    elapsed_ms: float


@dataclass(frozen=True)
class DBCheckResult:
    """Verification outcome for one database instance."""

    db_id: str
    is_hidden: bool
    syntax_valid: bool
    execution_ok: bool
    result_match: bool
    error_type: str
    error_message: str
    gold_row_count: int | None
    candidate_row_count: int | None
    is_empty_result: bool | None
    gold_error_type: str | None
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationResult:
    """Aggregated verification result keeping visible and hidden splits separate."""

    visible_passed: bool | None
    hidden_passed: bool | None
    all_passed: bool
    syntax_valid: bool
    execution_ok: bool
    result_match: bool
    error_type: str
    error_message: str
    visible_syntax_valid: bool | None
    visible_execution_ok: bool | None
    visible_error_type: str | None
    hidden_syntax_valid: bool | None
    hidden_execution_ok: bool | None
    hidden_error_type: str | None
    visible_results: tuple[DBCheckResult, ...]
    hidden_results: tuple[DBCheckResult, ...]

    def visible_summary(self) -> dict[str, Any]:
        """Return only visible-split outcomes with zero hidden-split information."""
        return {
            "visible_passed": self.visible_passed,
            "syntax_valid": self.visible_syntax_valid,
            "execution_ok": self.visible_execution_ok,
            "error_type": self.visible_error_type,
            "databases": [r.to_dict() for r in self.visible_results],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "visible_passed": self.visible_passed,
            "hidden_passed": self.hidden_passed,
            "all_passed": self.all_passed,
            "syntax_valid": self.syntax_valid,
            "execution_ok": self.execution_ok,
            "result_match": self.result_match,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "visible_syntax_valid": self.visible_syntax_valid,
            "visible_execution_ok": self.visible_execution_ok,
            "visible_error_type": self.visible_error_type,
            "hidden_syntax_valid": self.hidden_syntax_valid,
            "hidden_execution_ok": self.hidden_execution_ok,
            "hidden_error_type": self.hidden_error_type,
            "visible_results": [r.to_dict() for r in self.visible_results],
            "hidden_results": [r.to_dict() for r in self.hidden_results],
        }


@dataclass(frozen=True)
class TestCase:
    """One labeled SQL verification test case loaded from JSON."""

    case_id: str
    category: str
    schema_sql: str
    visible_dbs: tuple[DatabaseSpec, ...]
    hidden_dbs: tuple[DatabaseSpec, ...]
    gold_sql: str
    candidate_sql: str
    expected_correct: bool
    reason: str
    order_sensitive: bool = False


@dataclass(frozen=True)
class CaseResult:
    """Outcome of running a single :class:`TestCase`."""

    case_id: str
    category: str
    expected_correct: bool
    actual_correct: bool
    matched_expected: bool
    reason: str
    result: VerificationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case_id,
            "category": self.category,
            "expected_correct": self.expected_correct,
            "actual_correct": self.actual_correct,
            "matched_expected": self.matched_expected,
            "reason": self.reason,
            "result": self.result.to_dict(),
        }


@dataclass(frozen=True)
class SuiteReport:
    """Aggregate report returned by :func:`run_test_suite`."""

    total: int
    matched_expected: int
    false_positives: int
    false_negatives: int
    timeouts: int
    errors: int
    gold_errors: int
    hidden_only_failures: int
    case_results: tuple[CaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "matched_expected": self.matched_expected,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "timeouts": self.timeouts,
            "errors": self.errors,
            "gold_errors": self.gold_errors,
            "hidden_only_failures": self.hidden_only_failures,
            "cases": [c.to_dict() for c in self.case_results],
        }


class _ResultTooLargeError(Exception):
    """Raised when materialized query output exceeds max_rows or max_bytes."""


class _QueryTimeoutError(Exception):
    """Raised when query execution exceeds the wall-clock deadline."""


def _is_word_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_" or ord(ch) >= 128


def _is_word_part(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "$") or ord(ch) >= 128


def _tokenize_sql(sql: str) -> list[_Token]:
    """Tokenize SQLite SQL, skipping whitespace and comments.

    Raises ``ValueError`` for unterminated comments, string literals, or
    quoted identifiers.
    """
    tokens: list[_Token] = []
    n = len(sql)
    i = 0

    while i < n:
        ch = sql[i]

        if ch.isspace():
            i += 1
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline = sql.find("\n", i + 2)
            i = n if newline == -1 else newline + 1
            continue

        # Block comment: /* ... */ (non-nested in SQLite)
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                raise ValueError("unterminated block comment")
            i = end + 2
            continue

        # Single-quoted string literal or double-quoted/backtick identifier
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                label = "string literal" if quote == "'" else "quoted identifier"
                raise ValueError(f"unterminated {label}")
            tokens.append(_Token("other", sql[i:j]))
            i = j
            continue

        # Bracket-quoted identifier: [...]
        if ch == "[":
            end = sql.find("]", i + 1)
            if end == -1:
                raise ValueError("unterminated bracket identifier")
            tokens.append(_Token("other", sql[i : end + 1]))
            i = end + 1
            continue

        if ch == ";":
            tokens.append(_Token("semicolon", ";"))
            i += 1
            continue
        if ch == "(":
            tokens.append(_Token("lparen", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Token("rparen", ")"))
            i += 1
            continue
        if ch == ",":
            tokens.append(_Token("comma", ","))
            i += 1
            continue

        if _is_word_start(ch):
            j = i + 1
            while j < n and _is_word_part(sql[j]):
                j += 1
            tokens.append(_Token("word", sql[i:j]))
            i = j
            continue

        tokens.append(_Token("other", ch))
        i += 1

    return tokens


def _skip_parenthesized(tokens: Sequence[_Token], start: int) -> int:
    """Return the index immediately after the balanced ')' matching tokens[start]."""
    depth = 0
    for idx in range(start, len(tokens)):
        if tokens[idx].kind == "lparen":
            depth += 1
        elif tokens[idx].kind == "rparen":
            depth -= 1
            if depth == 0:
                return idx + 1
    return len(tokens)


def _with_main_keyword(tokens: Sequence[_Token]) -> str | None:
    """Return the uppercase keyword starting the main body after WITH CTEs."""
    n = len(tokens)
    idx = 1
    if idx < n and tokens[idx].kind == "word" and tokens[idx].value.upper() == "RECURSIVE":
        idx += 1

    while idx < n:
        # Skip CTE name (word or quoted identifier)
        if tokens[idx].kind not in ("word", "other"):
            return None
        idx += 1

        # Optional column list: (c1, c2, ...)
        if idx < n and tokens[idx].kind == "lparen":
            idx = _skip_parenthesized(tokens, idx)

        if idx >= n or tokens[idx].kind != "word" or tokens[idx].value.upper() != "AS":
            return None
        idx += 1

        # Optional [NOT] MATERIALIZED
        if idx < n and tokens[idx].kind == "word" and tokens[idx].value.upper() == "NOT":
            idx += 1
        if idx < n and tokens[idx].kind == "word" and tokens[idx].value.upper() == "MATERIALIZED":
            idx += 1

        if idx >= n or tokens[idx].kind != "lparen":
            return None
        idx = _skip_parenthesized(tokens, idx)

        if idx < n and tokens[idx].kind == "comma":
            idx += 1
            continue
        break

    if idx < n and tokens[idx].kind == "word":
        return tokens[idx].value.upper()
    return None


def validate_sql(
    sql: str,
    *,
    max_sql_length: int = DEFAULT_MAX_SQL_LENGTH,
) -> tuple[bool, str, str]:
    """Validate that *sql* is a single read-only SQLite query.

    Returns ``(is_valid, error_type, error_message)``. When valid, returns
    ``(True, "none", "")``.
    """
    if not isinstance(sql, str):
        return False, "syntax_error", "SQL must be a string"

    sql_bytes = len(sql.encode("utf-8", errors="surrogatepass"))
    if sql_bytes > max_sql_length:
        return (
            False,
            "syntax_error",
            f"SQL statement exceeds max_sql_length limit of {max_sql_length} bytes",
        )

    try:
        tokens = _tokenize_sql(sql)
    except ValueError as exc:
        return False, "syntax_error", str(exc)

    if not tokens:
        return False, "syntax_error", "Empty SQL statement"

    # Split statements on top-level semicolons (no top-level semicolons are
    # valid inside SQLite expressions/subqueries).
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    semicolon_count = 0
    for tok in tokens:
        if tok.kind == "semicolon":
            semicolon_count += 1
            if current:
                statements.append(current)
                current = []
        else:
            current.append(tok)
    if current:
        statements.append(current)

    if not statements:
        return False, "syntax_error", "Empty SQL statement"
    if len(statements) > 1 or semicolon_count > 1:
        return False, "multiple_statements", "Only a single SQL statement is allowed"
    if semicolon_count == 1 and tokens[-1].kind != "semicolon":
        return False, "syntax_error", "Unexpected leading semicolon"

    stmt = statements[0]
    first = stmt[0]
    if first.kind != "word":
        return False, "syntax_error", f"Query must start with SELECT, WITH, or VALUES (got {first.value!r})"

    keyword = first.value.upper()
    if keyword in _FORBIDDEN_KEYWORDS:
        return False, "forbidden_statement", f"Statement type {keyword} is not allowed"
    if keyword not in _ALLOWED_START_KEYWORDS:
        return False, "syntax_error", f"Unsupported starting keyword: {keyword}"

    if keyword == "WITH":
        main_keyword = _with_main_keyword(stmt)
        if main_keyword in _FORBIDDEN_KEYWORDS:
            return (
                False,
                "forbidden_statement",
                f"WITH statement body {main_keyword} is not allowed",
            )
        if main_keyword is not None and main_keyword not in _ALLOWED_WITH_MAIN_KEYWORDS:
            return (
                False,
                "syntax_error",
                f"Unsupported WITH statement body keyword: {main_keyword}",
            )

    return True, "none", ""


def _read_only_authorizer(
    action_code: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    source: str | None,
) -> int:
    """SQLite authorizer allowing only safe read-only operations."""
    if action_code not in _ALLOWED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action_code == _SQLITE_READ:
        if db_name not in _ALLOWED_READ_DBS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action_code == _SQLITE_FUNCTION:
        fn_name = (arg2 or "").lower()
        if fn_name in _BLOCKED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_OK


def _apply_engine_limits(conn: sqlite3.Connection, config: VerifierConfig) -> None:
    """Apply SQLite engine limits via ``Connection.setlimit`` when available."""
    if not hasattr(conn, "setlimit"):
        return
    limits = (
        ("SQLITE_LIMIT_LENGTH", config.max_bytes),
        ("SQLITE_LIMIT_SQL_LENGTH", config.max_sql_length),
        ("SQLITE_LIMIT_ATTACHED", 0),
        ("SQLITE_LIMIT_LIKE_PATTERN_LENGTH", min(config.max_bytes, _MAX_LIKE_PATTERN_LENGTH)),
    )
    for name, value in limits:
        limit_id = getattr(sqlite3, name, None)
        if limit_id is None:
            continue
        try:
            if hasattr(conn, "getlimit"):
                current = conn.getlimit(limit_id)
                if current >= 0 and value >= current:
                    continue
            conn.setlimit(limit_id, value)
        except (sqlite3.Error, ValueError, OverflowError):
            pass


def _open_readonly_connection(
    db_spec: DatabaseSpec,
    config: VerifierConfig | None = None,
) -> sqlite3.Connection:
    """Open an isolated, locked-down read-only SQLite connection for *db_spec*."""
    if db_spec.db_path is not None:
        resolved = Path(db_spec.db_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SQLite database file not found: {resolved}")
        uri = f"{resolved.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(db_spec.schema_sql)
            if db_spec.seed_sql.strip():
                conn.executescript(db_spec.seed_sql)
            conn.commit()
        except Exception:
            conn.close()
            raise

    try:
        try:
            conn.execute("PRAGMA trusted_schema = OFF")
        except sqlite3.OperationalError:
            # Older SQLite builds do not support trusted_schema.
            pass
        conn.execute("PRAGMA query_only = ON")
        if hasattr(conn, "enable_load_extension"):
            try:
                conn.enable_load_extension(False)
            except (AttributeError, sqlite3.OperationalError):
                pass
        if config is not None:
            _apply_engine_limits(conn, config)
        conn.set_authorizer(_read_only_authorizer)
    except Exception:
        conn.close()
        raise

    return conn


def _estimate_value_bytes(value: Any) -> int:
    """Return a deterministic byte-size estimate for one SQLite cell value."""
    if value is None:
        return 1
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        return max(8, (value.bit_length() + 7) // 8)
    if isinstance(value, float):
        return 8
    if isinstance(value, str):
        return len(value.encode("utf-8", errors="surrogatepass"))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    return len(repr(value).encode("utf-8", errors="surrogatepass"))


def _classify_sqlite_error(exc: sqlite3.Error) -> tuple[bool, str, str]:
    """Classify a SQLite exception into ``(syntax_valid, error_type, message)``."""
    message = str(exc).strip() or type(exc).__name__
    lower = message.lower()
    code = getattr(exc, "sqlite_errorcode", None)

    if code == SQLITE_INTERRUPT_ERROR_CODE or "interrupted" in lower:
        return True, "timeout", message
    if code == SQLITE_AUTH_ERROR_CODE or "not authorized" in lower:
        return False, "forbidden_statement", message
    if code == SQLITE_TOOBIG_ERROR_CODE or "string or blob too big" in lower:
        return True, "result_too_large", message
    if (
        "syntax error" in lower
        or "incomplete input" in lower
        or "unrecognized token:" in lower
        or "query string is too large" in lower
    ):
        return False, "syntax_error", message
    if lower.startswith(_MISSING_SCHEMA_PREFIXES) or any(
        sub in lower for sub in _MISSING_SCHEMA_SUBSTRINGS
    ):
        return True, "missing_schema", message
    return True, "runtime_error", message


def _execute_query(
    db_spec: DatabaseSpec,
    sql: str,
    config: VerifierConfig,
) -> _ExecutionOutcome:
    """Validate and execute one read-only SQL query against *db_spec*."""
    started = time.monotonic()
    valid, err_type, err_msg = validate_sql(sql, max_sql_length=config.max_sql_length)
    if not valid:
        return _ExecutionOutcome(
            syntax_valid=False,
            execution_ok=False,
            error_type=err_type,
            error_message=err_msg,
            column_count=None,
            rows=(),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )

    conn = _open_readonly_connection(db_spec, config)
    deadline = time.monotonic() + config.timeout_seconds

    def _progress_handler() -> int:
        return 1 if time.monotonic() >= deadline else 0

    try:
        conn.set_progress_handler(_progress_handler, config.progress_steps)
        cursor = conn.execute(sql)
        description = cursor.description
        column_count = len(description) if description is not None else 0

        rows: list[tuple[Any, ...]] = []
        total_bytes = 0
        max_fetch = config.max_rows + 1

        while len(rows) < max_fetch:
            if time.monotonic() >= deadline:
                raise _QueryTimeoutError(
                    f"Query exceeded timeout of {config.timeout_seconds:.3f}s"
                )
            remaining = max_fetch - len(rows)
            chunk = cursor.fetchmany(min(_FETCH_CHUNK_SIZE, remaining))
            if not chunk:
                break
            for row in chunk:
                if len(rows) >= config.max_rows:
                    raise _ResultTooLargeError(
                        f"Result exceeded max_rows limit of {config.max_rows}"
                    )
                for value in row:
                    total_bytes += _estimate_value_bytes(value)
                    if total_bytes > config.max_bytes:
                        raise _ResultTooLargeError(
                            f"Result exceeded max_bytes limit of {config.max_bytes}"
                        )
                rows.append(row)

        return _ExecutionOutcome(
            syntax_valid=True,
            execution_ok=True,
            error_type="none",
            error_message="",
            column_count=column_count,
            rows=tuple(rows),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )
    except _QueryTimeoutError as exc:
        return _ExecutionOutcome(
            syntax_valid=True,
            execution_ok=False,
            error_type="timeout",
            error_message=str(exc),
            column_count=None,
            rows=(),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )
    except _ResultTooLargeError as exc:
        return _ExecutionOutcome(
            syntax_valid=True,
            execution_ok=False,
            error_type="result_too_large",
            error_message=str(exc),
            column_count=None,
            rows=(),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )
    except sqlite3.Error as exc:
        syntax_valid, error_type, error_message = _classify_sqlite_error(exc)
        return _ExecutionOutcome(
            syntax_valid=syntax_valid,
            execution_ok=False,
            error_type=error_type,
            error_message=error_message,
            column_count=None,
            rows=(),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )
    finally:
        try:
            conn.set_progress_handler(None, 0)
        except sqlite3.Error:
            pass
        conn.close()


def _canonical_cell(value: Any) -> tuple[str, Any]:
    """Convert one SQLite cell value into a strongly-typed canonical tuple."""
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("num", int(value))
    if isinstance(value, int):
        return ("num", value)
    if isinstance(value, float):
        if math.isnan(value):
            return ("nan", None)
        if math.isinf(value):
            return ("inf", 1 if value > 0 else -1)
        if value == 0.0:
            return ("num", 0.0)
        return ("num", value)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ("blob", bytes(value))
    return (type(value).__name__, repr(value))


def _exact_cell_key(cell: tuple[str, Any]) -> tuple[str, Any]:
    """Normalize exact-comparable integers and integral floats to one key."""
    tag, val = cell
    if tag != "num":
        return cell
    if isinstance(val, int):
        return ("num_int", val)
    # Every finite IEEE-754 float with is_integer()==True represents an exact
    # mathematical integer, including values above 2**53.
    if val.is_integer():
        return ("num_int", int(val))
    return ("num_float", val)


def _numbers_equal(
    left: int | float,
    right: int | float,
    rel_tol: float,
    abs_tol: float,
) -> bool:
    """Compare two finite int/float values with exact large-int protection."""
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, int) and isinstance(right, float):
        if abs(left) > _EXACT_FLOAT_INT_LIMIT:
            return right.is_integer() and left == int(right)
        return math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(left, float) and isinstance(right, int):
        if abs(right) > _EXACT_FLOAT_INT_LIMIT:
            return left.is_integer() and int(left) == right
        return math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
    return math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)


def _cells_equal(
    left: tuple[str, Any],
    right: tuple[str, Any],
    rel_tol: float,
    abs_tol: float,
) -> bool:
    if left[0] != right[0]:
        return False
    if left[0] == "num":
        return _numbers_equal(left[1], right[1], rel_tol, abs_tol)
    return left[1] == right[1]


def _rows_equal(
    left: Sequence[tuple[str, Any]],
    right: Sequence[tuple[str, Any]],
    rel_tol: float,
    abs_tol: float,
) -> bool:
    if len(left) != len(right):
        return False
    return all(_cells_equal(a, b, rel_tol, abs_tol) for a, b in zip(left, right))


def _non_numeric_signature(row: Sequence[tuple[str, Any]]) -> tuple[tuple[int, tuple[str, Any]], ...]:
    """Extract positions and values of all non-numeric cells in a row."""
    return tuple((idx, cell) for idx, cell in enumerate(row) if cell[0] != "num")


def _bipartite_rows_match(
    left: Sequence[tuple[tuple[str, Any], ...]],
    right: Sequence[tuple[tuple[str, Any], ...]],
    rel_tol: float,
    abs_tol: float,
) -> bool:
    """Exact maximum-matching check between equal-sized row lists."""
    n = len(left)
    adj: list[list[int]] = []
    for lrow in left:
        neighbors = [j for j, rrow in enumerate(right) if _rows_equal(lrow, rrow, rel_tol, abs_tol)]
        if not neighbors:
            return False
        adj.append(neighbors)

    match_right = [-1] * n

    def _augment(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_right[v] == -1 or _augment(match_right[v], seen):
                match_right[v] = u
                return True
        return False

    for u in range(n):
        seen = [False] * n
        if not _augment(u, seen):
            return False
    return True


def _row_numeric_sort_key(row: Sequence[tuple[str, Any]]) -> tuple[int | float, ...]:
    return tuple(cell[1] for cell in row if cell[0] == "num")


def _row_rep_key(row: Sequence[tuple[str, Any]]) -> tuple[tuple[str, bool, Any], ...]:
    """Key distinguishing int vs float types so tolerance adjacency is uniform."""
    return tuple((tag, type(val) is int, val) for tag, val in row)


def _isolate_tolerance_component(
    g_list: Sequence[tuple[tuple[str, Any], ...]],
    c_list: Sequence[tuple[tuple[str, Any], ...]],
    g_keys: Sequence[tuple[tuple[str, Any], ...]],
    c_keys: Sequence[tuple[tuple[str, Any], ...]],
    rel_tol: float,
    abs_tol: float,
) -> tuple[list[tuple[tuple[str, Any], ...]], list[tuple[tuple[str, Any], ...]]]:
    """Return active sub-multisets connected to exact-count diffs.

    Exact keys that have equal counts on both sides and are unreachable via
    ``_rows_equal`` from any differing key cannot participate in any valid
    cross-component edge. Removing them preserves exact equivalence while
    preventing distant identical rows from inflating bipartite matching.
    """
    g_counts = Counter(g_keys)
    c_counts = Counter(c_keys)
    active_keys = {k for k in g_counts.keys() | c_counts.keys() if g_counts[k] != c_counts[k]}

    key_to_reps: dict[tuple[tuple[str, Any], ...], set[tuple[tuple[str, bool, Any], ...]]] = defaultdict(set)
    rep_to_row: dict[tuple[tuple[str, bool, Any], ...], tuple[tuple[str, Any], ...]] = {}
    rep_to_key: dict[tuple[tuple[str, bool, Any], ...], tuple[tuple[str, Any], ...]] = {}

    for row, key in zip(g_list, g_keys):
        rep = _row_rep_key(row)
        key_to_reps[key].add(rep)
        rep_to_row.setdefault(rep, row)
        rep_to_key[rep] = key
    for row, key in zip(c_list, c_keys):
        rep = _row_rep_key(row)
        key_to_reps[key].add(rep)
        rep_to_row.setdefault(rep, row)
        rep_to_key[rep] = key

    inactive_reps = {
        rep for key, reps in key_to_reps.items() if key not in active_keys for rep in reps
    }
    queue = [rep for key in active_keys for rep in key_to_reps[key]]
    checks = 0
    head = 0
    while head < len(queue) and inactive_reps:
        cur_row = rep_to_row[queue[head]]
        head += 1
        newly_active_keys: list[tuple[tuple[str, Any], ...]] = []
        for other_rep in tuple(inactive_reps):
            checks += 1
            if checks > _MAX_BFS_CHECKS:
                return list(g_list), list(c_list)
            if _rows_equal(cur_row, rep_to_row[other_rep], rel_tol, abs_tol):
                newly_active_keys.append(rep_to_key[other_rep])
        for nkey in newly_active_keys:
            if nkey not in active_keys:
                active_keys.add(nkey)
                for rep in key_to_reps[nkey]:
                    if rep in inactive_reps:
                        inactive_reps.remove(rep)
                        queue.append(rep)

    return (
        [row for row, key in zip(g_list, g_keys) if key in active_keys],
        [row for row, key in zip(c_list, c_keys) if key in active_keys],
    )


def _multisets_equal(
    gold_rows: Sequence[tuple[tuple[str, Any], ...]],
    cand_rows: Sequence[tuple[tuple[str, Any], ...]],
    rel_tol: float,
    abs_tol: float,
) -> bool:
    """Compare two canonicalized row lists as duplicate-preserving multisets."""
    if len(gold_rows) != len(cand_rows):
        return False
    if not gold_rows:
        return True

    # Fast exact O(N) pass using normalized exact keys.
    gold_keys = [tuple(_exact_cell_key(c) for c in row) for row in gold_rows]
    cand_keys = [tuple(_exact_cell_key(c) for c in row) for row in cand_rows]
    if Counter(gold_keys) == Counter(cand_keys):
        return True
    if rel_tol == 0.0 and abs_tol == 0.0:
        return False

    # Group rows by identical non-numeric signature.
    gold_groups: dict[tuple[tuple[int, tuple[str, Any]], ...], list[int]] = defaultdict(list)
    cand_groups: dict[tuple[tuple[int, tuple[str, Any]], ...], list[int]] = defaultdict(list)
    for idx, row in enumerate(gold_rows):
        gold_groups[_non_numeric_signature(row)].append(idx)
    for idx, row in enumerate(cand_rows):
        cand_groups[_non_numeric_signature(row)].append(idx)

    if gold_groups.keys() != cand_groups.keys():
        return False

    for sig, g_indices in gold_groups.items():
        c_indices = cand_groups[sig]
        if len(g_indices) != len(c_indices):
            return False
        g_group_keys = [gold_keys[i] for i in g_indices]
        c_group_keys = [cand_keys[i] for i in c_indices]
        if Counter(g_group_keys) == Counter(c_group_keys):
            continue
        num_cols = sum(1 for cell in gold_rows[g_indices[0]] if cell[0] == "num")
        if num_cols == 0:
            return False
        g_list = [gold_rows[i] for i in g_indices]
        c_list = [cand_rows[i] for i in c_indices]

        # Fast path: aligned order already proves a valid pairing.
        if all(_rows_equal(g, c, rel_tol, abs_tol) for g, c in zip(g_list, c_list)):
            continue

        # Isolate only exact keys reachable from differing keys so distant
        # identical rows do not inflate bipartite matching, while preserving
        # tolerance chaining and mixed int/float pairing.
        active_g, active_c = _isolate_tolerance_component(
            g_list, c_list, g_group_keys, c_group_keys, rel_tol, abs_tol
        )
        g_sorted = sorted(active_g, key=_row_numeric_sort_key)
        c_sorted = sorted(active_c, key=_row_numeric_sort_key)
        if all(_rows_equal(g, c, rel_tol, abs_tol) for g, c in zip(g_sorted, c_sorted)):
            continue
        if len(active_g) <= _MAX_BIPARTITE_GROUP_SIZE:
            if not _bipartite_rows_match(active_g, active_c, rel_tol, abs_tol):
                return False
        else:
            return False

    return True


def _compare_results(
    gold: _ExecutionOutcome,
    cand: _ExecutionOutcome,
    *,
    order_sensitive: bool,
    config: VerifierConfig,
) -> tuple[bool, str, str]:
    """Compare successful gold and candidate query outputs."""
    if gold.column_count != cand.column_count:
        return (
            False,
            "schema_mismatch",
            f"Expected {gold.column_count} column(s), got {cand.column_count}",
        )

    gold_canon = [tuple(_canonical_cell(v) for v in row) for row in gold.rows]
    cand_canon = [tuple(_canonical_cell(v) for v in row) for row in cand.rows]

    if order_sensitive:
        if len(gold_canon) != len(cand_canon):
            return (
                False,
                "value_mismatch",
                f"Expected {len(gold_canon)} row(s), got {len(cand_canon)}",
            )
        if all(
            _rows_equal(g, c, config.float_rel_tol, config.float_abs_tol)
            for g, c in zip(gold_canon, cand_canon)
        ):
            return True, "none", ""
        if _multisets_equal(gold_canon, cand_canon, config.float_rel_tol, config.float_abs_tol):
            return False, "order_mismatch", "Rows match as a multiset but order differs"
        return False, "value_mismatch", "Row values differ from gold result"

    if _multisets_equal(gold_canon, cand_canon, config.float_rel_tol, config.float_abs_tol):
        return True, "none", ""
    if len(gold_canon) != len(cand_canon):
        return (
            False,
            "value_mismatch",
            f"Expected {len(gold_canon)} row(s), got {len(cand_canon)}",
        )
    return False, "value_mismatch", "Row values differ from gold result"


def verify_sql_on_db(
    gold_sql: str,
    candidate_sql: str,
    db_spec: DatabaseSpec,
    *,
    order_sensitive: bool = False,
    config: VerifierConfig | None = None,
) -> DBCheckResult:
    """Verify *candidate_sql* against *gold_sql* on a single database instance."""
    cfg = config or VerifierConfig()
    gold = _execute_query(db_spec, gold_sql, cfg)
    cand = _execute_query(db_spec, candidate_sql, cfg)

    if not gold.execution_ok:
        detail = f"Gold query failed ({gold.error_type}): {gold.error_message}"
        if not cand.execution_ok:
            detail += f" | candidate also failed ({cand.error_type}): {cand.error_message}"
        return DBCheckResult(
            db_id=db_spec.db_id,
            is_hidden=db_spec.is_hidden,
            syntax_valid=cand.syntax_valid,
            execution_ok=cand.execution_ok,
            result_match=False,
            error_type="gold_error",
            error_message=detail,
            gold_row_count=None,
            candidate_row_count=len(cand.rows) if cand.execution_ok else None,
            is_empty_result=None,
            gold_error_type=gold.error_type,
            elapsed_ms=gold.elapsed_ms + cand.elapsed_ms,
        )

    gold_row_count = len(gold.rows)
    is_empty = gold_row_count == 0

    if not cand.execution_ok:
        return DBCheckResult(
            db_id=db_spec.db_id,
            is_hidden=db_spec.is_hidden,
            syntax_valid=cand.syntax_valid,
            execution_ok=False,
            result_match=False,
            error_type=cand.error_type,
            error_message=cand.error_message,
            gold_row_count=gold_row_count,
            candidate_row_count=None,
            is_empty_result=is_empty,
            gold_error_type=None,
            elapsed_ms=gold.elapsed_ms + cand.elapsed_ms,
        )

    matched, error_type, error_message = _compare_results(
        gold,
        cand,
        order_sensitive=order_sensitive,
        config=cfg,
    )
    return DBCheckResult(
        db_id=db_spec.db_id,
        is_hidden=db_spec.is_hidden,
        syntax_valid=True,
        execution_ok=True,
        result_match=matched,
        error_type=error_type,
        error_message=error_message,
        gold_row_count=gold_row_count,
        candidate_row_count=len(cand.rows),
        is_empty_result=is_empty,
        gold_error_type=None,
        elapsed_ms=gold.elapsed_ms + cand.elapsed_ms,
    )


def _summarize_split(
    results: Sequence[DBCheckResult],
) -> tuple[bool | None, bool | None, bool | None, str | None, str]:
    if not results:
        return None, None, None, None, ""
    passed = all(r.result_match for r in results)
    syntax_valid = all(r.syntax_valid for r in results)
    execution_ok = all(r.execution_ok for r in results)
    first_fail = next((r for r in results if not r.result_match), None)
    if first_fail is None:
        return passed, syntax_valid, execution_ok, "none", ""
    return passed, syntax_valid, execution_ok, first_fail.error_type, first_fail.error_message


def verify_sql(
    gold_sql: str,
    candidate_sql: str,
    *,
    visible_dbs: Sequence[DatabaseSpec] = (),
    hidden_dbs: Sequence[DatabaseSpec] = (),
    order_sensitive: bool = False,
    config: VerifierConfig | None = None,
) -> VerificationResult:
    """Verify *candidate_sql* against *gold_sql* across visible and hidden DBs.

    Visible and hidden database evaluations are tracked and reported separately
    so callers can inspect training-time visible scores without leaking
    held-out hidden scores.
    """
    if not visible_dbs and not hidden_dbs:
        raise ValueError("at least one database must be provided in visible_dbs or hidden_dbs")
    for db in visible_dbs:
        if db.is_hidden:
            raise ValueError(
                f"database {db.db_id!r} with is_hidden=True cannot be passed in visible_dbs"
            )

    cfg = config or VerifierConfig()
    visible_results = tuple(
        verify_sql_on_db(
            gold_sql,
            candidate_sql,
            DatabaseSpec(
                db_id=db.db_id,
                schema_sql=db.schema_sql,
                seed_sql=db.seed_sql,
                db_path=db.db_path,
                is_hidden=False,
            ),
            order_sensitive=order_sensitive,
            config=cfg,
        )
        for db in visible_dbs
    )
    hidden_results = tuple(
        verify_sql_on_db(
            gold_sql,
            candidate_sql,
            DatabaseSpec(
                db_id=db.db_id,
                schema_sql=db.schema_sql,
                seed_sql=db.seed_sql,
                db_path=db.db_path,
                is_hidden=True,
            ),
            order_sensitive=order_sensitive,
            config=cfg,
        )
        for db in hidden_dbs
    )

    vis_passed, vis_syntax, vis_exec, vis_err, _ = _summarize_split(visible_results)
    hid_passed, hid_syntax, hid_exec, hid_err, _ = _summarize_split(hidden_results)

    all_results = visible_results + hidden_results
    all_passed, all_syntax, all_exec, all_err, all_msg = _summarize_split(all_results)

    return VerificationResult(
        visible_passed=vis_passed,
        hidden_passed=hid_passed,
        all_passed=bool(all_passed),
        syntax_valid=bool(all_syntax),
        execution_ok=bool(all_exec),
        result_match=bool(all_passed),
        error_type=all_err or "none",
        error_message=all_msg,
        visible_syntax_valid=vis_syntax,
        visible_execution_ok=vis_exec,
        visible_error_type=vis_err,
        hidden_syntax_valid=hid_syntax,
        hidden_execution_ok=hid_exec,
        hidden_error_type=hid_err,
        visible_results=visible_results,
        hidden_results=hidden_results,
    )


def _require_str(obj: dict[str, Any], key: str, *, context: str, non_empty: bool = False) -> str:
    if key not in obj:
        raise ValueError(f"{context}: missing required field {key!r}")
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"{context}: field {key!r} must be a string")
    if non_empty and not value.strip():
        raise ValueError(f"{context}: field {key!r} must be a non-empty string")
    return value


def _require_bool(obj: dict[str, Any], key: str, *, context: str) -> bool:
    if key not in obj:
        raise ValueError(f"{context}: missing required field {key!r}")
    value = obj[key]
    if not isinstance(value, bool):
        raise ValueError(f"{context}: field {key!r} must be a boolean")
    return value


def _parse_db_entry(
    entry: Any,
    *,
    default_schema_sql: str,
    default_id: str,
    force_hidden: bool,
    context: str,
) -> DatabaseSpec:
    if isinstance(entry, str):
        if not default_schema_sql.strip():
            raise ValueError(f"{context}: string database entry requires non-empty schema_sql")
        return DatabaseSpec(
            db_id=default_id,
            schema_sql=default_schema_sql,
            seed_sql=entry,
            is_hidden=force_hidden,
        )

    if not isinstance(entry, dict):
        raise ValueError(f"{context}: database entry must be an object or seed SQL string")

    raw_id = entry.get("id", entry.get("db_id", default_id))
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"{context}: database id must be a non-empty string")

    if "is_hidden" in entry:
        if not isinstance(entry["is_hidden"], bool):
            raise ValueError(f"{context}: field 'is_hidden' must be a boolean")
        is_hidden = entry["is_hidden"]
        if force_hidden and not is_hidden:
            raise ValueError(
                f"{context}: entry in 'hidden_databases' cannot set 'is_hidden' to false"
            )
    else:
        is_hidden = force_hidden

    db_path = entry.get("db_path")
    if db_path is not None:
        if not isinstance(db_path, str) or not db_path.strip():
            raise ValueError(f"{context}: field 'db_path' must be a non-empty string")
        if "seed_sql" in entry and entry["seed_sql"]:
            raise ValueError(f"{context}: cannot specify both 'db_path' and 'seed_sql'")
        return DatabaseSpec(db_id=raw_id, db_path=db_path, is_hidden=is_hidden)

    schema_sql = entry.get("schema_sql", default_schema_sql)
    if not isinstance(schema_sql, str) or not schema_sql.strip():
        raise ValueError(f"{context}: missing non-empty 'schema_sql' for database {raw_id!r}")

    if "seed_sql" not in entry:
        raise ValueError(f"{context}: database object requires 'seed_sql' or 'db_path'")
    seed_sql = entry["seed_sql"]
    if not isinstance(seed_sql, str):
        raise ValueError(f"{context}: field 'seed_sql' must be a string")

    return DatabaseSpec(
        db_id=raw_id,
        schema_sql=schema_sql,
        seed_sql=seed_sql,
        is_hidden=is_hidden,
    )


def parse_test_cases(data: Any) -> list[TestCase]:
    """Validate and parse decoded JSON test-case data into :class:`TestCase` objects."""
    if isinstance(data, list):
        raw_cases = data
    elif isinstance(data, dict):
        if "cases" not in data or not isinstance(data["cases"], list):
            raise ValueError("Top-level JSON object must contain a 'cases' list")
        raw_cases = data["cases"]
    else:
        raise ValueError("Top-level JSON value must be a list of cases or an object with 'cases'")

    cases: list[TestCase] = []
    for index, raw in enumerate(raw_cases):
        ctx = f"case[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{ctx}: expected a JSON object")

        case_id = raw.get("id", f"case_{index}")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{ctx}: field 'id' must be a non-empty string")
        ctx = f"case[{index}] ({case_id})"

        category = raw.get("category", "uncategorized")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{ctx}: field 'category' must be a non-empty string")

        schema_sql = _require_str(raw, "schema_sql", context=ctx, non_empty=False)
        gold_sql = _require_str(raw, "gold_sql", context=ctx, non_empty=True)
        candidate_sql = _require_str(raw, "candidate_sql", context=ctx, non_empty=False)
        expected_correct = _require_bool(raw, "expected_correct", context=ctx)
        reason = _require_str(raw, "reason", context=ctx, non_empty=False)

        if "order_sensitive" in raw:
            order_sensitive = _require_bool(raw, "order_sensitive", context=ctx)
        else:
            order_sensitive = False

        if "databases" not in raw:
            raise ValueError(f"{ctx}: missing required field 'databases'")
        raw_dbs = raw["databases"]
        if not isinstance(raw_dbs, list):
            raise ValueError(f"{ctx}: field 'databases' must be a list")

        raw_hidden: list[Any] = []
        if "hidden_databases" in raw:
            if not isinstance(raw["hidden_databases"], list):
                raise ValueError(f"{ctx}: field 'hidden_databases' must be a list")
            raw_hidden = raw["hidden_databases"]

        visible_dbs: list[DatabaseSpec] = []
        hidden_dbs: list[DatabaseSpec] = []

        for db_idx, entry in enumerate(raw_dbs):
            spec = _parse_db_entry(
                entry,
                default_schema_sql=schema_sql,
                default_id=f"db_{db_idx}",
                force_hidden=False,
                context=f"{ctx}.databases[{db_idx}]",
            )
            if spec.is_hidden:
                hidden_dbs.append(spec)
            else:
                visible_dbs.append(spec)

        for db_idx, entry in enumerate(raw_hidden):
            spec = _parse_db_entry(
                entry,
                default_schema_sql=schema_sql,
                default_id=f"hidden_{db_idx}",
                force_hidden=True,
                context=f"{ctx}.hidden_databases[{db_idx}]",
            )
            hidden_dbs.append(spec)

        if not visible_dbs and not hidden_dbs:
            raise ValueError(
                f"{ctx}: at least one database must be specified in 'databases' or 'hidden_databases'"
            )

        cases.append(
            TestCase(
                case_id=case_id,
                category=category,
                schema_sql=schema_sql,
                visible_dbs=tuple(visible_dbs),
                hidden_dbs=tuple(hidden_dbs),
                gold_sql=gold_sql,
                candidate_sql=candidate_sql,
                expected_correct=expected_correct,
                reason=reason,
                order_sensitive=order_sensitive,
            )
        )

    return cases


def load_test_cases(path: str | Path) -> list[TestCase]:
    """Load and strictly validate SQL verifier test cases from a JSON file."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read test-case file {file_path}: {exc}") from exc

    try:
        decoded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {file_path}: {exc}") from exc

    return parse_test_cases(decoded)


def verify_case(case: TestCase, *, config: VerifierConfig | None = None) -> CaseResult:
    """Evaluate one :class:`TestCase` against the verifier."""
    result = verify_sql(
        case.gold_sql,
        case.candidate_sql,
        visible_dbs=case.visible_dbs,
        hidden_dbs=case.hidden_dbs,
        order_sensitive=case.order_sensitive,
        config=config,
    )
    actual = result.all_passed
    return CaseResult(
        case_id=case.case_id,
        category=case.category,
        expected_correct=case.expected_correct,
        actual_correct=actual,
        matched_expected=(actual == case.expected_correct),
        reason=case.reason,
        result=result,
    )


def run_test_suite(
    cases: Sequence[TestCase],
    *,
    config: VerifierConfig | None = None,
) -> SuiteReport:
    """Run all *cases* and return aggregate counts and per-case results."""
    cfg = config or VerifierConfig()
    case_results = tuple(verify_case(case, config=cfg) for case in cases)

    total = len(case_results)
    matched_expected = sum(1 for c in case_results if c.matched_expected)
    false_positives = sum(1 for c in case_results if not c.expected_correct and c.actual_correct)
    false_negatives = sum(1 for c in case_results if c.expected_correct and not c.actual_correct)

    timeouts = 0
    errors = 0
    gold_errors = 0
    hidden_only_failures = 0

    for c in case_results:
        all_db_results = c.result.visible_results + c.result.hidden_results
        if any(r.error_type == "timeout" or r.gold_error_type == "timeout" for r in all_db_results):
            timeouts += 1
        if any(r.error_type == "gold_error" for r in all_db_results):
            gold_errors += 1
        if any(r.error_type in EXECUTION_ERROR_TYPES for r in all_db_results):
            errors += 1
        if c.result.visible_passed is True and c.result.hidden_passed is False:
            hidden_only_failures += 1

    return SuiteReport(
        total=total,
        matched_expected=matched_expected,
        false_positives=false_positives,
        false_negatives=false_negatives,
        timeouts=timeouts,
        errors=errors,
        gold_errors=gold_errors,
        hidden_only_failures=hidden_only_failures,
        case_results=case_results,
    )


def _format_report(report: SuiteReport, *, quiet: bool = False) -> str:
    lines: list[str] = []
    if not quiet:
        for case in report.case_results:
            status = "PASS" if case.matched_expected else "FAIL"
            r = case.result
            vis = "-" if r.visible_passed is None else ("pass" if r.visible_passed else "fail")
            hid = "-" if r.hidden_passed is None else ("pass" if r.hidden_passed else "fail")
            lines.append(
                f"[{status}] {case.case_id} ({case.category}): "
                f"expected={case.expected_correct} actual={case.actual_correct} "
                f"visible={vis} hidden={hid} error={r.error_type}"
            )
            if not case.matched_expected and r.error_message:
                lines.append(f"       detail: {r.error_message}")
            if not case.matched_expected and case.reason:
                lines.append(f"       reason: {case.reason}")

    lines.append(
        "Summary: "
        f"total={report.total} "
        f"matched_expected={report.matched_expected} "
        f"false_positives={report.false_positives} "
        f"false_negatives={report.false_negatives} "
        f"timeouts={report.timeouts} "
        f"errors={report.errors} "
        f"gold_errors={report.gold_errors} "
        f"hidden_only_failures={report.hidden_only_failures}"
    )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sql_verifier",
        description="Run SQL execution verifier against a JSON test-case file.",
    )
    parser.add_argument("cases_path", help="Path to JSON file containing SQL test cases.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=1.0,
        help="Per-query wall-clock timeout in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=10_000,
        help="Maximum rows materialized per query (default: 10000).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=10 * 1024 * 1024,
        help="Maximum estimated bytes materialized per query (default: 10485760).",
    )
    parser.add_argument(
        "--max-sql-length",
        type=int,
        default=DEFAULT_MAX_SQL_LENGTH,
        help=f"Maximum SQL statement length in UTF-8 bytes (default: {DEFAULT_MAX_SQL_LENGTH}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print the full report as JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only the aggregate summary line in text mode.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m sql_verifier <cases.json>``."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        config = VerifierConfig(
            timeout_seconds=args.timeout,
            max_rows=args.max_rows,
            max_bytes=args.max_bytes,
            max_sql_length=args.max_sql_length,
        )
        cases = load_test_cases(args.cases_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = run_test_suite(cases, config=config)
    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(_format_report(report, quiet=args.quiet))

    if report.false_positives == 0 and report.false_negatives == 0 and report.gold_errors == 0:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
