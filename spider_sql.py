"""Read-only query runner and result comparison for Spider 1.0.

Queries run in a separate process with a memory limit from the operating system. It is killed if a query does not stop in
time. The checks on the SQL text and on SQLite's actions are those of sql_verifier.py.
"""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time

import sql_score
import sql_verifier as verifier

SECONDS = 5            # For one query. SQLite checks it between instructions.
GRACE = 3              # The process is killed this long after SECONDS.
MAX_ROWS = 10_000
MAX_BYTES = 2 * 2 ** 20
MAX_SQL = 4_000        # Bytes of UTF-8. The longest correct query is far shorter.
MEMORY_MB = 512
DIGITS = 12            # Floats are compared after rounding to this many significant digits.
MAX_STEPS = 500        # Column assignments tried before a comparison gives up.
CONFIG = dict(timeout_seconds=SECONDS, max_rows=MAX_ROWS, max_bytes=MAX_BYTES, max_sql_length=MAX_SQL, progress_steps=1_000)


@dataclass(frozen=True)
class Result:
    status: str        # "ok", "killed", or an error type of sql_verifier such as "timeout" or "missing_schema".
    columns: int = 0
    rows: tuple = ()
    error: str = ""
    seconds: float = 0.0

    @property
    def ok(self):
        return self.status == "ok"


class Runner(sql_score.Worker):
    """One worker process. Use one for each thread. A killed process is replaced before the next query."""

    def __init__(self):
        self.process = None
        self._start()

    def _start(self):
        # The same start as sql_score.Worker, with this file as the script.
        python = getattr(sys, "_base_executable", None) or sys.executable
        self.process = subprocess.Popen([python, "-S", "-E", str(Path(__file__).resolve()), "--worker"], text=True,
                                        encoding="ascii", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        if self._within(60) != "ready":
            self.close()
            raise RuntimeError("The query process did not start")

    def _ask(self, job):
        if self.process is None:
            self._start()
        reply = self._within(SECONDS + GRACE, json.dumps(job) + "\n")
        if reply is None:
            self.close()
        return reply

    def run(self, path, sql):
        """Result of one query. Any text is allowed as SQL. A missing or unreadable database raises an error."""
        if not isinstance(sql, str):
            raise TypeError("SQL must be a string")
        if len(sql) > MAX_SQL:                     # Not sent, so a huge answer costs nothing.
            return Result("syntax_error", error="SQL is too long")
        reply = self._ask(dict(path=str(path), sql=sql))
        if reply is None:
            return Result("killed", error="The process was stopped at the hard time or memory limit")
        if "failure" in reply:
            raise RuntimeError(f"Database {path}: {reply['failure']}")
        rows = tuple(tuple(bytes.fromhex(v["hex"]) if isinstance(v, dict) else v for v in row) for row in reply.pop("rows"))
        return Result(rows=rows, **reply)

    def schema(self, path):
        reply = self._ask(dict(path=str(path), schema=True))
        if reply is None or "failure" in reply:
            raise RuntimeError(f"No schema for {path}: {reply}")
        return reply["schema"]

    def close(self):
        if self.process is not None:
            super().close()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ---- Comparison ----

def words(sql):
    """Pairs of upper-case word and bracket depth, without strings, quoted names and comments."""
    depth, found = 0, []
    for token in verifier._tokenize_sql(sql):
        depth += (token.kind == "lparen") - (token.kind == "rparen")
        if token.kind == "word":
            found.append((token.value.upper(), depth))
    return found


def is_ordered(gold_sql):
    """True if the correct query has an ORDER BY outside all brackets, so that the order of its rows is part of the answer."""
    found = words(gold_sql)
    return any(a == ("ORDER", 0) and b == ("BY", 0) for a, b in zip(found, found[1:]))


def cell(value):
    """Comparison key. NULL, numbers, text and blobs never match each other. Text is exact, with case and spaces."""
    if isinstance(value, float) and value == value and abs(value) != float("inf") and not value.is_integer():
        value = float(f"{value:.{DIGITS}g}")
        if abs(value) >= 10 ** DIGITS:             # Only integral floats of this size are integers.
            return ("num_float", value)
    return verifier._canonical_cell(value)


def compare(gold, answer, ordered):
    """"same", or why the results differ: "failed", "columns", "rows", "values", "order" or "undecided".

    Rows are a multiset, or a list if `ordered`. One reordering of the columns, the same for all rows, is allowed.
    """
    if not gold.ok:
        raise ValueError("The correct query has no result")
    if not answer.ok:
        return "failed"
    if gold.columns != answer.columns:
        return "columns"
    if len(gold.rows) != len(answer.rows):
        return "rows"
    if not gold.rows:
        return "same"
    left = [[cell(v) for v in column] for column in zip(*gold.rows)]
    right = [[cell(v) for v in column] for column in zip(*answer.rows)]
    if left == right:
        return "same"
    if ordered:
        if Counter(map(tuple, left)) == Counter(map(tuple, right)):
            return "same"
        return "order" if _assign(left, right) == "same" else "values"
    return _assign(left, right)


def _assign(left, right):
    """Search for the column order that makes both multisets of rows equal. Every added column must keep them equal."""
    bags = [Counter(c) for c in right]
    options = []
    for column in left:
        bag = Counter(column)
        options.append([j for j, other in enumerate(bags) if other == bag])
    if not all(options):
        return "values"
    order = sorted(range(len(left)), key=lambda i: len(options[i]))
    steps = 0

    def search(depth, used, a, b):
        nonlocal steps
        if depth == len(order):
            return True
        i, tried = order[depth], []
        for j in options[i]:
            if j in used or any(right[j] == right[k] for k in tried):
                continue                           # Equal columns lead to equal searches.
            tried.append(j)
            steps += 1
            if steps > MAX_STEPS:
                raise TimeoutError
            groups = {}
            next_a = [groups.setdefault(pair, len(groups)) for pair in zip(a, left[i])]
            next_b = [groups.get(pair, -1) for pair in zip(b, right[j])]
            if Counter(next_a) == Counter(next_b) and search(depth + 1, used | {j}, next_a, next_b):
                return True
        return False

    zero = [0] * len(left[0])
    try:
        return "same" if search(0, frozenset(), zero, zero) else "values"
    except TimeoutError:
        return "undecided"


# ---- Inside the worker ----

RESERVED = set("""ADD ALL ALTER AND AS ASC BETWEEN BY CASE CHECK COLLATE COLUMN COMMIT CONSTRAINT CREATE CROSS CURRENT_DATE
CURRENT_TIME CURRENT_TIMESTAMP DEFAULT DEFERRABLE DELETE DESC DISTINCT DROP ELSE END ESCAPE EXCEPT EXISTS FOREIGN FROM FULL GROUP
HAVING IN INDEX INNER INSERT INTERSECT INTO IS ISNULL JOIN KEY LEFT LIKE LIMIT NATURAL NOT NOTNULL NULL ON OR ORDER OUTER PRIMARY
REFERENCES RIGHT SELECT SET TABLE THEN TO TRANSACTION UNION UNIQUE UPDATE USING VALUES WHEN WHERE""".split())


def name(text):
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text) and text.upper() not in RESERVED
    return text if plain else '"' + text.replace('"', '""') + '"'


def connect(path):
    """Read-only connection. `immutable` means that SQLite never looks for or writes journal files."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError("no such file")
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True, isolation_level=None)
    # Some Spider databases contain text that is not valid UTF-8.
    connection.text_factory = lambda raw: raw.decode("utf-8", "replace")
    try:
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA schema_version").fetchone()     # Fails now if the file is no database.
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def lock(connection, config):
    verifier._apply_engine_limits(connection, config)
    connection.set_authorizer(verifier._read_only_authorizer)


def execute(path, sql, config):
    started = time.monotonic()

    def done(status, columns=0, rows=(), error=""):
        return dict(status=status, columns=columns, rows=rows, error=error[:300], seconds=time.monotonic() - started)

    valid, kind, message = verifier.validate_sql(sql, max_sql_length=config.max_sql_length)
    if not valid:
        return done(kind, error=message)
    connection = connect(path)
    try:
        lock(connection, config)
        deadline = started + config.timeout_seconds
        connection.set_progress_handler(lambda: time.monotonic() >= deadline, config.progress_steps)
        rows, size = [], 0
        try:
            cursor = connection.execute(sql)
            columns = len(cursor.description or ())
            for row in cursor:
                size += sum(map(verifier._estimate_value_bytes, row))
                if len(rows) == config.max_rows or size > config.max_bytes:
                    return done("result_too_large", error="Too many rows or bytes")
                rows.append([dict(hex=v.hex()) if isinstance(v, bytes) else v for v in row])
        except MemoryError:
            return done("result_too_large", error="Out of memory")
        except sqlite3.Error as error:
            _, kind, message = verifier._classify_sqlite_error(error)
            return done(kind, error=message)
        except (ValueError, sqlite3.Warning) as error:         # For example a null character or half a surrogate pair.
            return done("syntax_error", error=str(error))
        return done("ok", columns, rows)
    finally:
        connection.close()


def describe(path):
    """CREATE TABLE text with columns, types, primary and foreign keys. One line for each table."""
    connection = connect(path)
    try:
        lines = []
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite@_%' "
                                    "ESCAPE '@' ORDER BY rowid").fetchall()
        for (table,) in tables:
            columns = connection.execute("SELECT name, type, pk FROM pragma_table_info(?)", (table,)).fetchall()
            parts = [f"{name(c)} {kind}".strip() for c, kind, _ in columns]
            keys = [name(c) for c, _, pk in sorted(columns, key=lambda c: c[2]) if pk]
            if keys:
                parts.append(f"PRIMARY KEY ({', '.join(keys)})")
            links = {}
            for number, other, here, there in connection.execute(
                    'SELECT id, "table", "from", "to" FROM pragma_foreign_key_list(?) ORDER BY id, seq', (table,)):
                links.setdefault(number, (other, [], []))
                links[number][1].append(name(here))
                links[number][2].extend([name(there)] if there else [])
            for other, here, there in links.values():
                target = f" ({', '.join(there)})" if there else ""
                parts.append(f"FOREIGN KEY ({', '.join(here)}) REFERENCES {name(other)}{target}")
            lines.append(f"CREATE TABLE {name(table)} ({', '.join(parts)});")
        return "\n".join(lines)
    finally:
        connection.close()


def work():
    sql_score.limit_memory(MEMORY_MB)
    config = verifier.VerifierConfig(**CONFIG)
    print(json.dumps("ready"), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        try:
            reply = dict(schema=describe(job["path"])) if job.get("schema") else execute(job["path"], job["sql"], config)
        except (OSError, sqlite3.Error) as error:  # The database is to blame, not the query.
            reply = dict(failure=f"{type(error).__name__}: {error}")
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        sys.exit("Use Runner from Python")
    work()
