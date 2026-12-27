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
FINAL_ROWS = 25_000    # For the final scoring. Every correct query of dev and test stays below it, the largest has 20,662 rows.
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
    reads_table: bool = False      # The query reads a table of the database. Constants, sqlite_master and json_each do not count.

    @property
    def ok(self):
        return self.status == "ok"


class Runner(sql_score.Worker):
    """One worker process. Use one for each thread. A killed process is replaced before the next query."""

    def __init__(self, max_rows=MAX_ROWS):
        self.process, self.max_rows = None, max_rows
        self._start()

    def _start(self):
        # The same start as sql_score.Worker, with this file as the script.
        python = getattr(sys, "_base_executable", None) or sys.executable
        self.process = subprocess.Popen([python, "-S", "-E", str(Path(__file__).resolve()), "--worker", str(self.max_rows)], text=True,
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
        if len(sql.encode("utf-8", "surrogatepass")) > MAX_SQL:                     # Not sent, so a huge answer costs nothing.
            return Result("syntax_error", error="SQL is too long")
        reply = self._ask(dict(path=str(path), sql=sql))
        if reply is None:
            return Result("killed", error="The process was stopped at the hard time or memory limit")
        if "failure" in reply:
            raise RuntimeError(f"Database {path}: {reply['failure']}")
        rows = tuple(tuple(bytes.fromhex(v["hex"]) if isinstance(v, dict) else v for v in row) for row in reply.pop("rows"))
        return Result(rows=rows, **reply)

    def _about(self, path, what):
        reply = self._ask({"path": str(path), what: True})
        if reply is None or "failure" in reply:
            raise RuntimeError(f"No {what} for {path}: {reply}")
        return reply[what]

    def schema(self, path):
        return self._about(path, "schema")

    def columns(self, path):
        """Pairs of table and column name."""
        return [tuple(pair) for pair in self._about(path, "columns")]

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
        verdict = _assign(left, right)
        return "order" if verdict == "same" else verdict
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
    a = b = [0] * len(left[0])
    if any(len(o) > 1 for o in options):
        a, b, kinds, others = _refine(left, right)
        options = [[j for j in o if others[j] == kind] for o, kind in zip(options, kinds)]
        if Counter(a) != Counter(b) or not all(options):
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

    try:
        return "same" if search(0, frozenset(), a, b) else "values"
    except TimeoutError:
        return "undecided"


def _refine(left, right):
    """Numbers for the rows and columns of both tables. Rows or columns that can stand for each other always get the same number.

    A row is described by its values together with the numbers of their columns, and a column in the same way by its rows. This
    repeats until no more rows or columns become different.
    """
    rows, columns, known = [[0] * len(left[0])] * 2, [[0] * len(left)] * 2, 0
    while True:
        ids = {}
        number = lambda pairs: ids.setdefault(frozenset(Counter(pairs).items()), len(ids))
        columns = [[number(zip(r, column)) for column in table] for r, table in zip(rows, (left, right))]
        found = len(ids)
        ids = {}
        rows = [[number(zip(c, row)) for row in zip(*table)] for c, table in zip(columns, (left, right))]
        found += len(ids)
        if found == known:
            return *rows, *columns
        known = found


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
        if hasattr(connection, "enable_load_extension"):       # Some Python builds do not have it.
            connection.enable_load_extension(False)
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

    def done(status, columns=0, rows=(), error="", reads_table=False):
        return dict(status=status, columns=columns, rows=rows, error=error[:300], seconds=time.monotonic() - started, reads_table=reads_table)

    valid, kind, message = verifier.validate_sql(sql, max_sql_length=config.max_sql_length)
    if not valid:
        return done(kind, error=message)
    connection = connect(path)
    try:
        tables, reads = {t.lower() for t in table_names(connection)}, []
        pages = {p for p, in connection.execute("SELECT rootpage FROM sqlite_master WHERE rootpage > 1")}
        lock(connection, config)

        def authorize(action, first, second, database, source):
            if action == sqlite3.SQLITE_READ and first.lower() in tables and database in (None, "main"):
                reads.append(first)
            return verifier._read_only_authorizer(action, first, second, database, source)
        connection.set_authorizer(authorize)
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
            # The authorizer also reports a CTE that is called like a table, and joins that SQLite leaves out. So the program of
            # the query must open a table or an index too.
            reads_table = False
            if reads:
                connection.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, config.max_sql_length + 100)
                reads_table = any(r[1] == "OpenRead" and r[3] in pages for r in connection.execute("EXPLAIN " + sql))
        except MemoryError:
            return done("result_too_large", error="Out of memory")
        except sqlite3.Error as error:
            _, kind, message = verifier._classify_sqlite_error(error)
            return done(kind, error=message)
        except (ValueError, sqlite3.Warning) as error:         # For example a null character or half a surrogate pair.
            return done("syntax_error", error=str(error))
        return done("ok", columns, rows, reads_table=reads_table)
    finally:
        connection.close()


def table_names(connection):
    return [t for t, in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite@_%' "
                                           "ESCAPE '@' ORDER BY rowid")]


def list_columns(path):
    connection = connect(path)
    try:
        return [(t, c) for t in table_names(connection) for c, in connection.execute("SELECT name FROM pragma_table_info(?)", (t,))]
    finally:
        connection.close()


def describe(path):
    """CREATE TABLE text with columns, types, primary and foreign keys. One line for each table."""
    connection = connect(path)
    try:
        lines = []
        for table in table_names(connection):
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


def work(max_rows):
    sql_score.limit_memory(MEMORY_MB)
    config = verifier.VerifierConfig(**dict(CONFIG, max_rows=max_rows))
    print(json.dumps("ready"), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        try:
            if "schema" in job:
                reply = dict(schema=describe(job["path"]))
            elif "columns" in job:
                reply = dict(columns=list_columns(job["path"]))
            else:
                reply = execute(job["path"], job["sql"], config)
        except (OSError, sqlite3.Error) as error:  # The database is to blame, not the query.
            reply = dict(failure=f"{type(error).__name__}: {error}")
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        sys.exit("Use Runner from Python")
    work(int(sys.argv[2]))
