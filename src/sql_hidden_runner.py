"""The query runner of the hidden-schema environment: spider_sql.Runner, and for every query which tables it really reads.

SQLite says that itself while it compiles the query: its authorizer names every column that is read, and the program of the query names the
tables that it opens. Nothing is guessed from the text. The tables of SQLite itself (sqlite_master, sqlite_sequence, sqlite_stat1, pragma_...)
hold table names, so a query that reads one is not run. spider_sql.py stays unchanged, because finished runs record its hash.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import sqlite3
import subprocess
import sys
import threading

import spider_sql
from spider_sql import Result, Runner
import sql_score
import sql_verifier as verifier

CLOSED = ("sqlite_", "pragma_", "dbstat")              # Beginnings of names. A table of the database itself is never closed.


@dataclass(frozen=True)
class HiddenResult(Result):
    tables: tuple | None = None    # Tables that the query reads, in lower case. None if SQLite cannot compile it.
    closed: bool = False           # It wanted to read a table of SQLite itself, so it did not run.


class HiddenRunner(Runner):
    def _start(self):
        """As in Runner, with this file as the script."""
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
        reply = super()._ask(job)
        self.about = reply.pop("about", {}) if reply else {}
        return reply

    def run(self, path, sql):
        self.about = {}
        result = super().run(path, sql)
        tables = self.about.get("tables")
        return HiddenResult(**vars(result), tables=None if tables is None else tuple(tables), closed=self.about.get("closed", False))


# ---- Inside the worker ----

def inspect(path, sql, config):
    """dict(tables, closed) of one query. It is compiled, but not run."""
    if not verifier.validate_sql(sql, max_sql_length=config.max_sql_length)[0]:
        return dict(tables=None, closed=False)
    connection = spider_sql.connect(path)
    try:
        tables, used, closed = {t.lower() for t in spider_sql.table_names(connection)}, [], []
        pages = {page: table.lower() for page, table in connection.execute("SELECT rootpage, tbl_name FROM sqlite_master WHERE rootpage > 1")}
        spider_sql.lock(connection, config)
        connection.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, config.max_sql_length + 100)

        def authorize(action, first, second, database, source):
            if action == sqlite3.SQLITE_READ:
                name = first.lower()
                if name.startswith(CLOSED) and name not in tables:
                    closed.append(name)
                    return sqlite3.SQLITE_DENY
                # Without a column the database is unknown, and `first` may be a WITH part that is called like a table. OpenRead decides then.
                if name in tables and database == "main":
                    used.append(name)
            return verifier._read_only_authorizer(action, first, second, database, source)
        connection.set_authorizer(authorize)
        try:
            for row in connection.execute("EXPLAIN " + sql):
                if row[1] == "OpenRead" and row[4] == 0 and pages.get(row[3]) in tables:
                    used.append(pages[row[3]])
        except (MemoryError, ValueError, sqlite3.Error, sqlite3.Warning):
            return dict(tables=None, closed=bool(closed))
        return dict(tables=list(dict.fromkeys(used)), closed=False)
    finally:
        connection.close()


def work(max_rows):
    sql_score.limit_memory(spider_sql.MEMORY_MB)
    config = verifier.VerifierConfig(**dict(spider_sql.CONFIG, max_rows=max_rows))
    print(json.dumps("ready"), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        try:
            if "schema" in job:
                reply = dict(schema=spider_sql.describe(job["path"]))
            elif "columns" in job:
                reply = dict(columns=spider_sql.list_columns(job["path"]))
            else:
                about = inspect(job["path"], job["sql"], config)
                reply = (dict(status="forbidden_statement", columns=0, rows=[], error="A closed table", seconds=0.0, reads_table=False) if about["closed"]
                         else spider_sql.execute(job["path"], job["sql"], config))
                reply["about"] = about
        except (OSError, sqlite3.Error) as error:      # The database is to blame, not the query.
            reply = dict(failure=f"{type(error).__name__}: {error}")
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        sys.exit("Use HiddenRunner from Python")
    work(int(sys.argv[2]))
