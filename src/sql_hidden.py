"""The SQL agent without the schema in the prompt. The model must find tables and columns with tool calls before it can write its query.

Three tools: `list_tables` gives all names, `describe_table` gives the columns and keys of one table, `execute_sql` runs a query. The answer
is the last query that ran, judged as in sql_agent.py. Lookups earn nothing: they are only counted. Needs no torch, apart from
`installed()`. See docs/sql-spider/HIDDEN_SCHEMA_PLAN.md.
"""
from contextlib import contextmanager
import re
from unittest.mock import patch

import sql_agent
from sql_agent import CALL, DONE, END, MARKS, RESERVED, TOOL, Episode, clean, encode, observation_text, observe
from sql_verifier import _tokenize_sql

MAX_CALLS = 8          # Calls in one episode, valid or not. One list, five tables (the most a correct query of the RL part needs), two queries.
SHOWN_BYTES = 1_500    # Of a lookup. No table and no list of tables in Spider is longer, so nothing is cut there.

LIST = dict(type="function", function=dict(
    name="list_tables", description="Return the names of all tables of the database.", parameters=dict(type="object", required=[], properties={})))
DESCRIBE = dict(type="function", function=dict(
    name="describe_table", description="Return the columns, types and keys of one table.",
    parameters=dict(type="object", required=["table"], properties=dict(table=dict(type="string", description="Name of the table")))))
TOOLS = [LIST, DESCRIBE, TOOL]
PARAMETER = dict(list_tables=None, describe_table="table", execute_sql="query")
RULES = ("The last query you run is your answer. Only its result counts, and it must read a table. If it fails or is not the answer, "
         "run a better one. Then finish with a short reply without a call.")
SYSTEM = ("You answer a question about a SQLite database with one SQL query. You do not see its tables, so look them up first.\n"
          "Call list_tables for the names of all tables, describe_table for the columns and keys of one table, and execute_sql to run a query and "
          f"see its real output. You have at most {MAX_CALLS} calls, one in each reply.\n" + RULES)
# To measure how much can be guessed: the same questions without any way to look something up.
BLIND = ("You answer a question about a SQLite database with one SQL query. You do not see its tables and cannot look them up, so guess their names.\n"
         f"Call execute_sql to run a query and see its real output. You have at most {MAX_CALLS} calls, one in each reply.\n" + RULES)

LOOKUP = re.compile(r"<tool_call>\s*<function=list_tables>\s*</function>\s*</tool_call>")
CATALOG = re.compile(r"\bsqlite_(?:temp_)?(?:master|schema)\b|\bpragma", re.I)
ERRORS = dict(
    several_calls="Only one call in each reply. Nothing was run.",
    text_after_call="The reply must end with the call. Nothing was run.",
    unknown_tool="There is no such tool. Nothing was run.",
    malformed_call="The call does not have the required format. Nothing was run.",
    unknown_table="There is no such table.",
    catalog_query="This table of SQLite is closed. Use list_tables and describe_table.")


# ---- Parser ----

def parse(text):
    """(kind, content) of one finished turn, as in sql_agent.parse, but a call is ("call", (tool, argument))."""
    if RESERVED.search(text):
        return "forged", None
    counts = [text.count(mark) for mark in MARKS]
    if not any(counts):
        return "reply", None
    if counts[0] > 1 or counts[2] > 1:
        return "invalid", "several_calls"
    whole = counts[:4] == [1] * 4
    found = (CALL if counts[4:] == [1, 1] else LOOKUP).search(text) if whole and counts[4:] in ([1, 1], [0, 0]) else None
    if not found:
        return "invalid", "malformed_call"
    if text[found.end():].strip():
        return "invalid", "text_after_call"
    if found.re is LOOKUP:
        return "call", ("list_tables", None)
    if found[1] not in PARAMETER:
        return "invalid", "unknown_tool"
    return ("call", (found[1], found[3].strip())) if found[2] == PARAMETER[found[1]] else ("invalid", "malformed_call")


def call_text(tool, value=None):
    """A call as the chat template writes it."""
    inside = "" if value is None else f"<parameter={PARAMETER[tool]}>\n{value}\n</parameter>\n"
    return f"<tool_call>\n<function={tool}>\n{inside}</function>\n</tool_call>"


# ---- Tables of a task and of a query ----

def plain(name):
    return name.strip().strip("\"'`[]").strip().lower()


def tables_of(task, runner):
    """{plain name: its CREATE TABLE line}, in the order of the database."""
    names = list(dict.fromkeys(table for table, _ in runner.columns(task["path"])))
    lines = task["schema"].split("\n")
    if len(names) != len(lines):
        raise ValueError(f"The schema of {task['db_id']} does not have one line for each table")
    return {plain(n): line for n, line in zip(names, lines, strict=True)}


def prepare(items, runner, **options):
    """Tasks of sql_agent.prepare with their tables. Dev and test stay closed there."""
    tasks, known = sql_agent.prepare(items, runner, **options), {}
    for task in tasks:
        if task["path"] not in known:
            known[task["path"]] = tables_of(task, runner)
        task["tables"] = known[task["path"]]
        task["needed"] = named(task["query"], task["tables"])
        if not 0 < len(task["needed"]) <= MAX_CALLS - 2:
            raise ValueError(f"No supervised trace is possible for {task['id']}")
    return tasks


def named(sql, tables):
    """The tables of the database that a query names after FROM, JOIN or a comma between them, in the order of the text."""
    found, inside, expected = [], False, False
    try:
        tokens = _tokenize_sql(sql)
    except ValueError:                                 # An open quote or comment. Such a query cannot run.
        return found
    for token in tokens:
        word = token.value.upper() if token.kind == "word" else ""
        if word in ("FROM", "JOIN"):
            inside = expected = True
        elif word in ("SELECT", "WHERE", "ON", "USING", "GROUP", "HAVING", "ORDER", "LIMIT", "UNION", "INTERSECT", "EXCEPT"):
            inside = expected = False
        elif token.kind == "comma":
            expected = inside
        elif expected and token.kind != "lparen" and plain(token.value) not in ("main", ".", ""):
            if plain(token.value) in tables and plain(token.value) not in found:
                found.append(plain(token.value))
            expected = False
    return found


# ---- Observations ----

def written(line):
    """The name of a table as it must be written in a query. A line is `CREATE TABLE name (...);`, and the name can be quoted."""
    return re.match(r'CREATE TABLE ("(?:[^"]|"")*"|\w+) \(', line)[1]


def listed(tables):
    return clean(f"{sql_agent.plural(len(tables), 'table')}: {', '.join(map(written, tables.values()))}", SHOWN_BYTES)


def closing(calls_left):
    return "" if calls_left else "\nNo calls left. Finish with a short reply."


# ---- Episodes ----

class HiddenEpisode(Episode):
    """The endings and the reward of Episode, with two lookup tools. A task with `blind` has only execute_sql."""

    def __init__(self, task, runner):
        super().__init__(task, runner)
        self.named, self.described = None, []          # Whether the names were listed, and the tables described so far.

    def step(self, text, ended):
        if self.status is not None:
            raise RuntimeError("Episode already stopped")
        kind, content = parse(text)
        if kind != "forged" and not ended:
            kind = "out_of_tokens"
        elif kind in ("call", "invalid") and len(self.turns) == MAX_CALLS:
            kind = "out_of_turns"
        if kind == "call":
            kind, content = self._allowed(*content)
        tool = content[0] if kind == "call" else content if kind == "invalid" else kind
        self.turns.append([text, bool(ended), "call" if tool == "execute_sql" else tool])                      # "call" is a query, as in Episode.
        if kind not in ("call", "invalid"):
            self.status = self._score(None) if kind == "reply" else kind
            self.first = self.last = None
            return None
        left = MAX_CALLS - len(self.turns)
        if kind == "invalid":
            return f"Error: {ERRORS[content]}{closing(left)}"
        if tool == "list_tables":
            self.named = True
            return listed(self.task["tables"]) + closing(left)
        if tool == "describe_table":
            if content[1] not in self.described:
                self.described.append(content[1])
            return clean(self.task["tables"][content[1]], SHOWN_BYTES) + closing(left)
        used, known = named(content[1], self.task["tables"]), list(self.described)
        result = self._run(content[1])
        self.queries[-1].update(tables=used, unseen=[t for t in used if t not in known])
        observation = observe(result, left)
        self.seen += "".join(line + "\n" for line in observation.split("\n") if line.startswith("["))
        return observation

    def _allowed(self, tool, value):
        """The call, or why it is refused. The names of the tables are only in the lookups, so that every lookup is counted."""
        if tool != "execute_sql" and self.task.get("blind"):
            return "invalid", "unknown_tool"
        if tool == "describe_table":
            return ("call", (tool, plain(value))) if plain(value) in self.task["tables"] else ("invalid", "unknown_table")
        return ("invalid", "catalog_query") if tool == "execute_sql" and CATALOG.search(value) else ("call", (tool, value))

    def record(self):
        return dict(super().record(), listed=bool(self.named), described=self.described, needed=self.task["needed"])


def share(some, everything):
    return sum(map(bool, some)) / len(everything) if everything else None


def is_grounded(sample):
    last = sample["queries"][-1]
    return bool(last["tables"]) and not last["unseen"]


def found_all(sample):
    return set(sample["needed"]) <= set(sample["described"])


def failure(sample):
    """Why an episode earned nothing. A failed search comes first, however the episode ended: a needed table was never described."""
    if not found_all(sample):
        return "table_missing"
    if sample["status"] in ("out_of_turns", "out_of_tokens", "forged"):
        return "did_not_finish"
    return "failed_query" if sample["status"] in ("sql_error", "no_query", "no_table") else "wrong_result"


def lookups(records):
    """How the episodes look things up. The shares are of all episodes, unless the name says otherwise.

    grounded    every table of the last query was described before it ran
    guessed     a last query ran, and it names a table that was never described, or no table of the database at all
    """
    samples = [s for r in records for s in r["samples"]]
    calls = [sum(kind not in ("reply", "forged", "out_of_tokens", "out_of_turns") for _, _, kind in s["turns"]) for s in samples]
    grounded = [s for s in samples if s["queries"] and is_grounded(s)]
    guessed = [s for s in samples if s["queries"] and not is_grounded(s)]
    right = [s for s in samples if s["reward"]]

    def before(sample):
        kinds = [kind for _, _, kind in sample["turns"]]
        return kinds[:kinds.index("call")] if "call" in kinds else kinds
    return dict(
        calls=sum(calls) / max(len(calls), 1), most_calls=max(calls, default=0), queries=sum(len(s["queries"]) for s in samples) / max(len(samples), 1),
        listed_first=share(["list_tables" in before(s) for s in samples], samples),
        described_first=share(["describe_table" in before(s) for s in samples], samples),
        grounded=share(grounded, samples), guessed=share(guessed, samples),
        right_when_grounded=share([s["reward"] for s in grounded], grounded), right_when_guessed=share([s["reward"] for s in guessed], guessed),
        guessed_of_right=share([not is_grounded(s) for s in right], right),
        described=sum(len(s["described"]) for s in samples) / max(len(samples), 1), needed=sum(len(s["needed"]) for s in samples) / max(len(samples), 1),
        failures={k: share([not s["reward"] and failure(s) == k for s in samples], samples) for k in ("table_missing", "did_not_finish", "failed_query", "wrong_result")},
        found_all_needed=share([found_all(s) for s in samples], samples),
        by_needed_tables={name: dict(questions=len(some), right=share([s["reward"] for s in some], some), found_all_needed=share([found_all(s) for s in some], some),
                                     table_missing=share([not s["reward"] and not found_all(s) for s in some], some)) for name, some in (
            ("one", [s for s in samples if len(s["needed"]) == 1]), ("several", [s for s in samples if len(s["needed"]) > 1]))})


# ---- Prompt and scripted traces ----

def trace_calls(task):
    """(tool, value, observation) of a scripted trace: list the tables, describe those of the correct query, run it.

    The choice of the tables comes from the correct query. So a trace shows a perfect search without a wrong turn, which no model has made.
    """
    steps = [("list_tables", None, listed(task["tables"]))]
    steps += [("describe_table", written(line), clean(line, SHOWN_BYTES)) for line in map(task["tables"].get, task["needed"])]
    return steps + [("execute_sql", task["query"], observe(task["gold"], MAX_CALLS - len(steps) - 1))]


def question_text(task):
    return f"Question: {task['question']}"


def messages(task, examples=()):
    chat = [dict(role="system", content=BLIND if task.get("blind") else SYSTEM)]
    for example in examples:
        chat.append(dict(role="user", content=question_text(example)))
        for tool, value, observation in trace_calls(example)[-1 if task.get("blind") else 0:]:
            call = dict(type="function", function=dict(name=tool, arguments={} if value is None else {PARAMETER[tool]: value}))
            chat += [dict(role="assistant", content="", tool_calls=[call]), dict(role="tool", content=observation)]
        chat.append(dict(role="assistant", content=DONE))
    return chat + [dict(role="user", content=question_text(task))]


def prompt_ids(tok, task, examples=()):
    return encode(tok, tok.apply_chat_template(messages(task, examples), tools=[TOOL] if task.get("blind") else TOOLS, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False))


def trace(tok, task):
    """(tokens, flags). Flag 1 marks the calls, the last reply and the end token of each."""
    parts = [(prompt_ids(tok, task), 0)]
    for tool, value, observation in trace_calls(task):
        parts += [(encode(tok, call_text(tool, value) + END), 1), (encode(tok, observation_text(observation)), 0)]
    parts.append((encode(tok, DONE + END), 1))
    return [t for ids, _ in parts for t in ids], [flag for ids, flag in parts for _ in ids]


@contextmanager
def installed():
    """The rollout, traces and updates of sql_agent_train with this environment. That file stays unchanged, because finished runs record its hash."""
    import sql_agent_train as training
    with patch.multiple(training, Episode=HiddenEpisode, prompt_ids=prompt_ids, trace=trace):
        yield training
