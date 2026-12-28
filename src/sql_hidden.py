"""The SQL agent without the schema in the prompt. The model must find tables and columns with tool calls before it can write its query.

Three tools: `list_tables` gives all names, `describe_table` gives the columns and keys of one table, `execute_sql` runs a query. The answer
is the last query that ran, judged as in sql_agent.py. Lookups earn nothing: they are only counted. Which tables a query reads comes from
SQLite, so every episode needs the runner of sql_hidden_runner.py. Needs no torch, apart from `installed()`. See
docs/sql-spider/HIDDEN_SCHEMA_PLAN.md.
"""
from collections import Counter
from contextlib import contextmanager
import re
from unittest.mock import patch

import sql_agent
from sql_agent import CALL, DONE, END, MARKS, RESERVED, TOOL, Episode, clean, encode, observation_text, observe

MAX_CALLS = 8          # Calls in one episode, valid or not. One list, five tables (the most a correct query of the RL part needs), two queries.
SHOWN_BYTES = 1_500    # Of a lookup. No table and no list of tables in Spider is longer, so nothing is cut there.
REPEATS = 3            # The third call with the same text ends the episode without a reward. Its answer is known, and it costs T4 time.
ALL_BYTES = 3_000      # Of all observations of one episode together, so that the longest episode is known before the training.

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
    """A name as SQLite compares it: without its quotes, a doubled quote inside is one, and case makes no difference."""
    name = name.strip()
    for first, last in ('""', "''", "``", "[]"):
        if len(name) > 1 and name[0] == first and name[-1] == last:
            return (name[1:-1] if first == "[" else name[1:-1].replace(first * 2, first)).strip().lower()
    return name.lower()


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
        # In the order of the text, for the examples.
        task["needed"] = sorted(task["gold"].tables, key=lambda name: task["query"].lower().find(name))
    return tasks


# ---- Observations ----

def written(line):
    """The name of a table as it must be written in a query. A line is `CREATE TABLE name (...);`, and the name can be quoted."""
    return re.match(r'CREATE TABLE ("(?:[^"]|"")*"|\w+) \(', line)[1]


def listed(tables):
    return clean(f"{sql_agent.plural(len(tables), 'table')}: {', '.join(map(written, tables.values()))}", SHOWN_BYTES)


def same_call(kind, content, text):
    """What two calls must share to be the same one. Spaces and a last semicolon of a query make no difference, but case does, as in 'Ann'."""
    if kind == "invalid":
        return kind, content, text.strip()
    tool, value = content
    return tool, " ".join(value.split()).rstrip("; ") if tool == "execute_sql" else plain(value or "")


def closing(calls_left):
    return "" if calls_left else "\nNo calls left. Finish with a short reply."


# ---- Episodes ----

class HiddenEpisode(Episode):
    """The endings and the reward of Episode, with two lookup tools. A task with `blind` has only execute_sql.

    One more ending: `repeated`, the same call for the third time.
    """

    def __init__(self, task, runner):
        super().__init__(task, runner)
        self.named, self.described = None, []          # Whether the names were listed, and the tables described so far.
        self.calls, self.room = Counter(), ALL_BYTES

    def step(self, text, ended):
        if self.status is not None:
            raise RuntimeError("Episode already stopped")
        kind, content = parse(text)
        if kind != "forged" and not ended:
            kind = "out_of_tokens"
        elif kind in ("call", "invalid") and len(self.turns) == MAX_CALLS:
            kind = "out_of_turns"
        if kind in ("call", "invalid"):
            same = same_call(kind, content, text)
            self.calls[same] += 1
            if self.calls[same] == REPEATS:
                kind = "repeated"
        if kind == "call":
            kind, content, result = self._allowed(*content)
        tool = content[0] if kind == "call" else content if kind == "invalid" else kind
        self.turns.append([text, bool(ended), "call" if tool == "execute_sql" else tool])                      # "call" is a query, as in Episode.
        if kind not in ("call", "invalid"):
            self.status = self._score(None) if kind == "reply" else kind
            self.first = self.last = None
            return None
        left = MAX_CALLS - len(self.turns)
        observation = self._answer(kind, content, tool, result if kind == "call" else None)
        if len(observation.encode()) > self.room:
            observation = clean(observation, self.room) + "\nNo room for more output in this episode."
        self.room = max(0, self.room - len(observation.encode()))
        if tool == "execute_sql":
            self.seen += "".join(line + "\n" for line in observation.split("\n") if line.startswith("["))
        return observation + closing(left)

    def _answer(self, kind, content, tool, result):
        if kind == "invalid":
            return f"Error: {ERRORS[content]}"
        if tool == "list_tables":
            self.named = True
            return listed(self.task["tables"])
        if tool == "describe_table":
            if content[1] not in self.described:
                self.described.append(content[1])
            return clean(self.task["tables"][content[1]], SHOWN_BYTES)
        # `tables` is None if SQLite cannot compile the query. Nobody knows then what it wanted to read.
        used = None if result.tables is None else list(result.tables)
        self.queries[-1].update(tables=used, unseen=None if used is None else [t for t in used if t not in self.described])
        return observe(result, 1)                      # closing() has the hint about the last call.

    def _allowed(self, tool, value):
        """The call and its result, or why it is refused. The names of the tables are only in the lookups, so that every lookup is counted."""
        if tool != "execute_sql" and self.task.get("blind"):
            return "invalid", "unknown_tool", None
        if tool == "describe_table":
            return ("call", (tool, plain(value)), None) if plain(value) in self.task["tables"] else ("invalid", "unknown_table", None)
        if tool == "execute_sql":
            before = (self.first, self.last, self.before)
            result = self._run(value)
            if result.closed:                          # It did not run, so it is not the answer.
                self.queries.pop()
                self.first, self.last, self.before = before
                return "invalid", "catalog_query", None
            return "call", (tool, value), result
        return "call", (tool, value), None

    def record(self):
        return dict(super().record(), listed=bool(self.named), described=self.described, needed=self.task["needed"])


def share(some, everything):
    return sum(map(bool, some)) / len(everything) if everything else None


def compiled(sample):
    """SQLite could compile the last query, so the tables that it reads are known."""
    return bool(sample["queries"]) and sample["queries"][-1]["tables"] is not None


def is_guess(sample):
    return compiled(sample) and bool(sample["queries"][-1]["unseen"])


def found_all(sample):
    return set(sample["needed"]) <= set(sample["described"])


def failure(sample):
    """Why an episode earned nothing. A failed search comes first, however the episode ended: a needed table was never described."""
    if not found_all(sample):
        return "table_missing"
    if sample["status"] in ("out_of_turns", "out_of_tokens", "repeated", "forged"):
        return "did_not_finish"
    return "failed_query" if sample["status"] in ("sql_error", "no_query", "no_table") else "wrong_result"


ENDINGS = ("reply", "forged", "out_of_tokens", "out_of_turns", "repeated")
TOOL_CALLS = ("call", "list_tables", "describe_table")


def lookups(records):
    """How the episodes look things up. The shares are of all episodes, unless the name says otherwise.

    listed_first, described_first    a query was tried, and the names or a table were looked up before the first one
    grounded    every table that the last query reads was described before it ran
    guessed     the last query reads a table that was never described before it. Unknown for a query that SQLite cannot compile
    """
    samples = [s for r in records for s in r["samples"]]
    calls = [sum(kind not in ENDINGS for _, _, kind in s["turns"]) for s in samples]
    guessed = [s for s in samples if is_guess(s)]
    grounded = [s for s in samples if compiled(s) and not is_guess(s)]
    right = [s for s in samples if s["reward"]]

    def first(sample, tool):
        kinds = [kind for _, _, kind in sample["turns"]]
        return "call" in kinds and tool in kinds[:kinds.index("call")]
    return dict(
        calls=sum(calls) / max(len(calls), 1), most_calls=max(calls, default=0), queries=sum(len(s["queries"]) for s in samples) / max(len(samples), 1),
        listed_first=share([first(s, "list_tables") for s in samples], samples), described_first=share([first(s, "describe_table") for s in samples], samples),
        no_query=share([not s["queries"] for s in samples], samples), repeated=share([s["status"] == "repeated" for s in samples], samples),
        grounded=share(grounded, samples), guessed=share(guessed, samples),
        right_when_grounded=share([s["reward"] for s in grounded], grounded), right_when_guessed=share([s["reward"] for s in guessed], guessed),
        guessed_of_right=share([is_guess(s) for s in right], right),
        different_tables=share([len({frozenset(s["described"]) for s in r["samples"]}) > 1 for r in records], records),
        mixed_after_a_missing_table=share([0 < sum(s["reward"] for s in r["samples"]) < len(r["samples"]) and not all(map(found_all, r["samples"])) for r in records], records),
        described=sum(len(s["described"]) for s in samples) / max(len(samples), 1), needed=sum(len(s["needed"]) for s in samples) / max(len(samples), 1),
        failures={k: share([not s["reward"] and failure(s) == k for s in samples], samples) for k in ("table_missing", "did_not_finish", "failed_query", "wrong_result")},
        found_all_needed=share([found_all(s) for s in samples], samples),
        by_needed_tables={name: dict(questions=len(some), right=share([s["reward"] for s in some], some), found_all_needed=share([found_all(s) for s in some], some),
                                     table_missing=share([not s["reward"] and not found_all(s) for s in some], some)) for name, some in (
            ("one", [s for s in samples if len(s["needed"]) == 1]), ("several", [s for s in samples if len(s["needed"]) > 1]))})


def summary(records):
    """sql_agent.summary, whose `called` and `invalid` know only execute_sql, corrected, and the lookups."""
    samples = [s for r in records for s in r["samples"]]
    kinds = [kind for s in samples for _, _, kind in s["turns"]]
    return dict(sql_agent.summary(records), called=share([s["turns"][0][2] in TOOL_CALLS for s in samples], samples),
                invalid=share([k in ERRORS or k in ("forged", "out_of_turns", "repeated") for k in kinds], kinds), lookups=lookups(records))


# ---- Prompt and scripted traces ----

def trace_calls(task):
    """(tool, value, observation) of a scripted trace: list the tables, describe those of the correct query, run it.

    The choice of the tables comes from the correct query. So a trace shows a perfect search without a wrong turn, which no model has made.
    Only for the three examples of a prompt. No arm is trained on traces.
    """
    if not 0 < len(task["needed"]) <= MAX_CALLS - 2:
        raise ValueError(f"No trace with {MAX_CALLS} calls is possible for {task['id']}")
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
def installed(examples=()):
    """The rollout and the updates of sql_agent_train with this environment. That file stays unchanged, because finished runs record its hash.

    examples: for train(), which plays without examples. Whoever names examples itself gets those.
    """
    import sql_agent_train as training
    prompt = lambda tok, task, named=(): prompt_ids(tok, task, named or examples)
    with patch.multiple(training, Episode=HiddenEpisode, prompt_ids=prompt, trace=trace, summary=summary), patch.object(sql_agent, "MAX_CALLS", MAX_CALLS):
        yield training
