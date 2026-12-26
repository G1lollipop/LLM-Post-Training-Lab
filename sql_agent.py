"""Multi-turn SQL environment: prompt, parser, observations, episodes, and supervised traces with exact loss masks.

The policy writes one turn at a time. A turn is either one call of `execute_sql` in Qwen's own format, or the final answer: a
reply without a call that has exactly one SQL code block. Only this file writes observations, and only the query in the final
block is scored. Needs no torch. See SQL_AGENT.md.
"""
from dataclasses import dataclass, field
import json
import re

import spider_data
from spider_sql import Runner, compare, is_ordered
from sql_score import FENCE

MAX_CALLS = 3          # Turns with a call, valid or not. The turn after the last one must be the final answer.
MAX_NEW = 512          # Tokens the policy may write in one episode, all turns together, with end tokens.
MAX_PROMPT = 1_280     # Tokens of the prompt without examples. Longer questions are left out.
SHOWN_ROWS = 10
SHOWN_CELL = 100       # Characters of one text value.
SHOWN_BYTES = 800      # UTF-8 bytes of all rows, or of an error text. A token has at least one byte.

END = "<|im_end|>"
STOPS = (END, "<|endoftext|>")       # Both end a turn. The base model was pretrained with the second one.
TOOL = dict(type="function", function=dict(
    name="execute_sql",
    description="Run one read-only SQLite query on the database and return the first rows of its result.",
    parameters=dict(type="object", required=["query"], properties=dict(
        query=dict(type="string", description="One SELECT statement for SQLite")))))
SYSTEM = (f"You answer a question about a SQLite database with one SQL query. You see the tables, but not their contents.\n"
          f"Call execute_sql to run a query and see its real output. You have at most {MAX_CALLS} calls, one in each reply. If the "
          "output shows a mistake, correct the query.\n"
          "To finish, reply without a call and give the final query in one ```sql code block. Only the result of that query counts, and it must read a table.")

# Text that only the environment or the chat format may write.
RESERVED = re.compile(r"</?tool_response|<\|[A-Za-z_]+\|>")
MARKS = ("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>")
CALL = re.compile(r"<tool_call>\s*<function=([^>\n]*)>\s*<parameter=([^>\n]*)>(.*)</parameter>\s*</function>\s*</tool_call>", re.S)
INVALID = dict(
    several_calls="Only one call in each reply. Nothing was run.",
    text_after_call="The reply must end with the call. Nothing was run.",
    unknown_tool="The only tool is execute_sql. Nothing was run.",
    malformed_call="The call does not have the required format with one parameter named query. Nothing was run.")


def parse(text):
    """(kind, content) of one finished turn. Total: every string has exactly one meaning.

    ("forged", None)     has text that only the environment may write
    ("invalid", code)    tries to call, but not exactly once, correctly and at the end. The code is a key of INVALID
    ("call", sql)
    ("answer", sql)      no call, and exactly one code block without a label or labelled as SQL
    ("no_answer", None)  everything else
    """
    if RESERVED.search(text):
        return "forged", None
    counts = [text.count(mark) for mark in MARKS]
    if any(counts):
        if counts[0] > 1 or counts[2] > 1:
            return "invalid", "several_calls"
        found = CALL.search(text) if counts == [1] * len(MARKS) else None
        if not found:
            return "invalid", "malformed_call"
        if text[found.end():].strip():
            return "invalid", "text_after_call"
        if found[1] != "execute_sql":
            return "invalid", "unknown_tool"
        return ("call", found[3].strip()) if found[2] == "query" else ("invalid", "malformed_call")
    block = FENCE.search(text) if text.count("```") == 2 else None
    return ("answer", block[1].strip()) if block and block[1].strip() else ("no_answer", None)


# ---- Observations ----

def clean(text, limit):
    """Text from the database or from SQLite, which may repeat text of the model. Without "<" it cannot hold a chat marker."""
    raw = text.encode("utf-8", "replace").replace(b"<", rb"\u003c")
    return raw.decode() if len(raw) <= limit else raw[:limit].decode("utf-8", "ignore") + "… (cut)"


def shown(value):
    if isinstance(value, bytes):
        return f"blob of {len(value)} bytes"
    return value[:SHOWN_CELL] + "…" if isinstance(value, str) and len(value) > SHOWN_CELL else value


def plural(count, noun):
    return f"{count} {noun}{'s' * (count != 1)}"


def observe(result, calls_left):
    """What the policy sees after a call. `result` is a Result, or a code of INVALID."""
    if isinstance(result, str):
        lines = [f"Error: {INVALID[result]}"]
    elif not result.ok:
        lines = [f"Error ({result.status}): {clean(' '.join(result.error.split()), SHOWN_BYTES)}"]
    else:
        lines, room = [f"{plural(len(result.rows), 'row')}, {plural(result.columns, 'column')}"], SHOWN_BYTES
        for row in result.rows[:SHOWN_ROWS]:
            line = clean(json.dumps(list(map(shown, row)), ensure_ascii=False), SHOWN_BYTES)
            size = len(line.encode())
            if size > room and len(lines) > 1:
                break
            lines.append(line)
            room -= size
        if len(result.rows) >= len(lines):
            lines.append(f"({plural(len(result.rows) - len(lines) + 1, 'more row')} not shown)")
    if not calls_left:
        lines.append("No calls left. Reply with the final query.")
    return "\n".join(lines)


def observation_text(content):
    """Everything between the end token of one turn and the first token of the next one, as the chat template writes it."""
    return (f"\n<|im_start|>user\n<tool_response>\n{content}\n</tool_response>{END}\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def call_text(sql):
    return f"<tool_call>\n<function=execute_sql>\n<parameter=query>\n{sql}\n</parameter>\n</function>\n</tool_call>"


def answer_text(sql):
    return f"```sql\n{sql}\n```"


# ---- Questions and episodes ----

def prepare(items, runner, *, final=False):
    """Tasks: the items with the text of their tables and the result of their correct query. Refuses dev and test items.

    `final` is only for sql_main_score.py, after everything is locked. Its items may bring their own `path`.
    """
    schemas, tasks = {}, []
    for item in items:
        if not item["id"].startswith("train-") and final is not True:
            raise PermissionError("Only training questions may be used here")
        path = item.get("path") or spider_data.database(item["db_id"])
        if path not in schemas:
            schemas[path] = runner.schema(path)
        gold = runner.run(path, item["query"])
        if not gold.ok or not gold.reads_table:
            raise ValueError(f"The correct query of {item['id']} fails or reads no table: {gold.status}")
        tasks.append(dict(id=item["id"], db_id=item["db_id"], path=path, schema=schemas[path], question=item["question"],
                          query=item["query"], gold=gold, ordered=is_ordered(item["query"])))
    return tasks


@dataclass
class Episode:
    """One attempt at one task. `status` is None until it stops, and only `correct` earns a reward.

    correct, wrong    the final query ran
    sql_error         the final query failed or was stopped
    no_table          the final query reads no table of the database, whatever its result is
    no_answer         a reply without a call and without exactly one SQL block
    forged            the policy wrote text that only the environment may write
    out_of_tokens     a turn without end token, even if it looks complete
    out_of_turns      another call after the last allowed one
    """
    task: dict
    runner: Runner
    status: str | None = None
    turns: list = field(default_factory=list)          # [text, ended, kind]
    queries: list = field(default_factory=list)        # Everything that ran, the final query last.
    seen: str = ""                                     # All rows shown.
    facts: dict = field(default_factory=dict)
    first: object = None

    @property
    def reward(self):
        return int(self.status == "correct")

    def step(self, text, ended):
        """Take one turn without its end token. Return the observation, or None if the episode stopped."""
        if self.status is not None:
            raise RuntimeError("Episode already stopped")
        kind, content = parse(text)
        if kind != "forged" and not ended:
            kind = "out_of_tokens"
        elif kind in ("call", "invalid") and len(self.turns) == MAX_CALLS:
            kind = "out_of_turns"
        self.turns.append([text, bool(ended), content if kind == "invalid" else kind])
        if kind in ("call", "invalid"):
            result = content if kind == "invalid" else self._run(content)
            observation = observe(result, MAX_CALLS - len(self.turns))
            self.seen += "".join(line + "\n" for line in observation.split("\n") if line.startswith("["))
            return observation
        self.status = self._score(content) if kind == "answer" else kind
        self.first = None                              # May hold many rows.
        return None

    def stop(self):
        """No tokens are left for another turn."""
        self.status, self.first = "out_of_tokens", None

    def _run(self, sql):
        result = self.runner.run(self.task["path"], sql)
        self.queries.append(dict(sql=sql, status=result.status, seconds=round(result.seconds, 3),
                                 verdict=compare(self.task["gold"], result, self.task["ordered"])))
        self.first = self.first or result
        return result

    def _score(self, sql):
        first = self.first
        result = self._run(sql)
        if not result.ok:
            return "sql_error"
        self.facts = dict(
            rows=len(result.rows), columns=result.columns,
            copied=sorted(literals(sql) & literals(self.seen, True) - literals(self.task["question"], True)),
            changed=bool(first and (not first.ok or compare(result, first, self.task["ordered"]) != "same")))
        if not result.reads_table:
            return "no_table"
        return "correct" if self.queries[-1]["verdict"] == "same" else "wrong"

    def record(self):
        return dict(status=self.status, reward=self.reward, turns=self.turns, queries=self.queries, **self.facts)


def literals(text, prose=False):
    """Numbers and quoted strings of a query, or numbers and words of other text. Only used to flag copied results."""
    text = text.lower()
    numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text))
    if prose:
        return numbers | set(re.findall(r"\w+", text)) | set(re.findall(r'"([^"\n]*)"', text))
    return numbers | {s for pair in re.findall(r"'([^']*)'|\"([^\"]*)\"", text) for s in pair if s}


def summary(records):
    """Counts of one set of episodes, for logs and reports."""
    samples = [s for r in records for s in r["samples"]]
    right = [s for s in samples if s["reward"]]
    kinds = [kind for s in samples for _, _, kind in s["turns"]]
    share = lambda some, all_: len(some) / len(all_) if all_ else None
    return dict(
        episodes=len(samples), score=share(right, samples),
        mixed=share([r for r in records if 0 < sum(s["reward"] for s in r["samples"]) < len(r["samples"])], records),
        changed=share([s for s in samples if s.get("changed")], samples),
        repaired=share([s for s in right if s["queries"][0]["verdict"] != "same"], samples),
        broken=share([s for s in samples if not s["reward"] and s["queries"] and s["queries"][0]["verdict"] == "same"], samples),
        called=share([s for s in samples if s["turns"][0][2] == "call"], samples),
        invalid=share([k for k in kinds if k in INVALID or k in ("forged", "no_answer", "out_of_turns")], kinds),
        failed_queries=share([q for s in samples for q in s["queries"] if q["status"] != "ok"], [q for s in samples for q in s["queries"]]),
        no_table=share([s for s in samples if s["status"] == "no_table"], samples),
        # What helps to notice wrong queries that were rewarded.
        right_one_row=share([s for s in right if s["rows"] == 1], right),
        right_one_value=share([s for s in right if s["rows"] * s["columns"] == 1], right),
        right_copied=share([s for s in right if s["copied"]], right),
        undecided=sum(q["verdict"] == "undecided" for s in samples for q in s["queries"]),
        statuses={k: sum(s["status"] == k for s in samples) for k in sorted({s["status"] for s in samples})},
        kinds={k: kinds.count(k) for k in sorted(set(kinds))}, turns=len(kinds) / max(len(samples), 1),
        tokens=sum(s["tokens"] for s in samples) / max(len(samples), 1), longest=max((s["length"] for s in samples), default=0),
        query_seconds=sum(q["seconds"] for s in samples for q in s["queries"]))


# ---- Prompt, traces and masks ----

def question_text(task):
    return f"{task['schema']}\n\nQuestion: {task['question']}"


VISIBLE = ("missing_schema", "syntax_error", "runtime_error", "multiple_statements")                      # Errors that depend only on the query.


def corrected(task, sql, runner):
    """The task with a failed attempt of the model, for a trace that shows how to correct it. None if the attempt has no visible error:
    the model must not learn to doubt a result that looks fine."""
    result = runner.run(task["path"], sql)
    return dict(task, attempt=dict(sql=sql, observation=observe(result, MAX_CALLS - 1))) if result.status in VISIBLE else None


def failed_first(sample):
    return bool(sample["queries"]) and sample["queries"][0]["status"] != "ok"


def repair(records):
    """What follows a failed first query, as counts of episodes."""
    failed = [s for r in records for s in r["samples"] if failed_first(s)]
    return dict(failed=len(failed), then_tried_another=sum(map(tried_another, failed)), then_right=sum(s["reward"] for s in failed))


def tried_another(sample):
    """After a failed first query, was a different one run later? Spaces, case and a last semicolon make no difference."""
    first, *later = [" ".join(q["sql"].lower().split()).rstrip("; ") for q in sample["queries"]]
    return any(sql != first for sql in later)


def trace_turns(task):
    """The correct query as a call, its real output, and the same query as the final answer."""
    return [call_text(task["query"]), observe(task["gold"], MAX_CALLS - 1), answer_text(task["query"])]


def messages(task, examples=()):
    chat = [dict(role="system", content=SYSTEM)]
    for example in examples:
        _, observation, answer = trace_turns(example)
        call = dict(type="function", function=dict(name="execute_sql", arguments=dict(query=example["query"])))
        chat += [dict(role="user", content=question_text(example)), dict(role="assistant", content="", tool_calls=[call]),
                 dict(role="tool", content=observation), dict(role="assistant", content=answer)]
    return chat + [dict(role="user", content=question_text(task))]


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def prompt_ids(tok, task, examples=()):
    return encode(tok, tok.apply_chat_template(messages(task, examples), tools=[TOOL], tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False))


def trace(tok, task):
    """(tokens, flags). Flag 1 marks what the model must learn: the call, the answer and the end token of each.

    A task from corrected() starts with the failed attempt and its real error. Both have flag 0, so the model never learns to fail."""
    call, observation, answer = trace_turns(task)
    before = []
    if "attempt" in task:
        before = [(encode(tok, call_text(task["attempt"]["sql"]) + END), 0), (encode(tok, observation_text(task["attempt"]["observation"])), 0)]
        observation = observe(task["gold"], MAX_CALLS - 2)
    parts = [(prompt_ids(tok, task), 0), *before, (encode(tok, call + END), 1), (encode(tok, observation_text(observation)), 0),
             (encode(tok, answer + END), 1)]
    return [t for ids, _ in parts for t in ids], [flag for ids, flag in parts for _ in ids]
