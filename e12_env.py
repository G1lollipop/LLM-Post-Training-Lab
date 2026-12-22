"""E12 environment: at most two model turns with one optional calculator call.

The environment is pure and deterministic. It sees only the text of each model turn, so a saved
episode can be replayed exactly without a model.
"""
from dataclasses import dataclass, field
from fractions import Fraction
import json
import re

from gsm8k_metrics import parse_prediction

MAX_CHARS = 200        # Expression length.
MAX_TOKENS = 64        # Numbers, operators and brackets. Also bounds the work, so no clock is needed.
MAX_DEPTH = 12         # Nested brackets and signs.
MAX_DIGITS = 15        # Digits in one written number.
MAX_BITS = 256         # Numerator or denominator of any intermediate value.

TOOL = dict(type="function", function=dict(
    name="calculator",
    description="Evaluate one arithmetic expression exactly. Supports numbers, + - * / and parentheses.",
    parameters=dict(type="object", required=["expression"], properties=dict(
        expression=dict(type="string", description="The expression, for example (12 + 30) * 4 / 7")))))

RESERVED = ("<tool_response>", "</tool_response>", "<|im_start|>")
CALL = re.compile(r"<tool_call>\s*<function=calculator>\s*<parameter=expression>(?P<expression>[^<]*)"
                  r"</parameter>\s*</function>\s*</tool_call>\s*\Z")
LEXEME = re.compile(r"\s*(?:(?P<number>[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?(?![0-9,])|[0-9]+(?:\.[0-9]+)?)|(?P<op>[-+*/()]))")


class CalculatorError(ValueError):
    """A rejected expression. The message is the error code shown to the model."""


def _lex(expression):
    if len(expression) > MAX_CHARS:
        raise CalculatorError("too_long")
    text, at, tokens = expression.strip(), 0, []
    if not text:
        raise CalculatorError("empty")
    while at < len(text):
        match = LEXEME.match(text, at)
        if not match:
            raise CalculatorError("syntax")
        if len(tokens) == MAX_TOKENS:
            raise CalculatorError("too_complex")
        number = match["number"]
        if number:
            number = number.replace(",", "")
            if len(number.replace(".", "")) > MAX_DIGITS:
                raise CalculatorError("too_large")
            tokens.append(Fraction(number))
        else:
            tokens.append(match["op"])
        at = match.end()
    return tokens


def evaluate(expression):
    """Exact value and the list of (left, operator, right, value) steps. Recursive descent, never eval."""
    tokens, steps, at = _lex(expression), [], 0

    def peek():
        return tokens[at] if at < len(tokens) else None

    def take():
        nonlocal at
        at += 1
        return tokens[at - 1]

    def apply(left, op, right):
        if op == "/" and right == 0:
            raise CalculatorError("division_by_zero")
        value = (left + right if op == "+" else left - right if op == "-"
                 else left * right if op == "*" else left / right)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
            raise CalculatorError("too_large")
        steps.append((left, op, right, value))
        return value

    def atom(depth):
        if depth > MAX_DEPTH:
            raise CalculatorError("too_complex")
        token = peek()
        if isinstance(token, Fraction):
            return take()
        if token in ("+", "-"):
            sign = take()
            value = atom(depth + 1)
            return -value if sign == "-" else value
        if token == "(":
            take()
            value = chain(("+", "-"), depth + 1)
            if peek() != ")":
                raise CalculatorError("syntax")
            take()
            return value
        raise CalculatorError("syntax")

    def chain(ops, depth):
        operand = (lambda: chain(("*", "/"), depth)) if "+" in ops else (lambda: atom(depth))
        value = operand()
        while peek() in ops:
            op = take()
            value = apply(value, op, operand())
        return value

    value = chain(("+", "-"), 0)
    if at != len(tokens):
        raise CalculatorError("syntax")
    return value, steps


def show(value):
    """Plain decimal text. Repeating decimals are rounded half-even to six places."""
    if value.denominator == 1:
        return str(value.numerator)
    scaled = round(value * 10 ** 6)
    whole, part = divmod(abs(scaled), 10 ** 6)
    text = f"{whole}.{part:06}".rstrip("0").rstrip(".")
    return "-" + text if scaled < 0 else text


def calculate(expression):
    """Typed observation: a result or an error code."""
    try:
        return dict(type="result", value=show(evaluate(expression)[0]))
    except CalculatorError as error:
        return dict(type="error", code=str(error))


@dataclass
class Episode:
    """State machine for one task. `status` is None until the episode stops.

    correct, wrong    a parsed final line
    no_answer         stopped without a valid final line
    capped            generated-token budget ran out
    forged            the model wrote an environment-only marker
    repeated_call     more than one call, in one turn or across turns
    """
    gold: int
    tools: bool = True
    status: str | None = None
    expression: str | None = None
    observation: dict | None = None
    turns: list = field(default_factory=list)

    @property
    def called(self):
        return self.observation is not None

    @property
    def reward(self):
        return int(self.status == "correct")

    def step(self, text, ended):
        """Take one model turn without its end token. Return the observation text, or None when stopped."""
        if self.status is not None:
            raise RuntimeError("Episode already stopped")
        self.turns.append([text, bool(ended)])
        calls = text.count("<tool_call>") if self.tools else 0
        if any(marker in text for marker in RESERVED):
            self.status = "forged"
        elif calls > 1 or (calls and self.called):
            self.status = "repeated_call"
        elif not ended:
            self.status = "capped"
        elif calls:
            match = CALL.search(text)
            self.expression = match["expression"].strip() if match else None
            self.observation = calculate(self.expression) if match else dict(type="error", code="malformed_call")
            return json.dumps(self.observation)
        else:
            value = parse_prediction(text)
            self.status = "no_answer" if value is None else "correct" if value == self.gold else "wrong"
        return None

    def record(self):
        return dict(status=self.status, reward=self.reward, called=self.called, expression=self.expression,
                    observation=self.observation, turns=self.turns)


def replay(record, gold, tools=True):
    """Rebuild an episode from its saved model turns."""
    episode = Episode(gold, tools)
    for text, ended in record["turns"]:
        episode.step(text, ended)
    return episode.record()


# Chat format. These strings follow the model's own template, which a test checks when the tokenizer is present.
SYSTEM = ("You may call the calculator at most once. Call it when the arithmetic is hard to do reliably, with one "
          "expression that computes the final answer. If the arithmetic is easy, answer without a call. "
          "After a tool result, finish with the required last line.")
USER = ("Solve this problem. Keep any working short, then put the final numerical answer on its own last line. "
        "Use exactly four # signs, one space, and the number, with no units or trailing punctuation.\n"
        "Required last line format:\n#### <number>\n\nProblem: {question}")


def messages(question, tools):
    system = [dict(role="system", content=SYSTEM)] if tools else []
    return system + [dict(role="user", content=USER.format(question=question))]


def prompt_text(tokenizer, question, tools):
    return tokenizer.apply_chat_template(messages(question, tools), tools=[TOOL] if tools else None,
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)


def observation_text(observation):
    """Everything between the end token of turn one and the first token of turn two."""
    return (f"\n<|im_start|>user\n<tool_response>\n{observation}\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def call_text(expression):
    return ("<tool_call>\n<function=calculator>\n<parameter=expression>\n" + expression +
            "\n</parameter>\n</function>\n</tool_call>")
