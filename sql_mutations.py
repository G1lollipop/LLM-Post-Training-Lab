"""Plausible wrong queries, made automatically from a correct one. Only for the query style in sql_structures.py."""
import re

from sql_structures import TOKEN

ENDS = {"AND", "OR", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "UNION", "INTERSECT", "JOIN", "LEFT", "THEN"}
STRICTER = {">=": ">", ">": ">=", "<=": "<", "<": "<="}


def _end(tokens, start, ends=ENDS):
    """Index of the first token after the condition that starts at `start`."""
    depth, between = 0, False
    for i in range(start, len(tokens)):
        token = tokens[i]
        if token == ")" and depth == 0:
            return i
        depth += (token == "(") - (token == ")")
        if depth == 0:
            if token == "AND" and between:
                between = False
            elif token in ends:
                return i
            between = between or token == "BETWEEN"
    return len(tokens)


def mutations(sql, key_of=None, values=None):
    """List of (kind, detail, wrong query). `key_of` maps a foreign key column to the primary key of the same table.
    `values` maps a text value to another value of the same column."""
    t, found = TOKEN.findall(sql), []

    def add(kind, detail, tokens):
        found.append((kind, detail, " ".join(tokens)))

    between = False
    for i, token in enumerate(t):
        before, after = t[i - 1] if i else "", t[i + 1] if i + 1 < len(t) else ""
        is_bound = between and token == "AND"
        between = (between or token == "BETWEEN") and not is_bound
        # Conditions. An AND after ON belongs to the join, but dropping it is the same mistake.
        if token in ("WHERE", "HAVING", "AND", "OR") and not is_bound:
            end = _end(t, i + 1)
            text = " ".join(t[i:end])
            if token in ("WHERE", "HAVING") and end < len(t) and t[end] in ("AND", "OR"):
                add("missing filter", text, t[:i + 1] + t[end + 1:])
            else:
                add("missing filter", text, t[:i] + t[end:])
            if token in ("AND", "OR"):
                add("and/or", f"{token} at {i}", t[:i] + ["OR" if token == "AND" else "AND"] + t[i + 1:])
        # Bounds.
        if token in STRICTER:
            add("off-by-one", f"{token} at {i}", t[:i] + [STRICTER[token]] + t[i + 1:])
        if token.isdigit() and before not in ("THEN", "ELSE", ","):
            for step in (-1, 1):
                add("wrong value" if before == "=" else "off-by-one", f"{before} {token}{step:+d}", t[:i] + [str(int(token) + step)] + t[i + 1:])
        if values and token in values:
            add("wrong value", token, t[:i] + [values[token]] + t[i + 1:])
        # Joins.
        if token == "LEFT":
            add("wrong join", "LEFT JOIN -> JOIN", t[:i] + t[i + 1:])
        if token == "JOIN" and before != "LEFT":
            add("wrong join", f"JOIN {after} -> LEFT JOIN", t[:i] + ["LEFT"] + t[i:])
        if token == "ON":
            end = _end(t, i + 1, ENDS - {"AND"})
            add("wrong join", "no ON: " + " ".join(t[i:end]), t[:i] + t[end:])
        if key_of and token in key_of:
            add("wrong join", f"{token} -> {key_of[token]}", t[:i] + [key_of[token]] + t[i + 1:])
        # Duplicates.
        if token == "DISTINCT":
            add("DISTINCT", "removed at " + str(i), t[:i] + t[i + 1:])
        if token == "COUNT" and t[i + 2] not in ("DISTINCT", "*"):
            add("aggregate", "COUNT(...) -> COUNT(*)", t[:i + 2] + ["*"] + t[_end(t, i + 2, ()):])
        if token in ("SUM", "COUNT") and t[i + 2] not in ("DISTINCT", "*"):
            add("DISTINCT", f"added inside {token}", t[:i + 2] + ["DISTINCT"] + t[i + 2:])
        if token in ("SUM", "MIN", "MAX"):
            add("aggregate", f"{token} at {i}", t[:i] + [dict(SUM="MAX", MIN="MAX", MAX="MIN")[token]] + t[i + 1:])
        if token == "COALESCE":
            end = _end(t, i + 2)
            add("NULL", "no COALESCE", t[:i] + t[i + 2:end - 2] + t[end + 1:])
        if token == "NOT":
            add("negation", f"NOT at {i}", t[:i] + t[i + 1:])
        if token == "IS" and after == "NULL":
            add("negation", f"IS NULL at {i}", t[:i + 1] + ["NOT"] + t[i + 1:])
        if token == "INTERSECT":
            add("and/or", "INTERSECT -> UNION", t[:i] + ["UNION"] + t[i + 1:])
        # Order.
        if token in ("DESC", "ASC"):
            add("order", f"{token} at {i}", t[:i] + ["ASC" if token == "DESC" else "DESC"] + t[i + 1:])
        if token == "ORDER":
            end = _end(t, i + 1)
            add("order", "no ORDER BY", t[:i] + t[end:])
            if "," in t[i:end]:
                comma = max(j for j in range(i, end) if t[j] == ",")
                add("order", "no tie-break", t[:comma] + t[end:])
        if token == "LIMIT":
            add("missing filter", "no LIMIT", t[:i])
    top = re.sub(r"\([^()]*\)", "", re.sub(r"\([^()]*\)", "", re.sub(r"\([^()]*\)", "", sql)))
    for name in ("SUM", "COUNT"):
        spots = [i for i, token in enumerate(t) if token == name and t[i + 2] not in ("DISTINCT", "*")]
        if len(spots) > 1:                         # The same slip in every place, which can cancel out in one of them.
            add("DISTINCT", f"added inside every {name}", [x for i, token in enumerate(t) for x in (
                [token, "DISTINCT"] if i - 1 in spots else [token])])
    if t[1] != "DISTINCT" and "INTERSECT" not in t:
        add("DISTINCT", "added", [t[0], "DISTINCT"] + t[1:])
    if "LIMIT" not in top:
        add("first row only", "LIMIT 1", t + ["LIMIT", "1"])
    return found


def constant(rows):
    """A query that always returns these rows."""
    def literal(value):
        return "NULL" if value is None else str(value) if isinstance(value, int) else "'" + value.replace("'", "''") + "'"
    return "VALUES " + ", ".join("(" + ", ".join(map(literal, row)) + ")" for row in rows)


def empty(width):
    return "SELECT " + ", ".join(["NULL"] * width) + " WHERE 0"
