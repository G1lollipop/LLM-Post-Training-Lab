"""Proofs that a changed query always gives the same result as the correct one. Only for the query style in sql_structures.py.

A query is rewritten with the RULES below. Each rule keeps the result on every database that respects the CREATE TABLE
statements: integer columns hold integers, ids and names are unique, only `opt` can be NULL, and every foreign key has its
row. If two queries end up the same, they are equivalent. If they do not, nothing is known.
"""
from collections import Counter

from sql_structures import TOKEN

RULES = {
    0: "Both are the same query",
    1: "For integers, > 3 is >= 4 and < 3 is <= 2",
    2: "LEFT JOIN is JOIN if every row has a match, or if WHERE, a later JOIN or HAVING rejects the rows without one",
    3: "COUNT of a column that is never NULL counts the rows",
    4: "COUNT(DISTINCT id or name) counts the rows if every row has a different one",
    5: "DISTINCT changes nothing if the rows are already different",
    6: "LIMIT changes nothing if there is always exactly one row",
    7: "COUNT(*) over a grouped subquery does not depend on the column that the subquery returns"}
CLAUSES = ("SELECT", "FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT")
COMPARISONS = {"=": lambda a, b: a == b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "<>": lambda a, b: a != b}
AGGREGATES = {"COUNT", "SUM", "MIN", "MAX"}


def canonical(sql, schema, used=None):
    """The rewritten query. The numbers of the rules that changed something are appended to `used`."""
    tables = {t["table"]: {v if isinstance(v, str) else v[0]: k for k, v in t.items() if k not in ("table", "one", "many")}
              for t in schema.values() if isinstance(t, dict)}
    return " ".join(_query(TOKEN.findall(sql), tables, [] if used is None else used))


def proof(a, b, schema):
    """The rules that prove a and b equivalent, or None without a proof."""
    used_a, used_b = [], []
    if canonical(a, schema, used_a) != canonical(b, schema, used_b):
        return None
    x, y = Counter(used_a), Counter(used_b)
    if TOKEN.findall(a) == TOKEN.findall(b):
        return [0]
    return sorted(set((x - y) + (y - x)) or set(x))


def _query(tokens, tables, used):
    """Subqueries become one token, so the rules below only see their own SELECT."""
    flat, i = [], 0
    while i < len(tokens):
        if tokens[i:i + 2] == ["(", "SELECT"]:
            depth, end = 1, i + 1
            while depth and end < len(tokens):
                depth += (tokens[end] == "(") - (tokens[end] == ")")
                end += 1
            flat.append("(" + " ".join(_query(tokens[i + 1:end - 1], tables, used)) + ")")
            i = end
        else:
            flat.append(tokens[i])
            i += 1
    for word in ("INTERSECT", "UNION"):
        if word in flat:
            at = flat.index(word)
            return _query(flat[:at], tables, used) + [word] + _query(flat[at + 1:], tables, used)
    return _Select(flat, tables, used).tokens() if flat[0] == "SELECT" else flat


def _split(tokens, word):
    """Split at a word outside brackets."""
    parts, depth = [[]], 0
    for token in tokens:
        depth += (token == "(") - (token == ")")
        if token == word and depth == 0:
            parts.append([])
        else:
            parts[-1].append(token)
    return parts


class _Select:
    def __init__(self, tokens, tables, used):
        self.original, self.clause, self.sources, self.used, word = tokens, {}, [], used, None
        for token in tokens:
            if token in CLAUSES:
                word = token
                if word in self.clause:
                    return                         # Not a valid query. Without sources no rule applies.
                self.clause[word] = []
            elif token != "ASC":
                self.clause[word].append(token)
        for word, part in self.clause.items():
            for i, token in enumerate(part[:-1]):  # Rule 1.
                if token in (">", "<") and part[i + 1].isdigit():
                    used.append(1)
                    part[i:i + 2] = [token + "=", str(int(part[i + 1]) + (1 if token == ">" else -1))]
        self.distinct = self.clause["SELECT"][:1] == ["DISTINCT"]
        self.columns = _split(self.clause["SELECT"][self.distinct:], ",")
        # Sources: [table name, alias, is LEFT JOIN, conditions of ON]
        start, left = [], False
        for part in _split(self.clause.get("FROM", []), "JOIN"):
            head, *on = _split(part, "ON")
            next_left = part[-1:] == ["LEFT"]
            head, on = [t for t in head if t != "LEFT"], [t for t in sum(on, []) if t != "LEFT"]
            start.append([head[0] if head else "", head[-1] if head else "", left, _split(on, "AND") if on else []])
            left = next_left
        self.sources, self.tables = start, tables
        self.known = all(s[0] in tables for s in start)
        if self.known:
            self._links()
            self._joins()
            self._counts()
        self._subquery()
        self._rows()

    def find(self, token):
        """(source number, role of the column) or None."""
        prefix, _, column = token.rpartition(".")
        for i, (table, alias, *_) in enumerate(self.sources):
            if self.known and (prefix == alias or not prefix and len(self.sources) == 1) and column in self.tables[table]:
                return i, self.tables[table][column]
        return None

    def name(self, source, role):
        table, alias, *_ = self.sources[source]
        column = next(c for c, r in self.tables[table].items() if r == role)
        return column if "." not in " ".join(self.original) else f"{alias}.{column}"

    def _links(self):
        """parent[i] = j if source i has a foreign key to source j. grain = the source that every row has at most once."""
        self.parent, linked = {}, 0
        for i, source in enumerate(self.sources[1:], 1):
            for condition in source[3]:
                ends = [self.find(t) for t in condition if t != "="]
                if len(condition) == 3 and condition[1] == "=" and None not in ends and i in (ends[0][0], ends[1][0]):
                    for (child, key), (parent, unique) in (ends, ends[::-1]):
                        # fk points to the table with `num`, top to the table with `region`.
                        target = {"fk": "num", "top": "region"}.get(key)
                        if target and unique == "id" and child != parent and target in self.tables[self.sources[parent][0]].values():
                            self.parent[child] = parent
                            linked += 1
        bottom = [i for i in range(len(self.sources)) if i not in self.parent.values()]
        self.grain = bottom[0] if len(bottom) == 1 and linked == len(self.parent) == len(self.sources) - 1 else None

    def _joins(self):
        """Rule 2."""
        where = self.clause.get("WHERE", [])
        filters = [] if len(_split(where, "OR")) > 1 else _split(where, "AND")
        for _ in self.sources:
            for i, source in enumerate(self.sources):
                if not source[2]:
                    continue
                child = next((c for c, p in self.parent.items() if p == i), None)
                has_match = child is not None and child < i and not self.sources[child][2] and len(source[3]) == 1
                compared = any(len(f) > 2 and f[1] in (*COMPARISONS, ">", "<", "IN", "BETWEEN", "LIKE") and (self.find(f[0]) or [None])[0] == i
                               for f in filters)
                joined_later = any(not later[2] and any(len(c) == 3 and c[1] == "=" and i in [(self.find(t) or [None])[0] for t in (c[0], c[2])]
                                                        for c in later[3]) for later in self.sources[i + 1:])
                if has_match or compared or joined_later or self._having_rejects(i):
                    source[2] = False
                    self.used.append(2)

    def _having_rejects(self, i):
        """A main row without a match gives one row in which source i is NULL. True if HAVING drops the groups that have only
        such rows, and nothing else in the query notices them."""
        having, keys = self.clause.get("HAVING", []), _split(self.clause.get("GROUP", [])[1:], ",")
        outside = sum(self.columns, []) + self.clause.get("ORDER", [])
        if i != self.grain or i not in self.parent or i != len(self.sources) - 1 or set(outside) & AGGREGATES \
                or any((self.find(t) or [None])[0] == i for t in outside):
            return False
        mine = [t for t in having if (self.find(t) or [None])[0] == i]
        keys = [self.find(k[0]) for k in keys if len(k) == 1]
        # Rejected if the condition is false for a group of one row.
        if having[:4] == ["COUNT", "(", "*", ")"] and len(having) == 6 and having[5].isdigit():
            return (self.parent[i], "id") in keys and having[4] in COMPARISONS and not COMPARISONS[having[4]](1, int(having[5]))
        if not mine or None in keys or any(source == i for source, _ in keys):
            return False
        # These ignore NULL, and are 0 or NULL for a group with nothing else.
        if having[:3] == ["COUNT", "(", "DISTINCT"] and len(having) == 7 and having[6].isdigit():
            return having[5] in COMPARISONS and not COMPARISONS[having[5]](0, int(having[6]))
        if having[0] in ("MIN", "MAX", "SUM") and having[2:4] == [mine[0], ")"] and len(having) == 6 and having[5].isdigit():
            return having[4] in COMPARISONS
        # SUM(CASE WHEN x = 1 THEN y ELSE 0 END) > SUM(CASE WHEN x = 2 THEN y ELSE 0 END) is 0 > 0.
        half = len(having) // 2
        sums = [having[:half], having[half + 1:]]
        return having[half] == ">" and all(s[:4] == ["SUM", "(", "CASE", "WHEN"] and s[5] == "=" and s[7] == "THEN"
                                           and s[9:] == ["ELSE", "0", "END", ")"] and s[4] in mine and s[8] in mine for s in sums)

    def _counts(self):
        """Rules 3 and 4."""
        for part in (*self.columns, self.clause.get("HAVING", []), self.clause.get("ORDER", [])):
            i = 0
            while i < len(part):
                distinct = part[i + 2:i + 3] == ["DISTINCT"]
                at = i + 2 + distinct
                found = self.find(part[at]) if part[i] == "COUNT" and part[at + 1:at + 2] == [")"] else None
                if found and found[1] != "opt":
                    source, role = found
                    if role in ("id", "name") and distinct:
                        role, distinct = "id", source != self.grain
                    if not distinct:
                        role = "id"
                    inside = ["*"] if not distinct and not self.sources[source][2] else ["DISTINCT"] * distinct + [self.name(source, role)]
                    if part[i + 2:at + 1] != inside:
                        self.used.append(4 if "DISTINCT" in part[i + 2:at + 1] else 3)
                        part[i + 2:at + 1] = inside
                i += 1

    def _subquery(self):
        """Rule 7."""
        inner = self.sources[0][0].split(" ") if len(self.sources) == 1 else []
        if self.columns == [["COUNT", "(", "*", ")"]] and inner[:1] == ["(SELECT"] and inner[2:3] == ["FROM"] and "GROUP" in inner:
            self.used.append(7)
            self.sources[0][0] = self.sources[0][1] = " ".join(["(SELECT", "1"] + inner[2:])

    def _rows(self):
        """Rules 5 and 6."""
        keys = _split(self.clause["GROUP"][1:], ",") if "GROUP" in self.clause else None
        one_row = keys is None and "HAVING" not in self.clause and any(set(c) & AGGREGATES for c in self.columns)
        limit = self.clause.get("LIMIT")
        if one_row and limit and len(limit) == 1 and int(limit[0]) > 0:
            del self.clause["LIMIT"]
            self.used.append(6)
        if one_row:
            different = True
        elif self.known:
            shown = [self.find(c[0]) for c in self.columns if len(c) == 1]
            unique = {s for s, role in filter(None, shown) if role in ("id", "name") and not self.sources[s][2]}
            if keys is not None:
                different = all(k in self.columns or len(k) == 1 and (self.find(k[0]) or [0, 0])[1] == "id"
                                and self.find(k[0])[0] in unique for k in keys)
            else:
                different = self.grain in unique or len(unique) == len(self.sources)
        else:
            different = False
        if self.distinct and different:
            self.distinct = False
            self.used.append(5)

    def tokens(self):
        if not self.sources:
            return self.original
        out = ["SELECT"] + ["DISTINCT"] * self.distinct + sum(([","] * bool(i) + c for i, c in enumerate(self.columns)), []) + ["FROM"]
        for i, (table, alias, left, on) in enumerate(self.sources):
            out += ["LEFT"] * left + ["JOIN"] * bool(i) + [table] + ["AS", alias] * (alias != table)
            out += ["ON"] * bool(on) + sum((["AND"] * bool(j) + c for j, c in enumerate(on)), [])
        return out + sum(([word] + self.clause[word] for word in CLAUSES[2:] if word in self.clause), [])
