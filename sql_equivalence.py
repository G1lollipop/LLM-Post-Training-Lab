"""Proofs that a changed query is equivalent to the correct one for every database in one DOMAIN.

A query is rewritten with the RULES below. Each rule keeps the result on every database in the domain. If two queries end up
the same, they are equivalent there. If they do not, nothing is known. This is not a general prover: the rules only accept
the query forms that the templates in sql_structures.py and their mutations have. Any other form stays unchanged. The correct
query must have a fixed result, so its LIMIT needs an ORDER BY without ties, as in all templates.
"""
from collections import Counter
import re

from sql_structures import TOKEN

# SQLite does not enforce the first part: an INTEGER column accepts 46.5. sql_audit.check_domain tests every database it uses.
DOMAIN = ("Databases as the generator makes them: whole numbers or NULL in INTEGER columns, text or NULL in TEXT columns, all "
          "constraints of the CREATE TABLE statements hold, and every foreign key has its row")
RULES = {
    0: "Both are the same query",
    1: "For whole numbers, > 3 is >= 4 and < 3 is <= 2",
    2: "LEFT JOIN is JOIN if every row has a match, or if WHERE, a later JOIN or HAVING rejects the rows without one",
    3: "COUNT of a column that is never NULL counts the rows",
    4: "COUNT(DISTINCT id or name) counts the rows if every row has a different one",
    5: "DISTINCT changes nothing if the rows are already different",
    6: "LIMIT changes nothing if there is always exactly one row",
    7: "COUNT(*) over a grouped subquery does not depend on the column that the subquery returns"}
CLAUSES = ("SELECT", "FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT")
COMPARISONS = {"=": lambda a, b: a == b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "<>": lambda a, b: a != b}
AGGREGATES = {"COUNT", "SUM", "MIN", "MAX"}
WHOLE = {"id", "fk", "top", "num", "opt", "qty", "year"}      # The roles of INTEGER columns.
NUMBER = re.compile(r"[0-9]{1,9}")
VALUE = re.compile(r"[0-9]{1,9}|'.*'|\(SELECT .*\)", re.S)     # A number, a text or a subquery.
# Columns that give one row for the whole table: COUNT(*), an aggregate of one column, or the difference of two counts.
ONE_ROW = re.compile(r"COUNT \( \* \)|(COUNT|SUM|MIN|MAX) \( (DISTINCT )?[\w.]+ \)|"
                     r"COUNT \( CASE WHEN [\w.]+ (=|<>) '[^']*' THEN 1 END \) - COUNT \( CASE WHEN [\w.]+ (=|<>) '[^']*' THEN 1 END \)")
COUNTED = re.compile(r"\(SELECT (\w+) FROM (\w+) GROUP BY (\w+) HAVING COUNT \( \* \) (=|<>|>=|<=|>|<) [0-9]+\)")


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
            if "ORDER" in flat or "LIMIT" in flat:
                return flat                        # They belong to the whole query, not to its last SELECT.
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
        # Sources: [table name, alias, is LEFT JOIN, conditions of ON]
        start, left = [], False
        for part in _split(self.clause.get("FROM", []), "JOIN"):
            next_left = part[-1:] == ["LEFT"]
            head, *on = _split(part[:-1] if next_left else part, "ON")
            conditions = _split(on[0], "AND") if on else []
            if len(on) > 1 or not (len(head) == 1 or len(head) == 3 and head[1] == "AS") \
                    or any(len(c) != 3 or c[1] not in COMPARISONS and c[1] not in "<>" for c in conditions):
                return                             # Not a FROM of the templates, so no rule applies.
            start.append([head[0], head[-1], left, conditions])
            left = next_left
        self.sources, self.tables = start, tables
        self.known = all(s[0] in tables for s in start)
        self._bounds()
        self.distinct = self.clause["SELECT"][:1] == ["DISTINCT"]
        self.columns = _split(self.clause["SELECT"][self.distinct:], ",")
        one_row = self._one_row()
        # Without ORDER BY, LIMIT may pick other rows after any change.
        self.fixed = "LIMIT" not in self.clause or "ORDER" in self.clause
        if self.known:
            self._links()
            if self.fixed:
                self._joins()
            self._counts()
        self._subquery()
        self._different(one_row)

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

    def _bounds(self):
        """Rule 1. The whole condition must be `x > number`, where x is an INTEGER column, a count, or SUM, MIN or MAX of one."""
        for word, part in self.clause.items():
            for i in range(1, len(part) - 1):
                if part[i] not in (">", "<") or not NUMBER.fullmatch(part[i + 1]) \
                        or part[i + 2:i + 3] not in ([], ["AND"], ["OR"], ["THEN"], [")"]):
                    continue
                start, whole = i - 1, (self.find(part[i - 1]) or [0, 0])[1] in WHOLE
                if part[i - 1] == ")":
                    start = next((j for j in (i - 4, i - 5) if j >= 0 and part[j] in AGGREGATES), i)
                    inside = part[start + 2:i - 1]
                    whole = part[start:start + 1] == ["COUNT"] or len(inside) == 1 and (self.find(inside[0]) or [0, 0])[1] in WHOLE
                if whole and part[start - 1:start] in ([], ["AND"], ["OR"], ["WHEN"], ["("]) and word in ("SELECT", "WHERE", "HAVING"):
                    self.used.append(1)
                    part[i:i + 2] = [part[i] + "=", str(int(part[i + 1]) + (1 if part[i] == ">" else -1))]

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
        """Rule 2. WHERE counts only if all of it is `column comparison value`, joined by AND."""
        filters = _split(self.clause.get("WHERE", []), "AND")
        if not all(len(f) == 3 and self.find(f[0]) and (f[1] in COMPARISONS or f[1] in "<>") and VALUE.fullmatch(f[2]) for f in filters):
            filters = []
        for _ in self.sources:
            for i, source in enumerate(self.sources):
                if not source[2]:
                    continue
                child = next((c for c, p in self.parent.items() if p == i), None)
                has_match = child is not None and child < i and not self.sources[child][2] and len(source[3]) == 1
                compared = any(f and self.find(f[0])[0] == i for f in filters)
                joined_later = any(not later[2] and any(c[1] == "=" and i in [(self.find(t) or [None])[0] for t in (c[0], c[2])]
                                                        for c in later[3]) for later in self.sources[i + 1:])
                if has_match or compared or joined_later or self._having_rejects(i):
                    source[2] = False
                    self.used.append(2)

    def _having_rejects(self, i):
        """A main row without a match gives one row in which source i is NULL. True if HAVING drops the groups that have only
        such rows, and nothing else in the query notices them."""
        having, keys = self.clause.get("HAVING", []), _split(self.clause.get("GROUP", [])[1:], ",")
        if not having or i != self.grain or i not in self.parent or i != len(self.sources) - 1 or set(self.clause) & {"WHERE", "ORDER"}:
            return False
        keys, shown = ([self.find(c[0]) if len(c) == 1 else None for c in part] for part in (keys, self.columns))
        if None in keys + shown or any(source == i or (source, "id") not in keys for source, _ in shown):
            return False
        mine = [t for t in having if (self.find(t) or [None])[0] == i]
        # Rejected if the condition is false for a group of one row.
        if having[:4] == ["COUNT", "(", "*", ")"] and len(having) == 6 and having[5].isdigit():
            return (self.parent[i], "id") in keys and having[4] in COMPARISONS and not COMPARISONS[having[4]](1, int(having[5]))
        if not mine or any(source == i for source, _ in keys):
            return False
        # These ignore NULL, and are 0 or NULL for a group with nothing else.
        if having[:3] == ["COUNT", "(", "DISTINCT"] and len(having) == 7 and having[6].isdigit():
            return having[5] in COMPARISONS and not COMPARISONS[having[5]](0, int(having[6]))
        if having[0] in ("MIN", "MAX", "SUM") and having[2:4] == [mine[0], ")"] and len(having) == 6 and having[5].isdigit():
            return having[4] in COMPARISONS
        # SUM(CASE WHEN x = 1 THEN y ELSE 0 END) > SUM(CASE WHEN x = 2 THEN y ELSE 0 END) is 0 > 0.
        sums = [having[:13], having[14:]]
        return len(having) == 27 and having[13] == ">" and all(s[:4] == ["SUM", "(", "CASE", "WHEN"] and s[5] == "=" and s[7] == "THEN"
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
        """Rule 7. Only SELECT COUNT(*) FROM (SELECT column FROM table GROUP BY column HAVING COUNT(*) = 2)."""
        form = COUNTED.fullmatch(self.sources[0][0])
        if form and len(self.sources) == 1 and self.sources[0][1] == self.sources[0][0] and self.columns == [["COUNT", "(", "*", ")"]] \
                and set(self.clause) <= {"SELECT", "FROM", "LIMIT"} and {form[1], form[3]} <= set(self.tables.get(form[2], ())):
            self.used.append(7)
            self.sources[0][0] = self.sources[0][1] = "(SELECT 1" + form[0][len("(SELECT " + form[1]):]

    def _one_row(self):
        """Rule 6. The result always has exactly one row."""
        if set(self.clause) & {"GROUP", "HAVING"} or not all(ONE_ROW.fullmatch(" ".join(c)) for c in self.columns):
            return False
        limit = self.clause.get("LIMIT", [])
        if len(limit) == 1 and NUMBER.fullmatch(limit[0]) and int(limit[0]) > 0:
            del self.clause["LIMIT"]
            self.used.append(6)
        return "LIMIT" not in self.clause

    def _different(self, one_row):
        """Rule 5."""
        keys = _split(self.clause["GROUP"][1:], ",") if "GROUP" in self.clause else None
        different = one_row
        if self.known and self.fixed and not one_row:
            shown = [self.find(c[0]) for c in self.columns if len(c) == 1]
            unique = {s for s, role in filter(None, shown) if role in ("id", "name") and not self.sources[s][2]}
            if keys is not None:
                different = all(k in self.columns or len(k) == 1 and (self.find(k[0]) or [0, 0])[1] == "id"
                                and self.find(k[0])[0] in unique for k in keys)
            else:
                different = self.grain in unique or len(unique) == len(self.sources)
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
