# SQL Execution Verifier

`sql_verifier.py` is a pure standard-library, CPU-only, read-only SQLite execution verifier and JSON test-suite runner.

## Quick Usage

Run a JSON test suite from the command line:

```bash
python -m sql_verifier path/to/cases.json
python -m sql_verifier path/to/cases.json --timeout 0.5 --max-rows 5000 --max-bytes 5242880 --max-sql-length 100000 --json
```

Exit codes:
- `0`: zero false positives, zero false negatives, and zero `gold_error` outcomes.
- `1`: at least one false positive, false negative, or `gold_error`.
- `2`: invalid CLI arguments or malformed JSON/schema.

Programmatic usage:

```python
from sql_verifier import DatabaseSpec, VerifierConfig, verify_sql

result = verify_sql(
    gold_sql="SELECT name FROM users WHERE active = 1",
    candidate_sql="SELECT name AS user_name FROM users WHERE active = 1;",
    visible_dbs=[
        DatabaseSpec("v1", schema_sql=SCHEMA, seed_sql=SEED_1),
        DatabaseSpec("v2", schema_sql=SCHEMA, seed_sql=SEED_2),
    ],
    hidden_dbs=[
        DatabaseSpec("h1", schema_sql=SCHEMA, seed_sql=SEED_HIDDEN),
    ],
    order_sensitive=False,
    config=VerifierConfig(timeout_seconds=1.0, max_rows=10_000, max_bytes=10 * 1024 * 1024),
)

# Training-time callers should pass visible_dbs only (leaving hidden_dbs=()).
# visible_summary() is a projection only: verify_sql still executes hidden_dbs
# when they are provided, so reserve hidden_dbs for evaluation.
visible_only = result.visible_summary()
```

## JSON Test-Case Schema

The top-level JSON value is either a list of case objects or an object containing `"cases": [...]`.

Required fields per case:
- `schema_sql` (`str`): `CREATE TABLE` statements. May be `""` only when every database entry specifies `db_path`.
- `databases` (`list`): database entries. Each entry is either:
  - a `str` (treated as `seed_sql` with `is_hidden: false`), or
  - an object with `seed_sql` (`str`) or `db_path` (`str`), plus optional `id` / `db_id` (`str`), optional `schema_sql` (`str` override), and optional `is_hidden` (`bool`, default `false`).
- `gold_sql` (`str`): non-empty reference query.
- `candidate_sql` (`str`): query to verify (may be `""` for negative syntax tests).
- `expected_correct` (`bool`): strict JSON boolean.
- `reason` (`str`): brief explanation of the test case.

Optional fields per case:
- `hidden_databases` (`list`): extra database entries forced to `is_hidden: true`. Setting `"is_hidden": false` inside `hidden_databases` raises `ValueError`.
- `order_sensitive` (`bool`, default `false`): strict JSON boolean.
- `id` (`str`, default `case_<index>`): identifier shown in reports.
- `category` (`str`, default `"uncategorized"`): category label.

At least one database must be present across `databases` and `hidden_databases`. Invalid JSON, missing required fields, or wrong field types raise `ValueError`.

Example:

```json
{
  "cases": [
    {
      "id": "distinct_check",
      "category": "duplicates",
      "schema_sql": "CREATE TABLE items (id INTEGER, tag TEXT);",
      "databases": [
        {"id": "db_empty", "seed_sql": ""},
        {"id": "db_dups", "seed_sql": "INSERT INTO items VALUES (1, 'a'), (2, 'a');"}
      ],
      "hidden_databases": [
        {"id": "db_hidden", "seed_sql": "INSERT INTO items VALUES (1, 'b'), (2, 'b'), (3, 'c');"}
      ],
      "gold_sql": "SELECT DISTINCT tag FROM items",
      "candidate_sql": "SELECT tag FROM items",
      "expected_correct": false,
      "order_sensitive": false,
      "reason": "Missing DISTINCT returns duplicate rows on populated databases."
    }
  ]
}
```

## Outcome Flags

| `error_type` | `syntax_valid` | `execution_ok` | `result_match` | Meaning |
| --- | :---: | :---: | :---: | --- |
| `none` | `True` | `True` | `True` | Matched gold result |
| `syntax_error` | `False` | `False` | `False` | Empty SQL, oversized SQL (`max_sql_length`), unclosed/unrecognized token, incomplete input, or SQLite syntax error |
| `forbidden_statement` | `False` | `False` | `False` | Blocked statement, pragma, DDL/DML, or function |
| `multiple_statements` | `False` | `False` | `False` | More than one statement or extra `;` separator |
| `missing_schema` | `True` | `False` | `False` | Missing table/view/column/function or ambiguous column |
| `runtime_error` | `True` | `False` | `False` | Other SQLite runtime failure |
| `timeout` | `True` | `False` | `False` | Exceeded wall-clock timeout |
| `result_too_large` | `True` | `False` | `False` | Exceeded `max_rows` or `max_bytes` |
| `gold_error` | candidate | candidate | `False` | Gold query failed; never treated as a match |
| `schema_mismatch` | `True` | `True` | `False` | Column count (arity) differs (checked even for 0 rows) |
| `value_mismatch` | `True` | `True` | `False` | Row multiset differs from gold |
| `order_mismatch` | `True` | `True` | `False` | `order_sensitive=True` and multiset matches, but row order differs |

## Read-Only Security and Comparison Notes

- Every query runs on a fresh isolated connection (in-memory from `schema_sql` + `seed_sql`, or `?mode=ro` URI for `db_path`).
- `verify_sql()` rejects any `DatabaseSpec` with `is_hidden=True` passed in `visible_dbs` before executing any query.
- After setup, the verifier sets `PRAGMA trusted_schema = OFF`, `PRAGMA query_only = ON`, calls `enable_load_extension(False)` when available, applies SQLite engine limits via `Connection.setlimit` when available (Python 3.11+: `SQLITE_LIMIT_LENGTH`, `SQLITE_LIMIT_SQL_LENGTH`, `SQLITE_LIMIT_ATTACHED=0`, `SQLITE_LIMIT_LIKE_PATTERN_LENGTH`), and installs a strict `set_authorizer` allowlist (`SELECT`, `READ` on `main`/`temp`/unnamed CTEs, `RECURSIVE`, and non-blocked `FUNCTION` calls). Functions `load_extension`, `fts3_tokenizer`, `randomblob`, `zeroblob`, `printf`, `format`, `edit`, `writefile`, and `readfile` are explicitly denied (`printf` and `format` are denied because SQLite silently returns `NULL` instead of raising `SQLITE_TOOBIG` when their output exceeds `SQLITE_LIMIT_LENGTH`).
- Input SQL UTF-8 byte length is checked against `max_sql_length` (default `100000`) before tokenization.
- Column names/aliases are ignored; column count is strictly enforced.
- Type tags keep `NULL`, numbers, `str` (case- and whitespace-sensitive), and `bytes` (`BLOB`) distinct so `NULL`, `0`, `""`, `"0"`, and `b""` never collide.
- For core `INTEGER`, `TEXT`, and `NULL` workloads requiring exact typed multiset comparison, pass `VerifierConfig(float_rel_tol=0.0, float_abs_tol=0.0)`. Under zero tolerances, integer pairs and all finite integral floats (including values above `2**53`) normalize to exact integer keys and compare with full precision.
- Under the default non-zero tolerances (`float_rel_tol=1e-9`, `float_abs_tol=1e-9`), `1` equals `1.0`, `-0.0` normalizes to `0.0`, and `math.isclose` applies to float comparisons (so distinct large integral floats such as `9007199254740994.0` and `9007199254740996.0` match under `rel_tol=1e-9`, while `int`/`int` pairs and `int` vs `float` comparisons with `abs(int) > 2**53` remain exact). `NaN` equals `NaN`; `+inf` and `-inf` are distinct.
- Multiset comparison runs an exact `Counter` pass first. When exact counts differ and tolerances are non-zero, full numeric groups sharing an identical non-numeric signature are checked in aligned order first, then reduced by isolating exact-count keys unreachable via `_rows_equal` from any differing key (preserving chaining/re-pairing and preventing distant identical rows from inflating bipartite matching). The active component is checked by sorted pairing and, up to 200 active rows, exact bipartite matching.

## Known SQLite Limitations and Trust Boundaries

- `schema_sql` and `seed_sql` run as scripts before connection lockdown and before the query timeout deadline starts. Callers must pass trusted setup SQL only.
- `Connection.setlimit` is used on Python 3.11+ (never raising an already-lower SQLite limit); older Python builds fall back to pre-tokenization `max_sql_length` checks, the authorizer, progress handler, and post-fetch `max_rows`/`max_bytes` caps.
- `printf` and `format` are blocked because SQLite returns `NULL` instead of `SQLITE_TOOBIG` when their output exceeds `SQLITE_LIMIT_LENGTH`. Standard SQL aggregates, `COALESCE`/`IFNULL`/`NULLIF`, basic string/math functions, window functions, and `json_each` remain allowed.
- For `REAL` columns under default non-zero tolerances, large connected active components (>200 rows after isolating exact-count keys) that fail both aligned and sorted pairing use a conservative reject rather than an unbounded matching search.
- `set_progress_handler` runs cooperatively between SQLite VM instructions, not inside a single C-level function call (e.g., pathological `LIKE` patterns or large `replace()` calls).
- Fetched chunks materialize before the Python `max_bytes` check inspects them, and result comparison runs after the query deadline.
- Engine limits alone do not guarantee hard process CPU or memory bounds; run untrusted adversarial candidate workloads inside an OS-level time- and memory-limited subprocess.
- `sqlite3_prepare_v2()` reports syntax errors, incomplete input, missing tables/columns, and several runtime errors as `SQLITE_ERROR`, so `missing_schema` vs `syntax_error` vs `runtime_error` is classified from SQLite's standard error message text (`"incomplete input"` and `"unrecognized token:"` map to `syntax_error`).
- File-backed `db_path` connections use `?mode=ro`, preventing writes through this verifier, though external processes could still modify the file or its WAL concurrently.
- `visible_summary()` is a projection only: `verify_sql()` still executes `hidden_dbs` when passed. Pass `visible_dbs` only during training and reserve `hidden_dbs` for evaluation.
