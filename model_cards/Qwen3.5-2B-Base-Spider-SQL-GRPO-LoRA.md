---
license: cc-by-sa-4.0
language:
- en
library_name: peft
pipeline_tag: text-generation
# Trained on revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c of the base model.
base_model: Qwen/Qwen3.5-2B-Base
base_model_relation: adapter
datasets:
- xlangai/spider
tags:
- lora
- grpo
- reinforcement-learning
- text-to-sql
- tool-use
- spider
---

# Qwen3.5-2B-Base Spider SQL GRPO LoRA

Five rank-8 LoRA adapters for [Qwen/Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) (revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`), one for each training seed. The model gets the tables of a SQLite database and a question in English. It calls a tool, `execute_sql`, to run a query, sees the result, and ends with a short reply. **The last query it ran is the answer.**

The adapters were trained with supervised learning (SFT) on Spider queries and then with GRPO, a reinforcement learning method, where the reward was the result of the query on the real database.

> **GRPO was not better than more supervised training here.** On the 1,034 questions of Spider dev, the GRPO adapters solved 51.0% on average and the control with more SFT on the same questions solved 53.5%. The difference is **-2.6 percentage points, 95% interval -5.8 to +0.7**. By the rule fixed before the runs this is **inconclusive**: the estimate is below zero, and the interval does not exclude zero. It does not show that the two are equal. All five GRPO seeds scored below their control, and GRPO used about five times the GPU time.
>
> GRPO was 10.3 points above the untrained base model with 3 examples in the prompt (+6.3 to +14.4), and 6.1 points above the official Qwen3.5-2B without thinking and with 3 examples (+2.0 to +10.2). So training beat prompting with examples here. This is not a gain of reinforcement learning, because the control also scored higher than both. It holds only for Spider with this prompt and tool, and it does not make this a better model in general.

This is a research artifact from [LLM-Post-Training-Lab](https://github.com/G1lollipop/LLM-Post-Training-Lab). The SFT control is published as [G1lollipop/Qwen3.5-2B-Base-Spider-SQL-SFT-LoRA](https://huggingface.co/G1lollipop/Qwen3.5-2B-Base-Spider-SQL-SFT-LoRA).

## Load and run

Apply an adapter directly to the base model, never on top of another one. Seed 201 is in the root of this repository **because it is the first planned seed, not because of its score**. Seeds 202 to 205 are in the subfolders `seed-202` to `seed-205`. In `bfloat16` the model needs about 4 GB of GPU memory.

```shell
pip install torch==2.11.0 transformers==5.27.1 peft==0.22.0
```

**1. The tool and the loop.** The prompt, the form of the schema and the tool output are those of the training.

```python
import json
import re
import sqlite3
import time
from pathlib import Path

import torch

SYSTEM = """You answer a question about a SQLite database with one SQL query. You see the tables, but not their contents.
Call execute_sql to run a query and see its real output. You have at most 3 calls, one in each reply.
The last query you run is your answer. Only its result counts, and it must read a table. If it fails or is not the answer, run a better one. Then finish with a short reply without a call."""
TOOL = {"type": "function", "function": {
    "name": "execute_sql",
    "description": "Run one read-only SQLite query on the database and return the first rows of its result.",
    "parameters": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "One SELECT statement for SQLite"}}}}}
MAX_CALLS, MAX_NEW_TOKENS = 3, 512  # For one question, all replies together.
END = "<|im_end|>"
CALL = re.compile(r"<tool_call>\s*<function=execute_sql>\s*<parameter=query>(.*)</parameter>\s*</function>\s*</tool_call>\s*$", re.S)
KEYWORDS = set("""ADD ALL ALTER AND AS ASC BETWEEN BY CASE CHECK COLLATE COLUMN COMMIT CONSTRAINT CREATE CROSS CURRENT_DATE
CURRENT_TIME CURRENT_TIMESTAMP DEFAULT DEFERRABLE DELETE DESC DISTINCT DROP ELSE END ESCAPE EXCEPT EXISTS FOREIGN FROM FULL GROUP
HAVING IN INDEX INNER INSERT INTERSECT INTO IS ISNULL JOIN KEY LEFT LIKE LIMIT NATURAL NOT NOTNULL NULL ON OR ORDER OUTER PRIMARY
REFERENCES RIGHT SELECT SET TABLE THEN TO TRANSACTION UNION UNIQUE UPDATE USING VALUES WHEN WHERE""".split())


def connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.text_factory = lambda raw: raw.decode("utf-8", "replace")
    return db


def quote(name):
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name.upper() not in KEYWORDS
    return name if plain else '"' + name.replace('"', '""') + '"'


def schema(path):
    """One CREATE TABLE line for each table, in the form used in training."""
    db, lines = connect(path), []
    tables = db.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite@_%' ESCAPE '@' ORDER BY rowid")
    for table, in tables.fetchall():
        columns = db.execute("SELECT name, type, pk FROM pragma_table_info(?)", (table,)).fetchall()
        parts = [f"{quote(name)} {kind}".strip() for name, kind, _ in columns]
        keys = [quote(name) for name, _, pk in sorted(columns, key=lambda c: c[2]) if pk]
        if keys:
            parts.append(f"PRIMARY KEY ({', '.join(keys)})")
        links = {}
        for number, other, here, there in db.execute(
                'SELECT id, "table", "from", "to" FROM pragma_foreign_key_list(?) ORDER BY id, seq', (table,)):
            link = links.setdefault(number, (other, [], []))
            link[1].append(quote(here))
            link[2].extend([quote(there)] if there else [])
        for other, here, there in links.values():
            target = f" ({', '.join(there)})" if there else ""
            parts.append(f"FOREIGN KEY ({', '.join(here)}) REFERENCES {quote(other)}{target}")
        lines.append(f"CREATE TABLE {quote(table)} ({', '.join(parts)});")
    db.close()
    return "\n".join(lines)


def run_query(path, sql, seconds=5, max_rows=10_000):
    """Run one query that can only read. Returns (number of columns, rows, error)."""
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    db, stop = connect(path), time.monotonic() + seconds
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
    db.set_progress_handler(lambda: time.monotonic() > stop, 1_000)
    try:
        cursor = db.execute(sql)
        rows = cursor.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return 0, [], "Error (result_too_large): Too many rows or bytes"
        return len(cursor.description or ()), rows, None
    except (sqlite3.Error, sqlite3.Warning, ValueError) as error:
        text = str(error)
        kind = ("timeout" if "interrupted" in text else "forbidden_statement" if "not authorized" in text else
                "missing_schema" if text.startswith(("no such", "ambiguous column name")) else
                "syntax_error" if re.search("syntax error|incomplete input|unrecognized token", text) else "runtime_error")
        return 0, [], f"Error ({kind}): {clean(' '.join(text[:300].split()))}"
    finally:
        db.close()


def clean(text, limit=800):
    raw = text.encode("utf-8", "replace").replace(b"<", rb"\u003c")  # So no value can look like a chat marker.
    return raw.decode() if len(raw) <= limit else raw[:limit].decode("utf-8", "ignore") + "… (cut)"


def show(value):
    if isinstance(value, bytes):
        return f"blob of {len(value)} bytes"
    return value[:100] + "…" if isinstance(value, str) and len(value) > 100 else value


def observation(columns, rows, error, calls_left):
    """What the model sees: the size of the result and at most 10 rows and 800 bytes, or the error."""
    count = lambda n, noun: f"{n} {noun}{'s' * (n != 1)}"
    if error:
        lines = [error]
    else:
        lines, room = [f"{count(len(rows), 'row')}, {count(columns, 'column')}"], 800
        for row in rows[:10]:
            line = clean(json.dumps([show(value) for value in row], ensure_ascii=False))
            if len(line.encode()) > room and len(lines) > 1:
                break
            lines.append(line)
            room -= len(line.encode())
        if len(rows) >= len(lines):
            lines.append(f"({count(len(rows) - len(lines) + 1, 'more row')} not shown)")
    if not calls_left:
        lines.append("No calls left. Finish with a short reply.")
    return "\n".join(lines)


def ask(model, tokenizer, path, question):
    """Play one episode with greedy decoding. The answer is the last query that ran."""
    chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{schema(path)}\n\nQuestion: {question}"}]
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    ids = encode(tokenizer.apply_chat_template(
        chat, tools=[TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    stops = tokenizer.convert_tokens_to_ids([END, "<|endoftext|>"])
    result, calls, used = {"status": "out_of_tokens", "sql": None, "rows": [], "error": None}, 0, 0
    while used < MAX_NEW_TOKENS:
        tokens = torch.tensor([ids], device=model.device)
        output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=MAX_NEW_TOKENS - used,
                                do_sample=False, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id)
        new = output[0, len(ids):].tolist()
        ids, used = ids + new, used + len(new)
        if new[-1] not in stops:
            break
        reply = tokenizer.decode(new[:-1], clean_up_tokenization_spaces=False)
        print(f"MODEL\n{reply}\n")
        if "<tool_response" in reply or "<|im_start|>" in reply:
            return result | {"status": "forged"}  # Only the tool may write this.
        if "<tool_call>" not in reply and "<function=" not in reply:
            return result | {"status": "finished"}
        if calls == MAX_CALLS:
            return result | {"status": "out_of_turns"}
        calls, call = calls + 1, CALL.search(reply)
        if call and reply.count("<tool_call>") == 1:
            sql = call[1].strip()
            columns, rows, error = run_query(path, sql)
            result.update(sql=sql, rows=rows, error=error)
        else:
            columns, rows, error = 0, [], "Error: " + (
                "Only one call in each reply. Nothing was run." if reply.count("<tool_call>") > 1 else
                "The call does not have the required format with one parameter named query. Nothing was run.")
        seen = observation(columns, rows, error, MAX_CALLS - calls)
        print(f"DATABASE\n{seen}\n")
        ids += encode(f"\n<|im_start|>user\n<tool_response>\n{seen}\n</tool_response>{END}\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return result
```

**2. Load the model and ask.** Save both parts in one file. To use your own database, change `DATABASE` and `QUESTION`.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.5-2B-Base"
REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
ADAPTER = "G1lollipop/Qwen3.5-2B-Base-Spider-SQL-GRPO-LoRA"
SUBFOLDER = None  # Seed 201. For the other seeds "seed-202", "seed-203", "seed-204" or "seed-205".
DATABASE = "shop.sqlite"
QUESTION = "What is the name of each customer and how many orders did they place?"

if not Path(DATABASE).exists():  # A small example.
    db = sqlite3.connect(DATABASE)
    db.executescript("""
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, FOREIGN KEY (customer_id) REFERENCES customer (id));
        INSERT INTO customer VALUES (1, 'Ada'), (2, 'Ben'), (3, 'Cleo');
        INSERT INTO orders VALUES (1, 1, 20.5), (2, 1, 9.0), (3, 3, 14.0);
    """)
    db.close()

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(
    BASE, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False)
model = PeftModel.from_pretrained(model, ADAPTER, subfolder=SUBFOLDER).to(device).eval()

answer = ask(model, tokenizer, DATABASE, QUESTION)
print(answer)
```

- Load the base with `AutoModelForCausalLM`, as shown. The adapters were trained on the text model only. The tokenizer and the chat template come unchanged from the base model.
- **The query is written by a model.** The code opens the file read-only, allows only reading and stops a query after 5 seconds, but it does not limit memory. Use a copy of your database.
- The [code of the experiment](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/src/sql_agent.py) also runs queries in a separate process with a memory limit. Its error texts for refused statements, such as `DELETE`, are worded differently.

## Results

Every model answered each question once with greedy decoding, in `bfloat16` on one RTX 5060 Laptop GPU, in batches of up to 8. The trained models had no examples in the prompt. The plan with the decision rule was [fixed in advance](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/docs/sql-spider/SQL_MAIN_PLAN.md), and all adapters were locked before any score was read.

- **Main test: Spider dev,** 1,034 questions on 20 databases, scored with the official test suites, which run each query on many databases.
- **Second test:** 528 questions on 29 databases that were held out from the Spider train file, scored on one database each. This scorer accepts more wrong queries. The second test does not change the main verdict.

| Model | Spider dev | Second test |
| --- | ---: | ---: |
| **GRPO, mean of five seeds** | **51.0%** | **62.0%** |
| More SFT, mean of five seeds | 53.5% | 61.7% |
| First SFT stage only, mean of five seeds | 42.4% | 48.3% |
| Untrained Qwen3.5-2B-Base, no examples | 24.3% | 30.7% |
| Untrained Qwen3.5-2B-Base, 3 examples in the prompt | 40.6% | 49.6% |
| Official Qwen3.5-2B without thinking, no examples | 39.6% | 51.3% |
| Official Qwen3.5-2B without thinking, 3 examples | 44.9% | 55.3% |

Differences in percentage points, with 95% intervals over databases and seeds. Only the first row has a planned verdict, "inconclusive" on both tests:

| Comparison | Spider dev | Second test |
| --- | ---: | ---: |
| **GRPO minus more SFT (main comparison)** | -2.6 (-5.8 to +0.7) | +0.3 (-3.0 to +3.7) |
| GRPO minus the first SFT stage | +8.5 (+4.0 to +13.1) | +13.8 (+8.0 to +19.5) |
| More SFT minus the first SFT stage | +11.1 (+7.0 to +15.1) | +13.4 (+8.4 to +18.4) |
| GRPO minus untrained base, no examples | +26.7 (+20.9 to +32.5) | +31.4 (+24.8 to +38.0) |
| GRPO minus untrained base, 3 examples | +10.3 (+6.3 to +14.4) | +12.4 (+7.3 to +17.6) |
| GRPO minus official 2B, no examples | +11.4 (+6.9 to +15.9) | +10.7 (+4.9 to +16.6) |
| GRPO minus official 2B, 3 examples | +6.1 (+2.0 to +10.2) | +6.7 (+1.7 to +11.8) |

The plan has no interval for more SFT against the untrained models. As plain differences on Spider dev, outside the plan, more SFT was 12.9 points above the untrained base with 3 examples and 8.6 above the official 2B with 3 examples.

**Every published seed of this repository:**

| Seed | Folder | Spider dev | Second test | SHA-256 of `adapter_model.safetensors` |
| --- | --- | ---: | ---: | --- |
| 201 | root | 49.8% | 62.7% | `d0ec442d9c1769e0420ed915c0aeec6cf72601423ea0bc2a5f3397f4cfed0d75` |
| 202 | `seed-202` | 48.5% | 60.0% | `49ebe025543a70170b4e7125d54d054a0a64c9938aa56e8b37b419b548b424d8` |
| 203 | `seed-203` | 52.1% | 60.4% | `8ded69ecfd52a1bb0b36c9d2134017ecc6cfdf33de077ec7bbeaa9c1dea35806` |
| 204 | `seed-204` | 51.1% | 63.8% | `103b31d48392b9a0e59cd74e5fa9c1e07526b7541c8e64630f26bc8a0b0ffecb` |
| 205 | `seed-205` | 53.4% | 63.3% | `60b816973f6cf9ae0813cbcf424c1da0d05feba398fe985c5ab17fa65e36530c` |

Details: [results](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/docs/sql-spider/SQL_MAIN_RESULTS.md), [plan](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/docs/sql-spider/SQL_MAIN_PLAN.md), [design of the tool and the reward](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/docs/sql-spider/SQL_AGENT.md), [check of the Spider data](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/docs/sql-spider/SPIDER_CHECK.md).

## Training

- **Data.** Only the public [Spider 1.0](https://yale-lily.github.io/spider) train file, split by database. Nothing was generated. Questions with prompts above 1,280 tokens were left out. No question of Spider dev or test was used for training.
- **Stage 1, SFT.** 16 updates of 32 examples, learning rate 1e-4. An example is the correct query as a tool call, its real output, and "Done." Only the text of the model is trained, not the tool output.
- **Stage 2, GRPO.** 128 updates from the stage 1 adapter of the same seed. Each used 8 new questions with 4 sampled attempts (temperature 0.8), 1,024 questions in all, learning rate 1e-5. The reward is 1 if the last query reads a table and gives the right result on the database, otherwise 0. Rewards were standardized within the four attempts. There was no KL penalty.
- **The control.** The adapters called "more SFT" got the same 1,024 questions with their correct queries instead.
- **LoRA.** Rank 8, alpha 16, no dropout, on all linear layers of the text model except the output head.
- **Setup.** AdamW without weight decay, float32 on T4 GPUs, seeds 201 to 205.
- **Compute.** For all five seeds together, stage 2 took 20.4 T4 hours with GRPO and 4.1 hours with more SFT. **The comparison has equal questions, not equal compute.**

## Limitations

- **Most seeds never try again after a failed query.** The first query failed with an error in 16% to 23% of the Spider dev questions. Seeds 201 to 204 then never ran a different query, on either test. They reply "Done." and the answer is wrong. **Seed 205 is the exception:** on Spider dev it tried a different query after 133 of 238 failures, and 25 of these questions ended right. It also made more than the 3 allowed calls in 180 episodes, which counts as wrong.
- **GRPO may have learned some queries that are right only by chance.** On Spider dev, on average 97 answers per seed (66 to 127) were right by the one-database check of the reward but wrong by the official score, against 67 (63 to 77) for the control, though not in every seed. This was noticed after the scores were known.
- **One prompt, SQLite and Spider only.** Other prompts, SQL dialects, languages, larger schemas and several questions in one chat were not tested.
- **GRPO used about 5 times the GPU time of the control.** No arm shows what more SFT with the same GPU time would give.
- The reward used one small database for each question, so some wrong queries were rewarded.
- The base model may have seen Spider during its pretraining.
- The scores depend on the tool and its rules. Do not compare them directly with published Spider scores.
- A query can run and still answer the wrong question. Check the result before you use it.

## License

- **The adapters and this card: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).** This is the license of the Spider data they were trained on. Whether a trained model must keep the license of its data is [not settled](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/), so this repository uses the stricter reading. If you share them or a changed version, give credit, say what you changed, and use the same license.
- **Spider:** Tao Yu et al., [Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task](https://aclanthology.org/D18-1425/), EMNLP 2018, [CC BY-SA 4.0](https://yale-lily.github.io/spider). Changes: questions were selected, and correct queries were turned into tool calls with their output. This repository contains no Spider questions, queries or databases. The authors of Spider do not endorse it.
- **The base model** is not included. It has the Apache 2.0 license, copyright 2026 Alibaba Cloud. Its license file is here as `LICENSE-BASE-MODEL`.

## Files

- `adapter_model.safetensors`, in the root and in each subfolder: byte-identical to the scored adapter.
- `adapter_config.json`: only two fields differ from the training output. `base_model_name_or_path` was a temporary folder and now names the public base model, and `revision` now has its commit.
- `LICENSE`: CC BY-SA 4.0. `LICENSE-BASE-MODEL`: Apache 2.0 of the base model.
