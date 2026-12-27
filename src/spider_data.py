"""Spider 1.0 (Yu et al., 2018, CC BY-SA 4.0): check the official download, unpack it, and load questions.

python spider_data.py --prepare     Needs .data/spider/download/spider_data.zip. SPIDER_CHECK.md has the links.
python spider_data.py --suites      Needs .data/spider/download/testsuitedatabases.zip. Unpacks the dev databases (3.3 GB).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
ZIP_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
SUITES_SHA256 = "9ec24ea8debc6bd04abfe137b5f1a739b5a8836f32c0464e4dfc94eb7f41da96"
FILES = {"train": "train_spider.json", "others": "train_others.json", "dev": "dev.json", "test": "test.json"}
CLOSED = ("dev", "test")
SPLIT = HERE / "spider_split.json"


def root():
    return Path(os.environ.get("SPIDER_DIR", HERE / ".data" / "spider"))


def file_hash(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(archive=None, sha256=ZIP_SHA256):
    """Unpack only the question files and the SQLite files, under names chosen here. Nothing from the archive is run."""
    archive = Path(archive or root() / "download" / "spider_data.zip")
    if file_hash(archive) != sha256:
        raise ValueError(f"{archive} is not the expected release")
    target = root() / "data"
    (target / "database").mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            # test_database holds all 206 databases. Its 166 copies from database/ are identical.
            found = re.fullmatch(r"spider_data/test_database/(\w+)/\1\.sqlite", member.filename, re.A)
            if found:
                path = target / "database" / f"{found[1]}.sqlite"
                count += 1
            elif member.filename.removeprefix("spider_data/") in FILES.values():
                path = target / Path(member.filename).name
            else:
                continue
            if path.exists() and path.stat().st_size == member.file_size:
                continue
            with source.open(member) as data, open(path, "wb") as out:     # zipfile checks the CRC at the end.
                shutil.copyfileobj(data, out)
    return count


def prepare_suites(archive=None, sha256=SUITES_SHA256):
    """Unpack the official test-suite databases of dev. Train and test have none."""
    archive = Path(archive or root() / "download" / "testsuitedatabases.zip")
    if file_hash(archive) != sha256:
        raise ValueError(f"{archive} is not the expected file")
    wanted, count = {x["db_id"] for x in load("dev", final_evaluation=True)}, 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            found = re.fullmatch(r"database/(\w+)/(\w[\w.-]*\.sqlite)", member.filename, re.A)
            if found and found[1] in wanted:
                path = root() / "suites" / found[1] / found[2]
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as data, open(path, "wb") as out:
                    shutil.copyfileobj(data, out)
                count += 1
    return count


def database(db_id):
    if not re.fullmatch(r"\w+", db_id, re.A):
        raise ValueError("Not a database name")
    return root() / "data" / "database" / f"{db_id}.sqlite"


def load(split, *, final_evaluation=False):
    """All items of one split. Dev and test stay closed until the final evaluation of finished models."""
    if split in CLOSED and final_evaluation is not True:
        raise PermissionError(f"Spider {split} is only for the final evaluation")
    items = json.loads((root() / "data" / FILES[split]).read_text(encoding="utf-8"))
    return [dict(id=f"{split}-{i:04d}", db_id=x["db_id"], question=x["question"].strip(), query=x["query"].strip(), sql=x["sql"])
            for i, x in enumerate(items)]


def items_hash(items):
    """Digest of ids, databases, questions and queries, in order."""
    return hashlib.sha256(json.dumps([[x["id"], x["db_id"], x["question"], x["query"]] for x in items]).encode()).hexdigest()


def load_part(part):
    """The "supervised", "rl" or "held_out" part of Spider train, without the excluded items."""
    saved = json.loads(SPLIT.read_text(encoding="utf-8"))["parts"][part]
    items = {x["id"]: x for x in load("train")}
    chosen = [items[f"train-{i:04d}"] for ids in saved["databases"].values() for i in ids]
    if items_hash(chosen) != saved["sha256"]:
        raise ValueError(f"The {part} part does not match its saved hash")
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--suites", action="store_true")
    if parser.parse_args().prepare:
        print(prepare(), "databases are ready in", root() / "data")
    else:
        print(prepare_suites(), "databases are ready in", root() / "suites")
