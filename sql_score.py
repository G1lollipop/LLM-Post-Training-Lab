"""The only scoring function for SQL tasks, and the only place that uses sql_verifier.

Answers run in a separate process with a hard limit on time and memory, so a bad query cannot stop or slow a training run.
"""
import hashlib
import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

QUERY_SECONDS = 0.5    # For one query on one database. SQLite checks it between instructions.
ANSWER_SECONDS = 5     # For one answer on all databases. After that the process is killed.
MEMORY_MB = 512        # Whole process. Python and SQLite alone need about 20 MB.
MAX_BYTES = 4000       # Longest SQL accepted, in UTF-8.
TRAINING = ("warmup", "online")
VERIFIER = Path(__file__).with_name("sql_verifier.py")
# Update only after checking that a verifier change does not alter scores.
VERIFIER_SHA256 = "eba60f6ddb67e8b13e29bffc6833d9251ec90d7f9a9a59d0ce0a04273f5f0ce0"
FENCE = re.compile(r"```[ \t]*(?:sqlite|sql)?[ \t]*\r?\n(.*?)```", re.S | re.I)
SAVED_HASHES = Path(__file__).with_name("sql_tasks.json")
_valid_tasks = set()   # Digests of tasks whose correct query ran on every database.
_from_file = set()     # Digests of tasks accepted by load_file.


def extract_sql(answer):
    """The content of the code block if the answer has exactly one and it is unlabelled or labelled as SQL. Otherwise the
    whole answer, which then has to be SQL itself."""
    block = FENCE.search(answer) if answer.count("```") == 2 else None
    return (block[1] if block else answer).strip()


def task_hash(value):
    """The same digest as sql_tasks.set_hash, for one task or a whole set."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_file(path, sha256):
    """Practice and development sets from a JSON file, for a machine without the task generator. Final sets are refused.

    The file must match `sha256`, and every complete set in it must match its own hash in sql_tasks.json. So a final or
    changed task cannot get in under another name, whatever file hash the caller gives.
    """
    content = Path(path).read_bytes()
    if not sha256 or hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("Task file differs from its expected hash")
    data, saved = json.loads(content), json.loads(SAVED_HASHES.read_text(encoding="utf-8"))["sets"]
    if set(data) != {"sets", "messages"} or not data["sets"] or not all(data["sets"].values()):
        raise ValueError("A task file has exactly the keys sets and messages, and no empty set")
    for key, tasks in data["sets"].items():
        if key.split(":")[0] not in TRAINING + ("dev_new", "dev_seen"):
            raise ValueError(f"The set {key} may not come from a file")
        if task_hash(tasks) != saved.get(key, {}).get("sha256"):
            raise ValueError(f"The set {key} differs from its saved hash")
    _from_file.update(task_hash(t) for tasks in data["sets"].values() for t in tasks)
    return data


def check_tasks(tasks):
    """Raise unless every task came unchanged from load_file, or from a load function of sql_tasks."""
    others = [t for t in {id(t): t for t in tasks}.values() if task_hash(t) not in _from_file]
    if others:
        try:
            from sql_tasks import check_known      # Here, because a cloud job and the worker process do not have it.
        except ModuleNotFoundError as error:
            raise ValueError(f"Unknown or altered task {others[0].get('id')}") from error
        check_known(others)


def score(tasks, answers, *, hidden=False):
    """One dict per answer. `score` is 1 only if the result is right on every visible database, otherwise 0. `status` says why.

    With hidden=True the hidden databases must match too. That is only for evaluation, and training tasks are refused.
    Tasks must be unchanged since load_practice(), load_final() or load_file(). Only an answer can score 0. A broken task, a changed verifier or a scoring process that does not start raises an error.
    """
    if len(tasks) != len(answers):
        raise ValueError("Need one answer for each task")
    check_tasks(tasks)
    if hidden and any(t.get("set") in TRAINING or not t.get("hidden") for t in tasks):
        raise ValueError("Hidden databases are only for evaluation tasks")
    if any(not t["databases"] for t in tasks):
        raise ValueError("A task needs at least one database")
    if verifier_hash() != VERIFIER_SHA256:
        raise RuntimeError("sql_verifier.py changed. Check the scores, then update VERIFIER_SHA256")
    worker, results = None, []
    try:
        for task, answer in zip(tasks, answers):
            job = dict(schema=task["schema"], gold=task["sql"], ordered=task["ordered"],
                       databases=task["databases"] + (task["hidden"] if hidden else []))
            digest = hashlib.sha256(json.dumps(job).encode()).digest()
            if digest not in _valid_tasks:
                # The correct query must match itself on every database before any answer is judged.
                worker = worker or Worker()
                status = worker.ask(dict(job, answer=job["gold"]))
                if status != "none":
                    raise RuntimeError(f"Task {task.get('id')} is broken: {status or 'its correct query was killed'}")
                _valid_tasks.add(digest)
            sql = extract_sql(answer)
            if len(sql.encode("utf-8", "surrogatepass")) > MAX_BYTES:
                results.append(dict(score=0, status="too_long"))
                continue
            worker = worker or Worker()
            status = worker.ask(dict(job, answer=sql))
            if status is None:                     # Killed, so the next answer gets a new process.
                worker.close()
                worker, status = None, "killed"
            if status.startswith("gold_error"):
                raise RuntimeError(f"The correct query failed for task {task.get('id')}: {status}")
            results.append(dict(score=int(status == "none"), status=status))
    finally:
        if worker:
            worker.close()
    return results


def verifier_hash():
    return hashlib.sha256(VERIFIER.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class Worker:
    def __init__(self):
        # The base interpreter, because the launcher of a Windows virtual environment starts a second process.
        # The worker needs only the standard library, so -S -E makes it start quickly.
        python = getattr(sys, "_base_executable", None) or sys.executable
        self.process = subprocess.Popen([python, "-S", "-E", str(Path(__file__).resolve()), "--worker"], text=True,
                                        encoding="ascii", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        if self._within(60) != "ready":
            self.close()
            raise RuntimeError("The scoring process did not start")

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _within(self, seconds, text=""):
        """Send text and return the next reply, or None if the process died or took too long. The kill also ends a blocked write."""
        late = threading.Event()

        def stop():
            late.set()
            self.process.kill()

        timer = threading.Timer(seconds, stop)
        timer.start()
        try:
            self.process.stdin.write(text)
            self.process.stdin.flush()
            line = self.lines.get()
        except OSError:
            line = None
        timer.cancel()
        timer.join()
        return None if line is None or late.is_set() else json.loads(line)

    def ask(self, job):
        """Status text, or None if the process died or took too long."""
        return self._within(ANSWER_SECONDS, json.dumps(job) + "\n")

    def close(self):
        self.process.kill()
        self.process.wait()
        self.reader.join()
        self.process.stdout.close()
        try:
            self.process.stdin.close()
        except OSError:                            # A job that was never read.
            pass


# ---- Inside the worker ----

def limit_memory(megabytes):
    """A hard limit for this process, set by the operating system. Raises if that is not possible."""
    size = megabytes * 2 ** 20
    if sys.platform != "win32":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (size, size))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        return
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", w.LARGE_INTEGER), ("job_time", w.LARGE_INTEGER), ("flags", w.DWORD),
                    ("min_working_set", ctypes.c_size_t), ("max_working_set", ctypes.c_size_t), ("processes", w.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_ulonglong * 6), ("process_memory", ctypes.c_size_t),
                    ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, w.LPCWSTR)
    kernel.SetInformationJobObject.argtypes = (w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (w.HANDLE, w.HANDLE)
    limits = Extended(process_memory=size)
    limits.basic.flags = 0x100 | 0x8               # Limit process memory, and allow only this one process.
    limits.basic.processes = 1
    job = kernel.CreateJobObjectW(None, None)
    if not (job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())


def check(job):
    """Compare one answer with the correct query on each database. Stops at the first difference."""
    from sql_verifier import DatabaseSpec, VerifierConfig, verify_sql
    config = VerifierConfig(timeout_seconds=QUERY_SECONDS, max_rows=2000, max_bytes=2 ** 20, max_sql_length=MAX_BYTES)
    for i, seed in enumerate(job["databases"]):
        result = verify_sql(job["gold"], job["answer"], visible_dbs=[DatabaseSpec(str(i), job["schema"], seed)],
                            order_sensitive=job["ordered"], config=config)
        if result.error_type == "gold_error":
            return "gold_error: " + result.error_message
        if not result.all_passed:
            return result.error_type
    return "none"


def work():
    limit_memory(MEMORY_MB)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # A verifier that does not work here must stop the run, not score every answer 0.
    test = dict(schema="CREATE TABLE t (x INTEGER);", gold="SELECT x FROM t", ordered=False, databases=["INSERT INTO t VALUES (1), (2);"])
    if [check(dict(test, answer=a)) for a in ("SELECT x FROM t ORDER BY x DESC", "SELECT 1")] != ["none", "value_mismatch"]:
        raise RuntimeError("The verifier does not work as expected")
    print(json.dumps("ready"), flush=True)
    for line in sys.stdin:
        try:
            status = check(json.loads(line))
        except Exception as error:                 # score() decides whether the task or the answer is to blame.
            status = f"crash: {type(error).__name__}"
        print(json.dumps(status), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        sys.exit("Use score() from Python")
    work()
