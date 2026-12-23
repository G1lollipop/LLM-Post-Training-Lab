"""The only scoring function for SQL tasks, and the only place that uses sql_verifier.

Answers run in a separate process with a hard limit on time and memory, so a bad query cannot stop or slow a training run.
"""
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
MAX_CHARS = 4000       # Longest SQL accepted.
TRAINING = ("warmup", "online")
FENCE = re.compile(r"```[ \t]*(?:sqlite|sql)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def extract_sql(answer):
    """The content of the only code block, or the whole answer if it has none."""
    blocks = FENCE.findall(answer)
    return (blocks[0] if len(blocks) == 1 else answer).strip()


def score(tasks, answers, *, hidden=False):
    """One dict per answer. `score` is 1 only if the result is right on every visible database, otherwise 0. `status` says why.

    With hidden=True the hidden databases must match too. That is only for evaluation, and training tasks are refused.
    A failing correct query or a broken worker raises an error instead of giving a score.
    """
    if len(tasks) != len(answers):
        raise ValueError("Need one answer for each task")
    if hidden and any(t.get("set") in TRAINING or not t.get("hidden") for t in tasks):
        raise ValueError("Hidden databases are only for evaluation tasks")
    worker, results = None, []
    try:
        for task, answer in zip(tasks, answers):
            job = dict(schema=task["schema"], gold=task["sql"], answer=extract_sql(answer), ordered=task["ordered"],
                       databases=task["databases"] + (task["hidden"] if hidden else []))
            worker = worker or Worker()
            status = worker.ask(job)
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
        if self._next(60) != "ready":
            self.close()
            raise RuntimeError("The scoring process did not start")

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _next(self, seconds):
        try:
            line = self.lines.get(timeout=seconds)
        except queue.Empty:
            return None
        return None if line is None else json.loads(line)

    def ask(self, job):
        """Status text, or None if the process died or took too long."""
        try:
            self.process.stdin.write(json.dumps(job) + "\n")
            self.process.stdin.flush()
        except OSError:
            return None
        return self._next(ANSWER_SECONDS)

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
    config = VerifierConfig(timeout_seconds=QUERY_SECONDS, max_rows=2000, max_bytes=2 ** 20, max_sql_length=MAX_CHARS)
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
    # A verifier change that breaks check() must stop the run, not score every answer 0.
    test = dict(schema="CREATE TABLE t (x INTEGER);", gold="SELECT x FROM t", ordered=False, databases=["INSERT INTO t VALUES (1), (2);"])
    if [check(dict(test, answer=a)) for a in ("SELECT x FROM t ORDER BY x DESC", "SELECT 1")] != ["none", "value_mismatch"]:
        raise RuntimeError("The verifier does not work as expected")
    print(json.dumps("ready"), flush=True)
    for line in sys.stdin:
        try:
            status = check(json.loads(line))
        except Exception as error:                 # For example MemoryError. The answer caused it, so it scores 0.
            status = f"crash: {type(error).__name__}"
        print(json.dumps(status), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        sys.exit("Use score() from Python")
    work()
