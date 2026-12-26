"""Baselines of the SQL agent on the owner's Windows computer. Resumable, and made to be paused for a game. See SQL_BASELINES.md.

    python sql_baselines.py setup FOLDER       Copy the code, write the two files to double-click, download the pinned files
    python sql_baselines.py run FOLDER         What "CONTINUE.cmd" does: start or continue
    python sql_baselines.py pause FOLDER       What "PAUSE.cmd" does: stop, by force after 10 seconds
    python sql_baselines.py report FOLDER

Nothing here starts by itself. The prompts, episode rules and scorer are those of sql_agent_check.py.
"""
import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import threading
import time

from e10_data import HERE, SOURCES, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json

CONFIG = HERE / "sql_baselines.json"
PATIENCE = 10                  # Seconds that a pause waits before it uses force.
WAIT = 30                      # And then, before it reports that it failed.
PAUSED, FAILED = 3, 1
CORES = 2
HELD = []
COMMANDS = {
    "PAUSE.cmd": """@echo off
title Pause the SQL baselines
echo pause> "%~dp0pause.txt"
"{python}" "%~dp0code\\sql_baselines.py" pause "%~dp0."
if errorlevel 1 (pause) else (timeout /t 8)
""",
    "CONTINUE.cmd": """@echo off
title SQL baselines - use PAUSE.cmd before a game
del "%~dp0pause.txt" 2>nul
"{python}" -u "%~dp0code\\sql_baselines.py" run "%~dp0."
echo.
echo The job is not running now. It never starts by itself.
pause
"""}


# ---- Windows: this process, its children, and nobody else ----

def kernel():
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, result, arguments in (
            ("GetCurrentProcess", w.HANDLE, ()), ("OpenProcess", w.HANDLE, (w.DWORD, w.BOOL, w.DWORD)), ("CloseHandle", w.BOOL, (w.HANDLE,)),
            ("GetProcessTimes", w.BOOL, (w.HANDLE,) + (ctypes.POINTER(ctypes.c_ulonglong),) * 4), ("TerminateProcess", w.BOOL, (w.HANDLE, w.UINT)),
            ("WaitForSingleObject", w.DWORD, (w.HANDLE, w.DWORD)), ("SetPriorityClass", w.BOOL, (w.HANDLE, w.DWORD)),
            ("GetProcessAffinityMask", w.BOOL, (w.HANDLE,) + (ctypes.POINTER(ctypes.c_size_t),) * 2),
            ("SetProcessAffinityMask", w.BOOL, (w.HANDLE, ctypes.c_size_t)), ("CreateJobObjectW", w.HANDLE, (ctypes.c_void_p, w.LPCWSTR)),
            ("SetInformationJobObject", w.BOOL, (w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD)), ("AssignProcessToJobObject", w.BOOL, (w.HANDLE, w.HANDLE))):
        function = getattr(k, name)
        function.restype, function.argtypes = result, arguments
    return k


def born(k, handle):
    """The start time of a process. Together with its number it names one process for ever, although Windows uses numbers again."""
    times = [ctypes.c_ulonglong() for _ in range(4)]
    if not k.GetProcessTimes(handle, *map(ctypes.byref, times)):
        raise ctypes.WinError(ctypes.get_last_error())
    return times[0].value


def settle(k):
    """Low priority and few cores, also for the query processes, which end when this process ends in any way."""
    me, allowed, system = k.GetCurrentProcess(), ctypes.c_size_t(), ctypes.c_size_t()
    k.GetProcessAffinityMask(me, ctypes.byref(allowed), ctypes.byref(system))
    cores = [1 << i for i in range(64) if allowed.value >> i & 1][::2][-CORES:]                  # Two threads share a core.
    limits = ctypes.create_string_buffer(144)          # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    struct.pack_into("<I", limits, 16, 0x2000)         # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE. The only handle is ours.
    job = k.CreateJobObjectW(None, None)
    if not (k.SetPriorityClass(me, 0x40) and k.SetProcessAffinityMask(me, sum(cores)) and job
            and k.SetInformationJobObject(job, 9, limits, len(limits)) and k.AssignProcessToJobObject(job, me)):
        raise ctypes.WinError(ctypes.get_last_error())


class Lock:
    """Held by the running job. Windows frees it when the process ends, also after a crash."""

    def __init__(self, folder):
        self.path, self.file = folder / "lock", None

    def take(self):
        import msvcrt
        file = open(self.path, "a+b")
        try:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            file.close()
            return False
        self.file = file
        return True

    def free(self):
        self.file.close()


def watch(folder, k):
    """End this process as soon as the pause file exists, whatever it is doing. This frees the GPU memory at once."""
    while not (folder / "pause.txt").exists():
        time.sleep(0.25)
    k.TerminateProcess(k.GetCurrentProcess(), PAUSED)  # No output before it: a console with selected text would block.


def pause(folder, patience=PATIENCE):
    """Stop the job of this folder. Ends only the process that the job wrote down, and with it its query processes.

    A pause always wins: only CONTINUE.cmd removes the pause file, before it starts anything. A job that is just starting takes
    the lock and then looks for the file. So if the lock is free while the file exists, no job can go on.
    """
    folder, k, began, forced, handle = Path(folder), kernel(), time.time(), False, None
    while time.time() - began < patience + WAIT:
        try:
            (folder / "pause.txt").write_text("pause\n")
        except OSError:                                # In use for a moment.
            pass
        handle = handle or job_process(folder, k)
        lock = Lock(folder)
        free = (folder / "pause.txt").exists() and lock.take()
        if free:
            lock.free()
        # Windows frees the lock a moment before the process is gone, and with it the GPU memory.
        if free and (not handle or k.WaitForSingleObject(handle, 0) == 0):
            print("Paused. The GPU memory is free. Finished questions are saved." + (" The job did not react, so it was ended by force." if forced else "")
                  + "\nUse CONTINUE.cmd to go on. Nothing starts by itself.")
            return 0
        if time.time() - began >= patience and handle and not forced:
            forced = bool(k.TerminateProcess(handle, PAUSED))
        time.sleep(0.25)
    print("The job is still running. Close its window, or restart the computer.")
    return FAILED


def job_process(folder, k):
    """A handle of the process that the job wrote down, or None if its number now belongs to another process."""
    try:
        saved = read(folder / "process.json")
    except (OSError, ValueError):
        return None
    handle = k.OpenProcess(0x1 | 0x1000 | 0x100000, False, saved["pid"])       # Terminate, ask for times, wait.
    if handle and born(k, handle) != saved["born"]:
        k.CloseHandle(handle)
        return None
    return handle


def run(folder, work=None):
    folder, k = Path(folder).resolve(), kernel()
    lock = Lock(folder)
    if not lock.take():
        print("The job is already running. Not started a second time.")
        return FAILED
    HELD.append(lock)                                  # Until the process ends, because only then the GPU memory is free.
    if (folder / "pause.txt").exists():                # Never removed here. See pause().
        print("Paused. Use CONTINUE.cmd to go on.")
        return PAUSED
    settle(k)
    _atomic_json(folder / "process.json", dict(pid=os.getpid(), born=born(k, k.GetCurrentProcess())))
    threading.Thread(target=watch, args=(folder, k), daemon=True).start()
    os.environ.update(SPIDER_DIR=str(folder / "spider"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS=str(CORES),
                      MKL_NUM_THREADS=str(CORES), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    try:
        (work or score)(folder)
    except (Exception, SystemExit) as error:
        print(f"\nStopped: {error}\nFinished questions are saved.")
        return FAILED
    return 0


# ---- Scoring ----

def bounded(generate, most, alone):
    """generate() with at most `most` padded tokens at once, and a text of `alone` tokens or more by itself. The parts depend only on the contexts, never on the computer."""
    def parts(model, tok, contexts, limit, temperature):
        longest = max(map(len, contexts))
        size = 1 if longest >= alone else max(1, most // longest)
        return [x for at in range(0, len(contexts), size) for x in generate(model, tok, contexts[at:at + size], limit, temperature)]
    return parts


class Progress:
    """Stands for the clock of the check: no deadline, but a line for each batch."""

    def __init__(self, name, total):
        self.name, self.done, self.total = name, 0, total

    def __enter__(self):
        self.began = time.time()

    def __exit__(self, kind, *_):
        if kind is None:
            self.done += 1
            seconds = time.time() - self.began
            print(f"{time.strftime('%H:%M')} {self.name}: {self.done} of {self.total} batches in this session, {seconds:.0f} s, "
                  f"about {(self.total - self.done) * seconds / 3600:.1f} h left in this part", flush=True)


def durable_json(path, value):
    """Like _atomic_json, but on the disk before it replaces the old file, so that a power cut leaves no empty file."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def readable(path):
    try:
        return read(path)
    except ValueError:                                 # Not text, or not JSON.
        return None


def drop_broken(folder, ids):
    """Remove a batch file that a power cut left unreadable or incomplete. Returns the number of good ones."""
    good = 0
    for path in folder.glob("batch-*.json"):
        found = [r["id"] for r in (readable(path) or {}).get("records", [])]
        if found == ids[int(path.stem.split("-")[1]) - 1]:
            good += 1
        else:
            path.replace(path.with_suffix(".broken"))
            print("Unreadable, so it runs again:", path.name)
    return good


def questions(program, config, tok, runner):
    """All fitting held-out questions, and the three examples of the check."""
    import spider_data
    import sql_agent
    plan = read(program.PLAN)
    tasks = program.fitting(sql_agent.prepare(spider_data.load_part("held_out"), runner), tok)
    check(len(tasks) == config["questions"] and program.ids_hash(tasks) == config["questions_sha256"], "The questions differ from sql_baselines.json")
    supervised = {x["id"]: x for x in spider_data.load_part("supervised")}
    return tasks, sql_agent.prepare([supervised[i] for i in plan["examples"]], runner)


@contextmanager
def setting(folder, need_gpu=True):
    """The fixed setting of every score on this computer. Gives the configuration and the folder of the results."""
    from importlib.metadata import version
    import torch
    import e10_data
    import sql_agent_check as program
    import sql_agent_train as training
    config, out = read(CONFIG), folder / "results"
    settings, name = config["settings"], None
    if need_gpu:
        check(torch.cuda.is_available(), "No GPU")
        name, (free, total) = torch.cuda.get_device_name(), torch.cuda.mem_get_info()
        check(config["gpu"] in name, f"Unexpected GPU: {name}")
        check(free >= config["gpu_gib_free"] * 2 ** 30, f"Only {free / 2 ** 30:.1f} GiB of GPU memory are free and {config['gpu_gib_free']} are needed. Close other programs first")
        # Without a limit Windows would move memory to the slow main memory instead of refusing it.
        torch.cuda.set_per_process_memory_fraction(config["gpu_gib"] * 2 ** 30 / total)
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(CORES)
    print("Checking the memory limit of the query process and the correct queries, about a minute", flush=True)
    memory = program.memory_test()
    check(memory["passed"], f"The memory limit of the query process does not hold: {memory}")
    out.mkdir(exist_ok=True)
    e10_data._atomic_json = program._atomic_json = durable_json                # For the settings and the batches.
    for path in out.rglob("settings.json"):
        if readable(path) is None:
            path.replace(path.with_suffix(".broken"))
            print("Unreadable, so it is written again:", path)
    # The same code, questions and number format from the first to the last batch.
    freeze(out / "settings.json", dict(config, device=name, versions={n: version(n) for n in ("torch", "transformers", "tokenizers", "safetensors", "numpy")},
                                       plan_sha256=program.plan_hash(),
                                       code={p.name: checksum(p) for p in sorted(HERE.glob("*.py"))} if (HERE.parent / "CONTINUE.cmd").exists() else None))
    original = training.generate
    training.generate = bounded(original, settings["tokens_at_once"], settings["alone_from"])
    try:
        yield config, out
    finally:
        training.generate = original


def score_part(folder, name, model, adapter, tasks, settings, runner, examples=()):
    """One model on all tasks, without the batches that are already there."""
    import sql_agent_check as program
    ordered, size = sorted(tasks, key=lambda t: len(t["schema"])), settings["sequences"]                   # As in play_all.
    ids = [[t["id"] for t in ordered[at:at + size]] for at in range(0, len(ordered), size)]
    good = drop_broken(folder, ids)
    if good < len(ids):
        print(f"{name}: {good} of {len(ids)} batches are finished", flush=True)
        program.play_all(folder, model, adapter, tasks, settings, Progress(name, len(ids) - good), runner, examples=examples)


def score(folder, need_gpu=True):
    import sql_agent_check as program
    from spider_sql import Runner
    from sql_train import load_tokenizer
    with setting(folder, need_gpu) as (config, out), Runner() as runner:
        tasks, examples = questions(program, config, load_tokenizer(folder / "models/base"), runner)
        for part, how in config["parts"].items():
            score_part(out / part, part, folder / "models" / how["model"], None, tasks, config["settings"], runner, examples if how["examples"] else ())
    report(folder)


def report(folder):
    """Scores so far, also for the 300 questions of the check, whose own scores are in float32."""
    import sql_agent
    import sql_agent_check as program
    folder = Path(folder)
    config, out, found = read(CONFIG), folder / "results", {}
    os.environ.setdefault("SPIDER_DIR", str(folder / "spider"))
    for part in config["parts"]:
        files = [f for f in map(readable, sorted((out / part).glob("batch-*.json"))) if f]
        records = [r for f in files for r in f["records"]]
        if not records:
            continue
        have = {r["id"]: r for r in records}
        distinct = [have[x["id"]] for x in program.held_out_items(read(program.PLAN)) if x["id"] in have]
        found[part] = dict(sql_agent.summary(records), questions=len(records), finished=len(records) == config["questions"],
                           seconds=sum(f["seconds"] for f in files), **program.memory_gib(files),
                           killed_or_timeout=sum(q["status"] in ("timeout", "killed") for r in records for s in r["samples"] for q in s["queries"]))
        if found[part]["finished"]:                    # Otherwise these would be other questions.
            first = distinct[:read(program.PLAN)["scores"]["questions"]]
            check(program.ids_hash(first) == read(program.PLAN)["questions_sha256"]["held_out"], "Not the questions of the check")
            found[part].update(score_distinct=sum(r["samples"][0]["reward"] for r in distinct) / len(distinct), distinct=len(distinct),
                               score_check_300=sum(r["samples"][0]["reward"] for r in first) / len(first))
    _atomic_json(out / "report.json", dict(dtype=config["settings"]["dtype"], parts=found))
    print(json.dumps({p: {k: v for k, v in r.items() if k in ("score", "score_check_300", "questions", "finished", "reserved_gib")} for p, r in found.items()}, indent=1))
    return found


# ---- Preparation ----

def setup(folder, download=True, source=None):
    """A folder that does not depend on the repository any more, so that later commits cannot change a paused run.

    source: an older folder, whose pinned models and Spider archive are copied instead of downloaded. Nothing in it changes."""
    import sql_agent_check as program
    folder = Path(folder).resolve()
    code, lock = folder / "code", Lock(folder)
    folder.mkdir(parents=True, exist_ok=True)
    check(lock.take(), "The job of this folder is running. Pause it first")
    check(not (folder / "results").exists() or code.exists(), "Unexpected folder")
    if not code.exists():
        temporary = folder / "code.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        names = [f"{n}.py" for n in program.modules("sql_baselines", "sql_agent_check", "sql_agent_train", *SOURCES)]
        for name in names + [CONFIG.name, program.PLAN.name, "spider_split.json", "e10_requirements.txt"]:
            shutil.copyfile(HERE / name, temporary / name)
        temporary.replace(code)
    for name, text in COMMANDS.items():
        (folder / name).write_text(text.format(python=sys.executable), encoding="oem", newline="\r\n")
    if download:
        plan = read(program.PLAN)
        program.check_pins(plan)                       # Before 9 GB are downloaded.
        pinned = {folder / "models" / k / n: sha for k, m in plan["models"].items() for n, sha in m["files"].items()}
        for path, sha256 in {**pinned, folder / "spider.zip": plan["data"]["sha256"]}.items():
            old = Path(source) / path.relative_to(folder) if source else None
            if old and old.exists() and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(old, path)
            if path.exists() and checksum(path) != sha256:
                path.unlink()                          # A download that was interrupted.
        shutil.rmtree(folder / "spider", ignore_errors=True)
        program.fetch(folder, plan, time.time() + 4 * 3600)
    lock.free()
    print(f"Ready. Double-click {folder / 'CONTINUE.cmd'} to start and {folder / 'PAUSE.cmd'} to stop. Nothing was started.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "run", "pause", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--from", dest="source", type=Path, help="For setup: an older folder with the pinned files")
    args = parser.parse_args()
    if args.action == "setup":
        settle(kernel())
        sys.exit(setup(args.folder, source=args.source))
    sys.exit({"run": run, "pause": pause, "report": lambda f: report(f) and None}[args.action](args.folder))
