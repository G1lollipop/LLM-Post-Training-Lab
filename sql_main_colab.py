"""Colab without Google Drive: this computer starts the job with the `colab` command and copies every saved update while it runs.

    python sql_main_colab.py FILE STORE --session NAME       FILE is from `sql_main.py build --place colab`. STORE is a folder on this computer

It takes one free T4, gives it the runs in STORE, copies new ones back until the job ends, and stops the runtime. After a stop or a lost
runtime the same command goes on from the last copy. The session ends too if the runtime gives no answer for 10 minutes, or if no new
update comes for 45. This computer must stay awake. It buys nothing, and needs a signed-in `colab`
command, on Windows inside WSL.
"""
import argparse
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

from e10_data import check, checksum
from sql_main import COLAB_INPUT, COLAB_STORE, copy, files_of, manifest_of

EVERY = 30                     # Seconds between two looks. An update takes minutes.
PART = 16 * 2 ** 20            # Bytes of one upload. 300 MB at once ended in a timeout.
LOST = 600                     # Seconds without an answer. Then the runtime counts as lost.
STALLED = 2700                 # Seconds without a new update here. The start takes minutes, and so does an update.


def command(*args):
    return (["wsl.exe", "-d", "Ubuntu", "--exec", "bash", "-lc", 'exec colab "$@"', "colab"] if os.name == "nt" else ["colab"]) + [str(a) for a in args]


def there(path):
    """A path of this computer as the `colab` command sees it."""
    path = Path(path).resolve()
    return f"/mnt/{path.drive[0].lower()}{path.as_posix()[2:]}" if os.name == "nt" else str(path)


class Colab:
    def __init__(self, session):
        self.session = session

    def call(self, name, *args, seconds=300):
        done = subprocess.run(command(name, "-s", self.session, *args), stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=seconds)
        check(done.returncode == 0, f"colab {name} failed: {(done.stderr or done.stdout)[-300:]}")
        return done.stdout

    def download(self, remote, local):
        local.parent.mkdir(parents=True, exist_ok=True)
        local.unlink(missing_ok=True)
        self.call("download", remote, there(local))
        check(local.exists(), f"Nothing was downloaded for {remote}")
        with open(local, "r+b") as file:               # On the disk before it replaces a good copy.
            os.fsync(file.fileno())

    def ls(self, remote):
        return {word.strip("/").split("/")[-1] for word in self.call("ls", remote, seconds=60).split()}

    def upload(self, local, remote):
        self.call("upload", there(local), remote)


def restore(store, name):
    """If a loop stopped between the two renames of mirror(), the good copy still has its other name."""
    mine, old = store / name, store / ".copying" / f"{name}.old"
    if old.exists() and not mine.exists():
        old.rename(mine)


def mirror(colab, name, store, remote=COLAB_STORE):
    """Copy the newest whole version of one run. Returns its step, or None if there is nothing new. The old copy stays until the new
    one is complete and every hash is right, so a runtime that dies at any time leaves a good copy here."""
    store, work = Path(store), Path(store) / ".copying"
    mine, new, old = store / name, work / name, work / f"{name}.old"
    restore(store, name)
    shutil.rmtree(new, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    colab.download(f"{remote}/{name}/manifest.json", new / "manifest.json")
    manifest, known = manifest_of(new), manifest_of(mine)
    check(manifest and {"step", "files", "code", "at"} <= manifest.keys(), f"The manifest of {name} is not whole")
    if known:
        if manifest["at"] == known["at"] and manifest["files"] == known["files"]:
            return None
        check(manifest["step"] >= known["step"], f"{name} is at update {manifest['step']} there and at {known['step']} here")
        check(manifest["code"] == known["code"], f"{name} has another code or plan there")
    for file, sha256 in manifest["files"].items():
        if known and known["files"].get(file) == sha256 and (mine / file).exists():
            copy(mine / file, new / file)
        else:
            colab.download(f"{remote}/{name}/{file}", new / file)
        # Also if the job has just replaced the file. Then the next look gets the next version.
        check(checksum(new / file) == sha256, f"{name}/{file} is not whole")
    if mine.exists():
        mine.rename(old)
    new.rename(mine)
    shutil.rmtree(old, ignore_errors=True)
    return manifest["step"]


def look(colab, store):
    """Copy what is new. Returns the numbers of runs that could not be copied and that were, or None if the runtime did not answer."""
    try:
        names = sorted(n for n in colab.ls(COLAB_STORE) if n.startswith("s2"))
    except (ValueError, subprocess.TimeoutExpired) as error:
        if "not found: " + COLAB_STORE in str(error):  # The runtime answers, but the job has not made its store yet.
            return 0, 0
        print(time.strftime("%H:%M"), "No answer:", error, flush=True)
        return None
    missed = copied = 0
    for name in names:
        try:
            began, step = time.time(), mirror(colab, name, store)
            if step is not None:
                copied += 1
                print(f"{time.strftime('%H:%M')} {name}: update {step} is on this computer, {time.time() - began:.0f} s", flush=True)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            try:
                if "manifest.json" not in colab.ls(f"{COLAB_STORE}/{name}"):   # The run has started, but has no update yet.
                    continue
            except (ValueError, subprocess.TimeoutExpired):
                pass
            missed += 1
            print(time.strftime("%H:%M"), "Not copied:", error, flush=True)
    return missed, copied


def needed(script):
    """The runs of the job and those they start from, or None if the file does not say it."""
    found = re.search(r"'lanes': (\[\[.*?\]\])", Path(script).read_text(encoding="utf-8"))
    names = {n for lane in ast.literal_eval(found[1]) for n in lane} if found else None
    return names and names | {f"{n.split('-')[0]}-{arm}" for n in names for arm in (("grpo", "same") if n.endswith("-float32") else ("sft",))}


def pack(store, path, names=None):
    """The runs of a store in one file. Nobody needs the states of a finished run again."""
    runs = [p for p in sorted(Path(store).glob("s2*")) if (names is None or p.name in names) and manifest_of(p)]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for run in runs:
            for name, file in {**files_of(run), "manifest.json": run / "manifest.json"}.items():
                if name.startswith(("state-", "episodes-")) and (run / "adapter/progress.json").exists():
                    continue
                archive.write(file, f"{run.name}/{name}")
    return [p.name for p in runs]


def give(colab, path):
    """Upload a file in parts. sql_main.session puts them together, and the hashes of the runs show whether they are whole."""
    with open(path, "rb") as file, TemporaryDirectory() as tmp:
        part = Path(tmp) / "part"
        for number, data in enumerate(iter(lambda: file.read(PART), b"")):
            part.write_bytes(data)
            for left in (2, 1, 0):
                try:
                    colab.upload(part, f"{COLAB_INPUT}.zip.{number:03}")
                    break
                except (ValueError, subprocess.TimeoutExpired):
                    if not left:
                        raise


class Lock:
    """Only one loop may use a store. The system frees it when the process ends, also after a crash."""

    def __init__(self, store):
        self.path = Path(store) / ".lock"

    def __enter__(self):
        self.file = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise ValueError(f"Another loop is using {self.path.parent}. Nothing was started") from None

    def __exit__(self, *_):
        self.file.close()


def follow(colab, store, job):
    """Copy updates until the job ends. Returns None then, or the reason to give up."""
    answered = progress = said = time.time()
    failures = 0
    while job.poll() is None:
        found, now = look(colab, store), time.time()
        if found is None:
            failures += 1
            # Three at least, because after a sleep of this computer the first look can fail although the runtime is fine.
            if failures >= 3 and now - answered >= LOST:
                return f"The runtime gave no answer for {(now - answered) / 60:.0f} minutes"
        else:
            answered, failures = now, 0
            if found[1]:
                progress = said = now
            elif now - progress >= STALLED:
                return f"No new update came for {(now - progress) / 60:.0f} minutes"
            elif now - said >= STALLED / 3:
                said = now
                print(f"{time.strftime('%H:%M')} No new update for {(now - progress) / 60:.0f} minutes. The session ends at {STALLED / 60:.0f}", flush=True)
        time.sleep(EVERY)


def last_files(colab, store, session):
    """The last update, the finished adapters and the log. False if a run could not be copied."""
    done = False
    for _ in range(5):
        found = look(colab, store)
        done = found is not None and not found[0]
        if done:
            break
        time.sleep(EVERY)
    try:
        colab.download(f"{COLAB_STORE}/lane-0.log", store / f"{session}-lane-0.log")                       # Only to read.
    except (OSError, ValueError, subprocess.TimeoutExpired):
        print("No log of the lane", flush=True)
    return done


def stop(colab):
    for _ in range(3):
        try:
            colab.call("stop", seconds=120)
            return True
        except (ValueError, subprocess.TimeoutExpired) as error:
            print("Not stopped:", error, flush=True)
            time.sleep(EVERY)
    print(f"LOOK YOURSELF: `colab sessions` must not list {colab.session}. If it does, run `colab stop -s {colab.session}`", flush=True)
    return False


def run(script, store, session):
    """Returns the exit code of the job, 75 for a pause, or 1 if the job, a copy or the stop went wrong."""
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    with Lock(store):
        return run_alone(script, store, session)


def run_alone(script, store, session):
    colab = Colab(session)
    for path in (store / ".copying").glob("*.old"):    # Before the upload, which would miss it.
        restore(store, path.name.removesuffix(".old"))
    try:
        colab.call("new", "--gpu", "T4", seconds=300)
    except subprocess.TimeoutExpired:                  # It may have got a runtime. After an error it has none, or the name belongs to another session.
        stop(colab)
        raise
    code = 1
    try:
        with TemporaryDirectory() as tmp:
            names = pack(store, Path(tmp) / "runs.zip", needed(script))
            if names:
                began = time.time()
                give(colab, Path(tmp) / "runs.zip")
                print(f"Gave it {', '.join(names)}, {time.time() - began:.0f} s", flush=True)
        # In the foreground of the kernel, so that Colab sees a busy runtime. Downloads work beside it.
        with open(store / f"{session}.log", "ab") as log:
            job = subprocess.Popen(command("exec", "-s", session, "-f", there(script), "--timeout", 0), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                reason = follow(colab, store, job)
            finally:
                if job.poll() is None:
                    job.kill()
        if reason:
            print(f"{reason}. This session ends. The copies here are good. Start the same command again", flush=True)
        else:
            code = job.returncode
            print("The job ended with code", code, flush=True)
        if not last_files(colab, store, session):
            print("The last files could not be copied. The copies here are good, but maybe not the newest", flush=True)
            code = code or 1
    finally:
        stopped = stop(colab)                          # Whatever happened.
    return code if stopped else code or 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--session", default="sql-main")
    args = parser.parse_args()
    sys.exit(run(args.script, args.store, args.session))
