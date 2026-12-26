"""Colab without Google Drive: this computer starts the job with the `colab` command and copies every saved update while it runs.

    python sql_main_colab.py FILE STORE --session NAME       FILE is from `sql_main.py build --place colab`. STORE is a folder on this computer

It takes one free T4, gives it the runs in STORE, copies new ones back until the job ends, and stops the runtime. After a stop or a lost
runtime the same command goes on from the last copy. This computer must stay awake. It buys nothing, and needs a signed-in `colab`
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
FAILURES = 20                  # Looks in a row without an answer, about 10 minutes or more. Then the runtime counts as lost.


def command(*args):
    return (["wsl.exe", "-d", "Ubuntu", "--exec", "bash", "-lc", 'exec colab "$@"', "colab"] if os.name == "nt" else ["colab"]) + [str(a) for a in args]


def there(path):
    """A path of this computer as the `colab` command sees it."""
    path = Path(path).resolve()
    return f"/mnt/{path.drive[0].lower()}{path.as_posix()[2:]}" if os.name == "nt" else str(path)


class Colab:
    def __init__(self, session):
        self.session = session

    def call(self, name, *args, seconds=900):
        done = subprocess.run(command(name, "-s", self.session, *args), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=seconds)
        check(done.returncode == 0, f"colab {name} failed: {(done.stderr or done.stdout)[-300:]}")
        return done.stdout

    def download(self, remote, local):
        local.parent.mkdir(parents=True, exist_ok=True)
        local.unlink(missing_ok=True)
        self.call("download", remote, there(local))
        check(local.exists(), f"Nothing was downloaded for {remote}")

    def upload(self, local, remote):
        self.call("upload", there(local), remote)


def mirror(colab, name, store, remote=COLAB_STORE):
    """Copy the newest whole version of one run. Returns its step, or None if there is nothing new. The old copy stays until the new
    one is complete and every hash is right, so a runtime that dies at any time leaves a good copy here."""
    store, work = Path(store), Path(store) / ".copying"
    mine, new, old = store / name, work / name, work / f"{name}.old"
    if old.exists() and not mine.exists():             # This computer stopped between the two renames.
        old.rename(mine)
    shutil.rmtree(work, ignore_errors=True)
    colab.download(f"{remote}/{name}/manifest.json", new / "manifest.json")
    manifest, known = manifest_of(new), manifest_of(mine)
    check(manifest, f"The manifest of {name} is not whole")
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
    shutil.rmtree(work, ignore_errors=True)
    return manifest["step"]


def runs_there(colab, remote=COLAB_STORE):
    return sorted({word.strip("/").split("/")[-1] for word in colab.call("ls", remote).split() if word.strip("/").split("/")[-1].startswith("s2")})


def look(colab, store):
    """Copy what is new. Returns the number of runs that could not be copied now, or None if the runtime did not answer."""
    try:
        names = runs_there(colab)
    except (ValueError, subprocess.TimeoutExpired) as error:
        if "not found: " + COLAB_STORE in str(error):  # The runtime answers, but the job has not made its store yet.
            return 0
        print(time.strftime("%H:%M"), "No answer:", error, flush=True)
        return None
    missed = 0
    for name in names:
        try:
            began, step = time.time(), mirror(colab, name, store)
            if step is not None:
                print(f"{time.strftime('%H:%M')} {name}: update {step} is on this computer, {time.time() - began:.0f} s", flush=True)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            missed += 1
            print(time.strftime("%H:%M"), "Not copied:", error, flush=True)
    return missed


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


def run(script, store, session):
    colab, store = Colab(session), Path(store)
    store.mkdir(parents=True, exist_ok=True)
    colab.call("new", "--gpu", "T4")
    try:
        with TemporaryDirectory() as tmp:
            names = pack(store, Path(tmp) / "runs.zip", needed(script))
            if names:
                began = time.time()
                give(colab, Path(tmp) / "runs.zip")
                print(f"Gave it {', '.join(names)}, {time.time() - began:.0f} s", flush=True)
        # In the foreground of the kernel, so that Colab sees a busy runtime. Downloads work beside it.
        with open(store / f"{session}.log", "ab") as log:
            job, silent = subprocess.Popen(command("exec", "-s", session, "-f", there(script), "--timeout", 0), stdout=log, stderr=subprocess.STDOUT), 0
            try:
                while job.poll() is None:
                    silent = silent + 1 if look(colab, store) is None else 0
                    check(silent < FAILURES, "The runtime is lost. The copies here are good. Start the same command again")
                    time.sleep(EVERY)
            finally:
                if job.poll() is None:
                    job.kill()
        for _ in range(5):                             # The last update, and the finished adapters.
            if look(colab, store) == 0:
                break
            time.sleep(EVERY)
        else:
            raise RuntimeError("The last files could not be copied")
        try:
            colab.download(f"{COLAB_STORE}/lane-0.log", store / f"{session}-lane-0.log")                   # Only to read.
        except (ValueError, subprocess.TimeoutExpired):
            print("No log of the lane", flush=True)
        return job.returncode
    finally:
        colab.call("stop")                             # Whatever happened. A lost runtime makes this fail loudly.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--session", default="sql-main")
    args = parser.parse_args()
    sys.exit(run(args.script, args.store, args.session))
