"""Private script template. The local launcher supplies an allowlisted archive. Practice files come from a private dataset."""
import base64
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

BUNDLE = "@BUNDLE@"
DIGEST = "@DIGEST@"
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(tmp):
    packed = base64.b85decode(BUNDLE)
    if sha(packed) != DIGEST:
        raise ValueError("Kernel archive changed")
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        archive.extractall(tmp)
    return json.loads((tmp / "claim.json").read_bytes())


def inputs(tmp, claim):
    for name, digest in claim["sources"].items():
        if (tmp/name).is_file() and sha((tmp/name).read_bytes()) != digest:
            raise ValueError("Source hash changed")
    for key, digest in claim["payloads"].items():
        path = tmp/(key+".json")
        if key in claim["data"]["files"]:
            saved = claim["data"]["files"][key]
            found = list(INPUT.rglob(saved["name"]))
            if len(found) != 1 or sha(found[0].read_bytes()) != saved["sha256"]:
                raise ValueError("Practice dataset missing or changed")
            path.write_bytes(lzma.decompress(found[0].read_bytes()))
        if key == "final" and claim["parent"] and not path.exists():
            continue  # The verified parent carries the frozen prompt file.
        if sha(path.read_bytes()) != digest:
            raise ValueError("Task hash changed")
    if not claim["parent"]:
        return []
    found = list(INPUT.rglob("session.json"))
    if len(found) != 1:
        raise ValueError("Parent output missing")
    return [found[0].parent]


def install(tmp, claim, began):
    def run(step, *args):
        proc = subprocess.run(args, cwd=tmp, capture_output=True, timeout=min(900, began+claim["hard"]-time.time()))
        if proc.returncode:
            raise RuntimeError(f"{step} failed with code {proc.returncode}: {proc.stderr.decode(errors='replace')[-500:]}")
        return proc.stdout.decode()

    python = tmp/"env/bin/python"
    run("uv", sys.executable, "-m", "pip", "install", "-q", "uv")
    run("Python", "uv", "venv", "-q", "--python", "3.12.16", tmp/"env")
    run("Packages", "uv", "pip", "install", "-q", "--python", python, "--index-strategy", "unsafe-best-match",
        "-r", "e10_requirements.txt")
    locked = {line for line in (tmp/"e10_requirements.txt").read_text().splitlines() if "==" in line}
    if set(run("Package list", "uv", "pip", "freeze", "--python", python).splitlines()) != locked:
        raise ValueError("Package lock mismatch")
    model = json.loads((tmp/"sql_probe.json").read_bytes())["models"]["2b"]
    (tmp/"model").mkdir()
    for name in model["files"]:
        run("Model", "curl", "-sSfL", "--retry", "3", "-o", tmp/"model"/name,
            f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}")
    return python


def main(tmp, began):
    claim, error = extract(tmp), None
    try:
        previous = inputs(tmp, claim)
        python = install(tmp, claim, began)
        env = dict(os.environ, PYTHONPATH=str(tmp), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        for action, more in (("session", previous), ("rescue", [])):
            try:
                subprocess.run([python, "e13_session.py", action, OUT, str(began), *more], cwd=tmp, env=env,
                               timeout=began+claim["hard"]-time.time())
            except subprocess.TimeoutExpired:
                pass
            if (OUT/"session.json").exists():
                return
        raise RuntimeError("Session process died")
    except Exception as failure:
        error = failure
    # These texts come from this file or from the installer. Training has not produced any of them.
    state = dict(number=claim["number"], claim=sha(json.dumps(claim, sort_keys=True).encode()), done=claim["done"],
                 failed=[], lanes=[], setup=True, status="failed", files={}, archives={},
                 errors=[dict(job="setup", type=type(error).__name__, message=str(error))], hours=(time.time()-began)/3600)
    (OUT/"session.tmp").write_text(json.dumps(state))
    (OUT/"session.tmp").replace(OUT/"session.json")
    print(state["errors"], flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        main(Path(scratch), time.time())
