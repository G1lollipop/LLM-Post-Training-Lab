"""Private script template. The local launcher supplies an allowlisted archive."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

BUNDLE = "@BUNDLE@"
DIGEST = "@DIGEST@"


def bootstrap(tmp, began):
    packed = base64.b85decode(BUNDLE)
    if hashlib.sha256(packed).hexdigest() != DIGEST:
        raise ValueError("Kernel archive changed")
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        archive.extractall(tmp)
    claim = json.loads((tmp / "claim.json").read_bytes())
    for name, digest in claim["sources"].items():
        if (tmp/name).is_file() and hashlib.sha256((tmp/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Source hash changed")
    for key, digest in claim["payloads"].items():
        if key == "final" and claim["parent"] and not (tmp/"final.json").exists():
            continue  # The verified parent carries the frozen prompt file.
        if hashlib.sha256((tmp/(key+".json")).read_bytes()).hexdigest() != digest:
            raise ValueError("Task hash changed")

    def run(*args):
        proc = subprocess.run(args, cwd=tmp, capture_output=True, timeout=min(900, began+claim["hard"]-time.time()))
        if proc.returncode:
            raise RuntimeError("Setup failed")
        return proc.stdout.decode()

    python = tmp/"env/bin/python"
    run(sys.executable, "-m", "pip", "install", "-q", "uv")
    run("uv", "venv", "-q", "--python", "3.12.16", tmp/"env")
    run("uv", "pip", "install", "-q", "--python", python, "--index-strategy", "unsafe-best-match",
        "-r", "e10_requirements.txt")
    locked = {line for line in (tmp/"e10_requirements.txt").read_text().splitlines() if "==" in line}
    if set(run("uv", "pip", "freeze", "--python", python).splitlines()) != locked:
        raise ValueError("Package lock mismatch")
    model = json.loads((tmp/"sql_probe.json").read_bytes())["models"]["2b"]
    (tmp/"model").mkdir()
    for name in model["files"]:
        run("curl", "-sSfL", "--retry", "3", "-o", tmp/"model"/name,
            f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}")
    previous = []
    if claim["parent"]:
        path, = Path("/kaggle/input").rglob("session.json")
        previous = [path.parent]
    env = dict(os.environ, PYTHONPATH=str(tmp), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([python, "e13_session.py", "session", str(began), *previous], cwd=tmp, env=env,
                   timeout=began+claim["hard"]-time.time(), check=True)


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        bootstrap(Path(scratch), time.time())
