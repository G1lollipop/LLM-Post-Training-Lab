"""Sequential Windows supervisor. Resume by repeating the original command."""
import os
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", CUDA_VISIBLE_DEVICES="0")
import argparse
from datetime import datetime, timezone, timedelta
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))   # The shared code.

from night_worker import SIZES, inputs, read, checksum, check, torch, _atomic_json


def now():
    return datetime.now(timezone.utc)


def freeze(root):
    budget = root / "budget.json"
    if not budget.exists():
        start = now()
        _atomic_json(budget, dict(start=start.isoformat(), deadline=(start+timedelta(hours=8)).isoformat()))
    b = read(budget)
    start, deadline = [datetime.fromisoformat(b[k]).timestamp() for k in ("start","deadline")]
    check(start <= time.time() and 0 < deadline-start <= 28800, "Invalid budget")
    gpu = torch.cuda.get_device_name()
    check("5060 Laptop" in gpu, "Wrong GPU")
    manifest, _, _ = inputs()
    sources = ["night_worker", "run_night", "train_grpo", "train_gsm8k", "preference_data",
               "evaluate_gsm8k", "gsm8k_metrics", "fetch_gsm8k"]
    plan = dict(**b, stop=deadline-1800, gpu=gpu, python=sys.version, inputs=manifest,
                versions={p:version(p) for p in ("torch","peft","transformers","numpy")},
                code={p:checksum(Path(__file__) if p=="run_night" else SRC/(p+".py")) for p in sources},
                arms={"control":0., "kl01":.01, "kl04":.04, "kl001":.001},
                milestones=[8,16,32,64], ablation_steps=16,
                scoring=dict(limit=[192,64], cap=384, batch=32, greedy=True))
    path = root / "plan.json"
    if path.exists():
        check(read(path)==plan, "Frozen plan changed")
    else:
        _atomic_json(path, plan)
    return plan


def queue(root):
    plan = freeze(root)
    _atomic_json(root.parent / "latest.json", dict(root=str(root)))
    status = root / "status.json"
    jobs = read(status)["jobs"] if status.exists() else {}
    stop = plan["stop"]

    def record(label, state, **details):
        jobs[label] = dict(state=state, at=now().isoformat(), **details)
        _atomic_json(status, dict(jobs=jobs, updated=now().isoformat()))
        with (root / "events.jsonl").open("a") as f:
            print(json.dumps(dict(job=label, **jobs[label])), file=f)
        print(label, state, flush=True)

    def estimate():
        times = [s["seconds"] for f in root.glob("*/metrics.json") if not f.parent.name.startswith("cold")
                 for s in read(f)["steps"]]
        return 1.2 * sum(times)/len(times) if times else 95

    def score_cost(n):
        values = [v["seconds"] for k,v in jobs.items() if k.endswith("eval"+str(n)) and v["state"]=="done"]
        return 1.25*max(values) if values else (480 if n==192 else 180)

    def job(arm, end, size=0, reserve=0):
        label = f"{arm}-{end}" + (f"-eval{size}" if size else "")
        old = jobs.get(label, {})
        if old.get("state") in ("done","failed"):
            return old["state"]=="done"
        folder = root / arm
        adapter = folder / f"step-{end}"
        micro = old.get("micro",8)
        for attempt in range(old.get("attempt",0)+1, 5):
            if size:
                cost = score_cost(size)
                out = folder / f"eval{size}-{end}-{attempt}"
                args = [str(SRC/"evaluate_gsm8k.py"),"--adapter",str(adapter),"--batch-size","32",
                        "--prompt-version","v3","--max-new-tokens","384","--offset",str(64 if size==192 else 0),
                        "--limit",str(size),"--output",str(out)]
            else:
                completed = len(list(folder.glob("state-*.pt")))
                cost = max(0,end-completed)*estimate()+25
                args = [str(SRC/"night_worker.py"),str(root),arm,str(end),str(micro)]
            if time.time()+cost+reserve > stop:
                record(label,"skipped", reason="budget", estimate=cost, reserve=reserve)
                return False
            cmd = [sys.executable,*args]
            log = root / f"{label}-{attempt}.log"
            info = dict(attempt=attempt, micro=micro, command=cmd, log=str(log), estimate=cost)
            record(label,"running",**info)
            t = time.time()
            try:
                with log.open("ab") as stream:
                    result = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,
                                            timeout=min(stop-t, max(900, cost*2.5)))
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
            info.update(seconds=time.time()-t, code=code)
            if code == 0:
                record(label,"done",**info)
                return True
            if code==42 and not size and micro>1 and attempt<4:
                micro //= 2
                info.update(micro=micro)
                record(label,"retry",**info)
                continue
            record(label,"failed",**info)
            return False
        record(label,"failed",reason="attempt limit")
        return False

    for n in (0,*SIZES):
        job(f"cold-{n}",4)
    reached = []
    for end in plan["milestones"]:
        if not job("control",end,reserve=score_cost(192)):
            break
        reached.append(end)
        if end>=32:
            job("control",end,192)
    for end in reversed(reached):
        job("control",end,192)
    for end in reversed(reached):
        job("control",end,64)
    for arm in list(plan["arms"])[1:]:
        if 16 not in reached or jobs["control-16-eval192"]["state"]!="done":
            record(arm,"skipped",reason="missing scored control")
        elif job(arm,16,reserve=score_cost(192)+score_cost(64)):
            for n in (192,64):
                job(arm,16,n)
    _atomic_json(root / "summary.json", dict(finished=now().isoformat(), jobs=jobs, milestones=reached))


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    root.mkdir(parents=True,exist_ok=True)
    with Path("results/night.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        queue(root)
