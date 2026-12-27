"""Supplemental uninterrupted same-seed control, only after the original queue."""
import os
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", CUDA_VISIBLE_DEVICES="0")
import argparse
from pathlib import Path
import subprocess
import sys
import time

from run_night import freeze, read, _atomic_json, check, now


def repeat(original):
    plan = freeze(original)
    summary = read(original/"summary.json")
    jobs = summary["jobs"]
    check(all(j["state"]=="done" for j in jobs.values()), "Original queue incomplete")
    root = original/"repeat"
    root.mkdir(exist_ok=True)
    _atomic_json(root/"plan.json",plan)
    path = root/"status.json"
    status = read(path) if path.exists() else {}
    labels = ["control-16","control-16-eval192","control-16-eval64"]
    costs = [max(jobs[k+"-16"+suffix]["seconds"] for k in ("kl01","kl04","kl001"))*1.25
             for suffix in ("","-eval192","-eval64")]
    for i,label in enumerate(labels):
        old = status.get(label,{})
        if old.get("state")=="done":
            continue
        attempt = old.get("attempt",0)+1
        check(attempt<=2, "Repeat retry limit")
        remaining = plan["stop"]-time.time()
        if remaining < sum(costs[i:]):
            status[label]=dict(state="skipped",reason="budget")
            _atomic_json(path,status)
            return
        cmd = [s.replace(str(original),str(root)) for s in jobs[label]["command"]]
        if i:
            cmd[-1] += f"-repeat-{attempt}"
        entry = dict(command=cmd,state="running",attempt=attempt,start=now().isoformat())
        status[label]=entry
        _atomic_json(path,status)
        print(label,entry,flush=True)
        t = time.time()
        with (root/f"{label}-{attempt}.log").open("ab") as log:
            try:
                code = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,
                                      timeout=min(remaining,2*costs[i])).returncode
            except subprocess.TimeoutExpired:
                code = 124
        entry.update(state="failed" if code else "done",code=code,seconds=time.time()-t)
        _atomic_json(path,status)
        check(code==0,"Repeat failed")
    _atomic_json(root/"summary.json",dict(jobs=status,finished=now().isoformat()))


if __name__=="__main__":
    import msvcrt
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    with Path("results/night.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        repeat(args.root)
