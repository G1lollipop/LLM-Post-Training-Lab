"""Verify trusted local restart snapshots and exported milestone weights on CPU."""
import argparse
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from night_worker import BATCH, check, checksum, read


def audit(root, arm, end):
    plan = read(root/"plan.json")
    folder = root/arm
    metrics = read(folder/"metrics.json")["steps"][:end]
    check(len(metrics)==end, "Incomplete history")
    sha = checksum(root/"plan.json")
    torch.set_num_threads(2)
    for i in range(1,end+1):
        state = torch.load(folder/f"state-{i:03}.pt",map_location="cpu",weights_only=False)
        cfg = state["config"]
        check(cfg["inputs"]==plan["inputs"] and cfg["plan"]==sha and cfg["beta"]==plan["arms"][arm]
              and state["cursor"]==i*BATCH and state["steps"]==metrics[:i]
              and state["cuda"].numel()>0 and state["cpu"].numel()>0
              and state["python"] and state["numpy"], "Invalid snapshot")
        params = dict(zip(cfg["names"],state["weights"],strict=True))
        num_updates = sum(s["applied"] for s in metrics[:i])
        opt = state["optimizer"]["state"]
        check(len(params)==len(cfg["names"]) and all(".default." in k for k in params)
              and len(opt)==(len(params) if num_updates else 0)
              and all(x["step"].item()==num_updates for x in opt.values()),
              "Adam state or parameter mismatch")
        for p in list(params.values())+[t for x in opt.values() for t in x.values()]:
            check(torch.isfinite(p).all().item(),"Nonfinite state")
        path = folder/f"step-{i}"
        if i==end or path.exists():
            exported = load_file(path/"adapter_model.safetensors")
            expected = {k.replace(".default.","."):v for k,v in params.items()}
            check(expected.keys()==exported.keys() and all(torch.equal(v,exported[k])
                  for k,v in expected.items()), "Export differs from restart weights")
            print(arm,i,num_updates,len(params),state["cursor"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("arm")
    parser.add_argument("end",type=int)
    args=parser.parse_args()
    audit(args.root,args.arm,args.end)
