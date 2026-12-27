"""Reconstruct overnight outcomes from local token IDs and paired greedy predictions."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from transformers import AutoTokenizer
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))   # The shared code.

from gsm8k_metrics import parse_gold, parse_prediction
from night_worker import (DEFAULT_MODEL, BATCH, GROUP, CAP, SEED, _question_hash,
                          check, checksum, inputs, read, render_prompt)
from report_grpo import paired
from report_sft import read_run


def audit_batch(records, rows, tok):
    counts = Counter()
    by_question = []
    for rec, row in zip(records, rows, strict=True):
        prompt = render_prompt(tok,row["question"],"v3")
        check(rec["question_sha256"] == _question_hash(row["question"])
              and rec["prompt_sha256"] == _question_hash(prompt)
              and len(rec["samples"]) == GROUP, "Prompt or G mismatch")
        hits = 0
        for sample in rec["samples"]:
            ids = sample["ids"]
            ended = ids[-1] == tok.eos_token_id
            check(0 < len(ids) <= CAP and (ended or len(ids)==CAP)
                  and tok.eos_token_id not in ids[:-1], "Invalid EOS boundary")
            text = tok.decode(ids,skip_special_tokens=True).strip()
            value = parse_prediction(text)
            status = ("capped" if not ended else "invalid" if value is None else
                      "correct" if value==parse_gold(row["answer"]) else "wrong")
            check(sample["text"]==text and status==sample["status"]
                  and sample["reward"]==int(status=="correct"), "Reward mismatch")
            hits += status=="correct"
            counts["valid"] += value is not None
            counts["tokens"] += len(ids)
            counts["capped"] += not ended
        counts["hits"] += hits
        counts["zero" if hits==0 else "one" if hits==GROUP else "mixed"] += 1
        by_question.append(hits)
    return counts,by_question


def audit(folder, rows, tok, n, train):
    steps = read(folder/"metrics.json")["steps"]
    check(len(steps)==n, "Step count")
    total, hits, curve = Counter(), [], []
    for i,s in enumerate(steps):
        path = folder/f"rollout-{i+1:03}.jsonl"
        check(checksum(path)==s["sha256"] and s["step"]==i+1, "Rollout integrity")
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        c,h = audit_batch(records,rows[i*BATCH:(i+1)*BATCH],tok)
        check(len(h)==BATCH and c["hits"]==BATCH*GROUP*s["reward"]
              and all(c[k]==s[k] for k in ("mixed","tokens","capped"))
              and math.isfinite(s["entropy"]), "Metric mismatch")
        if train:
            check(math.isfinite(s["kl"]+s["grad_norm"]) and (i or abs(s["kl"])<=1e-5)
                  and s["applied"]==(s["grad_norm"]>0) and (s["applied"] or not c["mixed"]),
                  "Invalid update")
        total.update(c)
        hits.extend(h)
        curve.append(dict(**s,valid=c["valid"],zero=c["zero"],one=c["one"]))
    samples = len(hits)*GROUP
    seconds = sum(s["seconds"] for s in steps)
    tokens = total["tokens"]
    stats = dict(groups=len(hits),samples=samples,counts=dict(total),mean_reward=total["hits"]/samples,
                 uniform_rate=1-total["mixed"]/len(hits),valid_rate=total["valid"]/samples,
                 capped_rate=total["capped"]/samples,mean_length=tokens/samples,
                 seconds=seconds,tokens_per_second=tokens/seconds,
                 peak_bytes=max(s["peak"] for s in steps),curve=curve)
    for key in (["entropy","kl"] if train else ["entropy"]):
        stats[key]=sum(s[key]*s["tokens"] for s in steps)/tokens
    if train:
        stats["updates"]=sum(s["applied"] for s in steps)
    return stats,hits


def bootstrap(before,after):
    rng = random.Random(SEED)
    diffs = [(b-a)/GROUP for a,b in zip(before,after,strict=True)]
    means = sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(5000))
    return dict(delta=sum(diffs)/len(diffs),percentile95=[means[124],means[4874]])


def report(root):
    plan = read(root/"plan.json")
    manifest,dev,selection = inputs()
    check(plan["inputs"]==manifest and all(checksum(Path(__file__).with_name("run_night.py") if k=="run_night" else SRC/(k+".py"))==v for k,v in plan["code"].items()),
          "Input or code drift")
    summary = read(root/"summary.json")
    jobs = summary["jobs"]
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL,local_files_only=True)
    cold, training, development, adapters = {}, {}, {}, {}
    for label,j in jobs.items():
        if j["state"]!="done" or "eval" in label:
            continue
        arm,step = label.rsplit("-",1)
        n = int(step)
        if arm.startswith("cold"):
            stats,h = audit(root/arm,dev,tok,n,False)
            if arm=="cold-0":
                original=h
            if "cold-0" in cold or arm=="cold-0":
                stats["paired_reward_vs_original"]=bootstrap(original,h)
            cold[arm]=stats
        else:
            path = root/arm/f"step-{n}"
            progress = read(path/"progress.json")
            sha = checksum(path/"adapter_model.safetensors")
            check(progress["adapter_sha256"]==sha and progress["examples"]==n*BATCH
                  and progress["settings"]==dict(**manifest,beta=plan["arms"][arm])
                  and progress["steps"]==read(root/arm/"metrics.json")["steps"][:n],
                  "Milestone mismatch")
            adapters[label]=sha
            training[arm]=n
    for arm,n in training.items():
        stats,_ = audit(root/arm,selection,tok,n,True)
        stats["beta"]=plan["arms"][arm]
        training[arm]=stats
    for size,offset,path in [(192,64,"results/validation/3000"),(64,0,"results/sft/eval-3000")]:
        base = read_run(Path(path),dev,offset=offset,limit=size)
        sha = manifest["sft_sha256"]
        check(base[0]["model"]["adapter"]["sha256"]==sha and base[0]["model"]["weights_sha256"]==manifest["base"]
              and base[0]["settings"]["prompt_version"]=="v3" and not base[0]["settings"]["enable_thinking"]
              and base[0]["settings"]["max_new_tokens"]==384 and base[0]["settings"]["batch_size"]==32,
              "Wrong reference")
        runs = {"sft":base}
        for label,digest in adapters.items():
            job = jobs.get(f"{label}-eval{size}",{})
            if job.get("state")!="done":
                continue
            run = read_run(Path(job["command"][-1]),dev,offset=offset,limit=size)
            adapter = run[0]["model"]["adapter"]
            check(adapter["sha256"]==digest and adapter["reference_sha256"]==sha,"Wrong checkpoint")
            runs[label]=run
        pairs = {}
        for label,run in runs.items():
            if label!="sft":
                pairs["sft_to_"+label]=paired(base,run)
            if label.startswith("kl"):
                pairs["control-16_to_"+label]=paired(runs["control-16"],run)
        development[str(size)] = dict(metrics={k:r[2] for k,r in runs.items()},paired=pairs)
    supplemental = {}
    if (root/"repeat/summary.json").exists():
        supplemental = report(root/"repeat")
        for size,offset in [(192,64),(64,0)]:
            label=f"control-16-eval{size}"
            a,b=[read_run(Path(read(path/"summary.json")["jobs"][label]["command"][-1]),
                          dev,offset=offset,limit=size) for path in (root,root/"repeat")]
            supplemental["development"][str(size)]["paired"]["control_to_repeat"]=paired(a,b)
    return dict(plan_sha256=checksum(root/"plan.json"),versions=plan["versions"],gpu=plan["gpu"],
                python=plan["python"],window_start=plan["start"],deadline=plan["deadline"],
                finished=summary["finished"],job_seconds={k:v.get("seconds") for k,v in jobs.items()},
                order_sha256={k:hashlib.sha256("".join(manifest[k]).encode()).hexdigest()
                              for k in ("train","dev")},
                settings={k:v for k,v in manifest.items()
                          if k not in ("train","dev","dataset","base","adapters")},
                scoring=plan["scoring"],
                repeat=supplemental,
                source=plan["code"],dataset=manifest["dataset"],base=manifest["base"],
                sft=manifest["adapters"],checkpoints=adapters,cold=cold,training=training,
                development=development,jobs={k:v["state"] for k,v in jobs.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=json.dumps(report(args.root),indent=2,allow_nan=False)
    with args.output.open("x",encoding="utf8") as f:
        print(data,file=f)
