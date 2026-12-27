"""One private measurement of sql_shared.py on two T4s, in float32. Written on 23 December 2026 for Kaggle.

It ran once, on Modal on 24 December: the sampler passed, the update ran out of memory at 700 tokens. See MODAL_CHECKS.md.

It is an engineering check and no experiment. It uses practice seed 0, which E13 does not use, and compares no arms.
**It needs Herbert's yes and GPU quota:** about 0.7 h expected, 0.9 h if slow, 1.0 h at most. E13 uses the same quota.

    python shared_check.py build FOLDER --owner OWNER      # local, about a minute. Uploads nothing
    kaggle kernels push -p FOLDER -t 3600 --accelerator NvidiaTeslaT4
    python shared_check.py rehearse FOLDER                 # the same program with a tiny model on the CPU

Each T4 takes one arm. Seconds, measured on Modal on 24 December for the first four rows and estimated from the Kaggle runs
of 23 December for the others:

    setup and model                                              25  (about 120 on Kaggle, with the packages)
    16 warm-up updates, so that answers are partly right        215
    5 of the 10 task batches, old and new sampler               230
    new sampler, longest prompt, every answer at the cap         35
    one fast update of the largest size                          65  (never measured)
    gradients of the old and the fast update, three batches     305
    8 matched steps: old, old with 8 rows, fast                1545
    in all, about                                              2420

The steps start only if the time left covers all of them. The workers are stopped RESERVE seconds before the end, so the
verdict always has its time. An arm that runs out of memory stops, and the other one goes on. result.json says for each part `failed` if a known number breaks a limit, otherwise
`incomplete` if a number is missing, repeated or nonfinite, otherwise `passed`. If the installation fails, it has the reason.
No reward, answer or number of right answers is written or printed.

Rule for the steps. AdamW turns rounding in almost zero gradients into full steps, so a correct update also moves away
from the old one. The old update with 8 rows shows how far rounding goes on this card. After 8 steps the distance of fast
to old may be at most min(0.02, max(0.01, 2 x distance of old with 8 rows)). If the latter is above 0.01, it is too noisy
to judge, and the part is `incomplete`. Both distances are always reported.

Rule for the samples. Up to and including the first different token of an answer, both samplers have the same text before
them. So their probabilities must agree there, also at that token itself:
- the log-probability of each token that the first sampler drew may differ by at most LOGPROB in the second one,
- a difference of LOGPROB changes at most about 2 x LOGPROB of the draws. More first differences than that, per token
  compared, are a fault, even if the probabilities agree. One in the whole run is always allowed.
Tokens after a first difference cannot be compared. If they are more than 1%, the part is not complete.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

# Limits, fixed before the run.
GRADIENT = 0.001          # Relative difference between fast and old, before and after clipping, every batch and arm.
STEPS = 0.01, 0.02        # Smallest and largest limit for the distance of fast to old after 8 steps, each arm. See above.
NOISE = 0.01              # Largest distance of old with 8 rows to old that still allows a judgement.
FREE_GIB = 0.5            # Card memory minus the highest allocation of the fast update, also at its largest size.
LOGPROB = 0.001           # Largest difference of the log-probability of a sampled token.
FLIPS = 2 * LOGPROB       # First differences per compared token.
SAMPLING = 0.75           # Seconds of the new sampler over those of the old one, summed over the ten batches.
COMPARED = 0.99           # Share of the tokens before a difference. Fewer than this is incomplete.

ARMS = ("grpo", "positive")
SEED, LR = 0, 1e-4        # The largest learning rate of E13.
BATCHES, GRADIENTS, MATCHED, WARMUP = 10, 3, 8, 16
SIZE, GROUP, CAP, MICRO = 8, 8, 160, 16
BUDGET, RESERVE = 3500, 120
MEMORY = 3                # Exit code of a worker that ran out of memory. The other one goes on.
METHODS = ("old", "old8", "fast")
OUT = Path("/kaggle/working")

KERNEL = '''"""Built by shared_check.py."""
import base64, hashlib, io, sys, time, zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
BEGAN, BUNDLE, DIGEST = time.time(), "@BUNDLE@", "@DIGEST@"
with TemporaryDirectory() as tmp:
    packed = base64.b85decode(BUNDLE)
    assert hashlib.sha256(packed).hexdigest() == DIGEST
    zipfile.ZipFile(io.BytesIO(packed)).extractall(tmp)
    sys.path.insert(0, tmp)
    import shared_check
    shared_check.session(Path(tmp), BEGAN)
'''


# ---- On the owner's computer ----

def build(folder, owner, rehearse=False):
    """Write kernel.py and its metadata. The bundle has 80 practice tasks and the warm-up prompts, and no final task."""
    import ast
    from e10_data import HERE, SOURCES as BASE, check
    from sql_data import build_set
    from sql_probe import SOURCES
    from sql_score import task_hash
    warm, prompts = build_set("warmup", SEED)
    tasks, messages = build_set("online", SEED)
    warm, tasks = warm[:WARMUP * 16], tasks[:BATCHES * SIZE]
    key = f"online:{SEED}"
    files = {f"{n}.py": (HERE / f"{n}.py").read_text(encoding="utf-8")
             for n in (*BASE, *SOURCES, "sql_update", "sql_shared", "e13_kernel", "shared_check")}
    files.update({n: (HERE / n).read_text(encoding="utf-8") for n in ("sql_probe.json", "e10_requirements.txt")})
    files["tasks.json"] = json.dumps(dict(sets={key: tasks}, messages={t["id"]: messages[t["id"]] for t in tasks}), sort_keys=True)
    files["sql_tasks.json"] = json.dumps(dict(sets={key: dict(sha256=task_hash(tasks))}))
    files["warmup.json"] = json.dumps([[prompts[t["id"]], t["sql"]] for t in warm])
    if rehearse:
        source = (HERE.parent / "tests/test_e12.py").read_text(encoding="utf-8")
        tiny = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "tiny_model")
        files["tiny.py"] = ("import json, sys\nfrom pathlib import Path\nimport torch\nimport e10_data\n\n\n"
                            + ast.get_source_segment(source, tiny) + "\n\n\ntiny_model(Path(sys.argv[1]))\n")
    check(not {"sql_tasks.py", "sql_structures.py", "sql_mutations.py"} & set(files), "The task generator must stay out")
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_LZMA) as z:
        for name, text in files.items():
            z.writestr(name, text.replace("\r\n", "\n"))
    packed = memory.getvalue()
    script = KERNEL.replace("@BUNDLE@", base64.b85encode(packed).decode()).replace("@DIGEST@", hashlib.sha256(packed).hexdigest())
    check(len(script) < 800_000, "The script is too large for Kaggle")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    if not rehearse:                                   # A rehearsal must not be possible to push.
        slug = "llm-lab-shared-prompt-check"
        (folder / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script", is_private=True,
            enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[],
            kernel_sources=[], model_sources=[]), indent=1))
    print(f"{len(script) / 1000:.0f} KB")


# ---- In the kernel, without torch ----

def session(tmp, began):
    """Install, run one worker per T4, stop them in time and write the verdict."""
    rehearse = (tmp / "tiny.py").exists()
    out = Path(os.environ["SHARED_OUT"]) if rehearse else OUT
    budget = float(os.environ.get("SHARED_BUDGET", BUDGET)) if rehearse else BUDGET
    stop, workers = began + budget - min(RESERVE, budget / 10), []
    failure = []
    env = dict(os.environ, PYTHONPATH=str(tmp), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1",
               TOKENIZERS_PARALLELISM="false", TRANSFORMERS_VERBOSITY="error")
    try:
        if rehearse:
            python = sys.executable
            subprocess.run([python, tmp / "tiny.py", tmp / "tiny"], cwd=tmp, env=env, check=True)
            (tmp / "tiny/.models/Qwen3.5-0.8B").rename(tmp / "model")
        else:
            import e13_kernel
            python = e13_kernel.install(tmp, dict(hard=stop - began), began)
        print("SETUP", round(time.time() - began), "s", flush=True)
        for gpu, arm in enumerate(ARMS):
            workers.append(subprocess.Popen([python, "-u", tmp / "shared_check.py", "work", arm, str(out), str(stop)], cwd=tmp,
                                            env=dict(env, CUDA_VISIBLE_DEVICES="-1" if rehearse else str(gpu))))
        while time.time() < stop and any(w.poll() is None for w in workers):
            # Without one arm nothing can pass. Save the quota, except after a memory error: then the other arm still counts.
            if any(w.poll() not in (None, 0, MEMORY) for w in workers):
                break
            time.sleep(1)
    except Exception as error:                         # Before any training, so the text cannot tell a result.
        failure = [dict(kind="error", doing="installation or start", type=type(error).__name__, message=str(error)[-1000:])]
        raise
    finally:
        for w in workers:
            if w.poll() is None:
                w.kill()
            w.wait()
        events = [e for arm in ARMS for e in load(out / f"events-{arm}.jsonl")]
        result = dict(verdict(events), seconds=round(time.time() - began), exit_codes=[w.returncode for w in workers])
        result["errors"] += failure
        (out / "result.json").write_text(json.dumps(result, indent=1))
        print("RESULT", json.dumps(result), flush=True)


def load(path):
    """Complete lines only. A worker can be stopped while it writes."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1]]


def verdict(events):
    """`update` is step 1 of the report and `sampling` step 2. Every expected event must be there exactly once."""
    def pick(kind, **match):
        found = [e for e in events if e["kind"] == kind and all(e[k] == v for k, v in match.items())]
        return found[0] if len(found) == 1 else None

    def number(x):
        return type(x) in (int, float) and math.isfinite(x) and x >= 0

    def judge(points):
        """points: name -> (numbers, limit, passes) and which number to show. One broken limit decides, whatever is missing."""
        points = {n: (list(values), *rest) for n, (values, *rest) in points.items()}
        known = {n: [v for v in p[0] if number(v)] for n, p in points.items()}
        missing = [n for n, p in points.items() if not p[0] or len(known[n]) < len(p[0])]
        broken = [n for n, p in points.items() if not all(map(p[2], known[n]))]
        return dict(state="failed" if broken else "incomplete" if missing else "passed", missing=missing, broken=broken,
                    values={n: (p[3] if len(p) > 3 else max)(known[n], default=None) for n, p in points.items()},
                    limits={n: p[1] for n, p in points.items()})

    def largest(values):
        values = list(values)
        return max(values) if values and all(map(number, values)) else None

    def total(values):
        values = list(values)
        return sum(values) if values and all(map(number, values)) else None

    def field(event, *keys):
        for key in keys:
            event = event.get(key) if isinstance(event, dict) else None
        return event
    cards = [e["memory"] for e in events if e["kind"] == "start"]
    card = min(cards) if cards and all(map(number, cards)) else None

    def free(event, *keys):
        """GiB left on the card. Nothing is left after a memory error."""
        peak = 2 ** 60 if field(event, "memory_error") else field(event, *keys)
        return max(card - peak, 0) / 2 ** 30 if number(card) and number(peak) else None
    update, seconds, distances, left = {}, {}, {}, []
    for arm in ARMS:
        gradients = [pick("gradient", arm=arm, number=n) for n in range(GRADIENTS)]
        steps = [pick("step", arm=arm, step=n) for n in range(1, MATCHED + 1)]
        update[f"gradient, {arm}"] = [field(g, "difference", k) for g in gradients for k in ("clipped", "before clipping")], \
            GRADIENT, lambda v: v <= GRADIENT
        distances[arm] = field(steps[-1], "distance")
        moved, noise = (field(steps[-1], "distance", m) for m in ("fast", "old8"))
        judged = all(steps) and number(noise) and noise <= NOISE
        limit = min(STEPS[1], max(STEPS[0], 2 * noise)) if judged else None
        update[f"steps, {arm}"] = [moved if judged else None], limit, lambda v, limit=limit: v <= limit
        left += [free(e, "peak", "fast") for e in gradients + steps] + [free(pick("worst", arm=arm), "peak")]
        for m in METHODS:
            seconds[f"{m}, {arm}"] = total(field(e, "seconds", m) for e in steps)
    update["free GiB"] = left, FREE_GIB, lambda v: v >= FREE_GIB, min
    batches = [pick("sampling", batch=n) for n in range(BATCHES)]
    old, new = (total(field(b, "seconds", m) for b in batches) for m in ("old", "new"))
    found = [[field(b, k) for k in ("tokens", "compared", "diverged")] for b in batches]
    complete = [f for f in found if all(map(number, f))]
    gap = [None] * (len(complete) < BATCHES)
    tokens, compared, flips = (sum(f[k] for f in complete) for k in range(3))
    share = compared / tokens if tokens else 0
    sampling = {"log-probability": ([field(b, "difference") for b in batches], LOGPROB, lambda v: v <= LOGPROB),
                "first differences": ([flips / max(compared + flips, 1)] + gap, FLIPS, lambda v: v <= FLIPS or flips <= 1),
                "time": ([new / old if number(old) and number(new) and old else None], SAMPLING, lambda v: v <= SAMPLING),
                # Missing evidence, not a broken limit. The differences themselves are judged above.
                "compared": ([share if share >= COMPARED else None] + gap, COMPARED, lambda v: True),
                "cap peak": ([field(pick("cap", arm=a), "peak") for a in ARMS], None, lambda v: True)}
    result = dict(update=judge(update), sampling=judge(sampling))
    out_of_memory = {e["doing"] for e in events if e["kind"] == "error" and e["type"] == "OutOfMemoryError"}
    for part, name in (("update", "fast"), ("sampling", "new")):
        if name in out_of_memory:
            result[part].update(state="failed", broken=result[part]["broken"] + ["memory error"])
    diverged = total(field(b, "diverged") for b in batches)
    return dict(result, step_distances=distances, step_seconds=seconds, sampling_seconds=dict(old=old, new=new), diverged_answers=diverged,
                sampling_peak={m: largest(field(b, "peak", m) for b in batches) for m in ("old", "new")},
                errors=[e for e in events if e["kind"] in ("error", "skipped")])


# ---- One arm on one T4 ----

def relative(value, reference):
    size = reference.norm()
    return ((value - reference).norm() / size).item() if size > 0 else None


def record(work, other=()):
    """Run `work`. Also return for every generated position the drawn tokens and their log-probabilities, one per row, and
    the log-probabilities of the tokens that the `other` run drew there."""
    import torch
    from unittest.mock import patch
    rows, draw = [], torch.multinomial

    def multinomial(probs, **options):
        tokens = draw(probs, **options)
        asked = [tokens, other[len(rows)][0]] if len(rows) < len(other) else [tokens]
        # A probability of 0 must give a large difference, not an infinite one, which would count as missing.
        rows.append([tokens] + [probs.gather(1, t).clamp(min=1e-30).log().squeeze(1) for t in asked])
        return tokens
    with patch.object(torch, "multinomial", multinomial):
        return work(), rows


def compare_samples(first, second):
    """`second` was recorded with the rows of `first`. See the rule for the samples at the top."""
    import torch
    (_, a), (_, b) = first[0], second[0]
    drawn = torch.stack([row[1] for row in first[1]]).cpu()
    again = torch.stack([row[2] for row in second[1] if len(row) > 2]).cpu()
    difference = compared = tokens = diverged = 0
    for i, ((x, flags), (y, other)) in enumerate(zip(a, b, strict=True)):
        x, y = x[flags.index(1):], y[other.index(1):]
        same = next((k for k, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        diverged += x != y
        tokens, compared = tokens + len(x), compared + same
        until = min(same + (x != y), len(drawn), len(again))
        difference = max(difference, (drawn[:until, i] - again[:until, i]).abs().max().item())
    return dict(difference=difference, compared=compared, tokens=tokens, diverged=diverged)


def largest_pass(shortest, longest, group, cap, limit):
    """(prompt tokens, answers, tokens per answer) of the pass that needs the most memory within `limit` tokens.

    It is not simply a full one. The linear attention pads the prompt and every answer to blocks of 64 tokens, so five answers
    of 74 tokens need more than eight of 46. The weights are MiB in float32, fitted to pass_memory.py. They only choose the shape.
    """
    def padded(n):
        return math.ceil(n / 64) * 64

    def need(shape):
        prompt, answers, width = shape                 # The last token of an answer is only a label.
        return 6.4 * prompt + 1.5 * padded(prompt) + answers * (5.5 * (width - 1) + 2 * padded(width - 1) + 2.8 * width + 9.6)
    return max(((p, n, min(cap, (limit - p) // n)) for p in range(shortest, min(longest, limit - 1) + 1)
                for n in range(1, min(group, limit - p) + 1)), key=need)


def largest_batch(prompts, groups, group, cap, limit):
    """`groups` groups of `group` answers. Most contain the pass that needs the most memory. The last quarter has the longest
    prompts with every answer at the cap, the longest samples there are."""
    longest = sorted(prompts, key=len, reverse=True)[:groups]
    size, _, width = largest_pass(len(min(prompts, key=len)), len(longest[0]), group, cap, limit)
    full = max(1, groups // 4)
    # The end of a prompt has the question, so cut prompts still differ.
    rows = [(p, cap) for p in longest[:full]] + [(p[-size:], width) for p in longest[full:]]
    return [(p + (p * n)[:n], [0] * len(p) + [1] * n) for p, n in rows[::-1] for _ in range(group)]


def survive(measured, run):
    """Seconds and peak of a run that may need more memory than the card has. That is a result, and the worker goes on."""
    import torch
    try:
        _, seconds, peak = measured("worst", run)
        return dict(seconds=seconds, peak=peak, memory_error=False)
    except torch.OutOfMemoryError:
        return dict(seconds=None, peak=None, memory_error=True)


def work(arm, out, stop):
    import gc
    from unittest.mock import patch
    import torch
    import e12_train
    from e10_data import check, checksum
    import sql_data
    import sql_probe
    import sql_shared
    import sql_train
    import sql_update
    here, rehearse, doing = Path(__file__).resolve().parent, Path(__file__).with_name("tiny.py").exists(), "setup"
    cuda = torch.cuda.is_available() and not rehearse
    size, group, cap, micro, limit = SIZE, GROUP, CAP, MICRO, sql_shared.UPDATE["max_tokens"]
    if rehearse:                                       # The CPU stands in for the T4. One token per character.
        move = torch.nn.Module.to
        torch.set_num_threads(1)
        torch.Tensor.cuda = lambda t, *a, **k: t
        torch.nn.Module.to = lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k)
        size, group, cap, micro, limit = 2, 4, 12, 8, 6000

    def note(**event):
        with (out / f"events-{arm}.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(dict(event, at=round(time.time()))), file=f)

    def measured(name, run):
        """The result, its seconds and its highest allocation."""
        nonlocal doing
        doing = name
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        began = time.perf_counter()
        value = run()
        if cuda:
            torch.cuda.synchronize()
        return value, round(time.perf_counter() - began, 3), sql_train.peak()["peak"]

    def policy():
        """A new LoRA after the warm-up on demonstrations, and its frozen copy as the reference, as in a real run."""
        tok, model, _, params = sql_train.load_policy(here / "model", None, "float32")
        check(all(p.dtype == torch.float32 for p in model.parameters()), "Expected float32")
        opt, rows = torch.optim.AdamW(params, lr=LR, weight_decay=0.), []
        for messages, sql in json.loads((here / "warmup.json").read_text(encoding="utf-8")):
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompt, answer = tok.encode(text, add_special_tokens=False), tok.encode(sql, add_special_tokens=False) + [tok.eos_token_id]
            rows.append((prompt + answer, [0] * len(prompt) + [1] * len(answer)))
        for at in range(0, 32 if rehearse else len(rows), 16):
            e12_train.trace_update(model, opt, params, rows[at:at + 16], tok.pad_token_id, 16)
        opt.zero_grad(set_to_none=True)
        model.add_adapter("reference", model.peft_config["default"])
        weights = dict(model.named_parameters())
        with torch.no_grad():
            for name, p in weights.items():
                if ".default." in name:
                    weights[name.replace(".default.", ".reference.")].copy_(p)
        model.set_adapter("default")
        return tok, model.to("cuda"), params

    def samples(number):
        """One task batch with both samplers and the same random numbers. The old answers are kept for the updates."""
        batch, found, seconds, peaks, rows = tasks[number * SIZE:][:size], {}, {}, {}, ()
        order = ("old", "new") if number // 2 % 2 else ("new", "old")
        for name in order:
            draw = sql_train.sample if name == "old" else sql_shared.sample
            torch.manual_seed(sql_train.step_seed(SEED, number + 1))
            found[name], seconds[name], peaks[name] = measured(name, lambda: record(
                lambda: draw(model, tok, batch, group=group, cap=cap, temperature=e12_train.TEMP), rows))
            rows = found[name][1]
        note(kind="sampling", batch=number, seconds=seconds, peak=peaks, **compare_samples(*(found[n] for n in order)))
        answers, sequences = found["old"][0]
        rewards = [[a["score"] for a in r["samples"]] for r in sql_data.grade(batch, answers, group)]
        if rehearse:                                   # A random model is never right.
            rewards = [[1, 0, 0, 1], [0, 1, 0, 0]]
        path = here / f"samples-{number}.json"
        path.with_suffix(".tmp").write_text(json.dumps([sequences, rewards]))
        path.with_suffix(".tmp").replace(path)         # Complete, or not there.

    def update(opt, method, sequences, weights):
        torch.manual_seed(SEED)                        # Nothing here draws random numbers. This makes sure of it.
        if method == "fast":
            return sql_update.online_update(model, opt, params, sequences, weights, tok.pad_token_id, diagnosed=False, max_tokens=limit)
        return e12_train.grpo_update(model, opt, params, sequences, weights, tok.pad_token_id, micro if method == "old" else micro // 2)

    def assign(values):
        with torch.no_grad():
            for p, v in zip(params, values, strict=True):
                p.copy_(v)

    def worst():
        """The fast update at its largest: every answer has a weight. As update 1 of a run, it also computes KL and entropy."""
        extra = [sql_train.prompt_ids(tok, t) for t in tasks] + [tok.encode(tok.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
            for m, _ in json.loads((here / "warmup.json").read_text(encoding="utf-8"))]
        sequences = largest_batch(extra, size, group, cap, limit)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
        for p in params:                               # A step without gradient changes no weight. It allocates the state of
            p.grad = torch.zeros_like(p)               # AdamW, which every update but the first of a run has.
        opt.step()
        found = survive(measured, lambda: sql_update.online_update(
            model, opt, params, sequences, torch.ones(len(sequences)), tok.pad_token_id, diagnosed=True, max_tokens=limit))
        note(kind="worst", arm=arm, reserved=sql_train.peak()["reserved"], **found)
        opt.zero_grad(set_to_none=True)
        model.set_adapter("default")                   # A memory error can leave the reference active.

    def flat(values):
        return torch.cat([v.detach().cpu().double().flatten() for v in values])

    def gradients(data):
        """The first three batches that give both arms a gradient. This looks at no result of the comparison."""
        usable = [d for d in data if all(sql_train.weights(d[1], a).any() for a in ARMS)][:GRADIENTS]
        slowest = dict.fromkeys(("old", "fast"), 0)
        for number, (sequences, rewards) in enumerate(usable):
            found, seconds, peaks = {}, {}, {}
            for method in slowest:
                assign(origin)
                opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
                stats, seconds[method], peaks[method] = measured(method, lambda: update(
                    opt, method, sequences, sql_train.weights(rewards, arm).flatten()))
                clipped = flat(torch.zeros_like(p) if p.grad is None else p.grad for p in params)
                found[method] = clipped, clipped * max(1., stats["grad_norm"] + 1e-6)
                slowest[method] = max(slowest[method], seconds[method])
                opt.zero_grad(set_to_none=True)
            note(kind="gradient", arm=arm, number=number, seconds=seconds, peak=peaks, difference={
                k: relative(found["fast"][i], found["old"][i]) for i, k in enumerate(("clipped", "before clipping"))})
        return slowest

    def steps(data):
        """Eight steps of each method from one start. What is not in use waits in main memory."""
        held = {m: [p.clone() for p in origin] for m in METHODS}
        opts = {m: torch.optim.AdamW(params, lr=LR, weight_decay=0.) for m in METHODS}

        def place(opt, device):
            for state in opt.state.values():           # AdamW keeps its step counter on the CPU.
                state.update({k: v.to(device) for k, v in state.items() if k != "step"})
        for step, (sequences, rewards) in enumerate(data[:MATCHED], 1):
            moved, seconds, peaks = {}, {}, {}
            for method, opt in opts.items():
                assign(held[method])
                place(opt, params[0].device)
                _, seconds[method], peaks[method] = measured(method, lambda: update(
                    opt, method, sequences, sql_train.weights(rewards, arm).flatten()))
                place(opt, "cpu")
                opt.zero_grad(set_to_none=True)
                held[method] = [p.detach().cpu().clone() for p in params]
                moved[method] = flat(held[method]) - flat(origin)
            note(kind="step", arm=arm, step=step, seconds=seconds, peak=peaks,
                 distance={m: relative(moved[m], moved["old"]) for m in METHODS[1:]})

    try:
        if not rehearse:
            check(cuda and torch.cuda.get_device_name() == "Tesla T4", "Expected a T4")
            sql_probe.verify_model(here / "model", "2b")
        note(kind="start", arm=arm, memory=torch.cuda.get_device_properties(0).total_memory if cuda else 2 ** 34)
        tasks = sql_data.tasks_from(here / "tasks.json", "online", checksum(here / "tasks.json"))
        (tok, model, params), seconds, peak = measured("warmup", policy)
        note(kind="warmup", arm=arm, seconds=seconds, peak=peak)
        for number in range(ARMS.index(arm), BATCHES, len(ARMS)):
            samples(number)
        prompt = max((sql_train.prompt_ids(tok, t) for t in tasks), key=len)
        _, seconds, peak = measured("new", lambda: sql_train.sample_to_cap(
            sql_shared.SharedPrompt(model, group), tok, [prompt] * (size * group), cap, e12_train.TEMP))
        note(kind="cap", arm=arm, seconds=seconds, peak=peak)
        origin = [p.detach().cpu().clone() for p in params]
        worst()                                        # Needs no answers, so it runs even if the other arm has stopped.
        doing, paths = "waiting", [here / f"samples-{n}.json" for n in range(BATCHES)]
        others = [out / f"events-{a}.jsonl" for a in ARMS if a != arm]
        while not all(p.exists() for p in paths):      # The session stops both workers if one fails, but not for lack of memory.
            stopped = any(e["kind"] == "error" for p in others for e in load(p))
            if stopped and not all(p.exists() for p in paths):
                note(kind="skipped", part="update", reason="the other arm stopped before its answers were complete")
                return
            time.sleep(1)
        data = [(s, torch.tensor(r, dtype=torch.float)) for s, r in (json.loads(p.read_text()) for p in paths)]
        slowest = gradients(data)                      # Puts the weights back first.
        needed = MATCHED * (2.1 * slowest["old"] + slowest["fast"]) * 1.1 + 60 * (not rehearse)
        if time.time() + needed > stop:
            note(kind="skipped", part="steps", needed=round(needed), left=round(stop - time.time()))
        else:
            steps(data)
    except BaseException as error:
        note(kind="error", arm=arm, doing=doing, type=type(error).__name__, **sql_train.peak())
        if isinstance(error, torch.OutOfMemoryError):
            traceback.print_exc()
            raise SystemExit(MEMORY)
        raise


def rehearse(folder):
    folder = Path(folder).resolve()
    build(folder, "nobody", rehearse=True)
    subprocess.run([sys.executable, folder / "kernel.py"], cwd=folder, env=dict(os.environ, SHARED_OUT=str(folder)), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "rehearse"):
        commands.add_parser(name).add_argument("folder", type=Path)
    commands.choices["build"].add_argument("--owner", required=True)
    worker = commands.add_parser("work")
    worker.add_argument("arm", choices=ARMS)
    worker.add_argument("out", type=Path)
    worker.add_argument("stop", type=float)
    args = parser.parse_args()
    if args.command == "build":
        build(args.folder, args.owner)
    elif args.command == "rehearse":
        rehearse(args.folder)
    else:
        work(args.arm, args.out, args.stop)
