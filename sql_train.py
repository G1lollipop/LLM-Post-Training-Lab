"""Training and sampling for the SQL experiment: supervised warm-up, then one online loop for both arms.

The arms `grpo` and `positive` differ only in weights(). The optimiser step is the E12 one, unchanged.
"""
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from e10_data import check, checksum, environment, freeze, order_hash, read
from e10_train import prune, seed_everything
from e12_rollout import _generate, load_adapter
from e12_train import grpo_update, trace_update
from evaluate_gsm8k import _atomic_json, _atomic_jsonl
from night_worker import restore, save_state
from sql_data import grade, guard, messages
from sql_score import task_hash
from train_grpo import TEMP, advantages

ARMS = ("grpo", "positive")


def weights(rewards, arm):
    """One weight per sampled answer. `rewards` is a questions x samples matrix of 0 and 1.

    grpo:     centred and scaled within the question. Zero for a question with only right or only wrong answers.
    positive: correct answers share a total equal to the number of samples, wrong answers get 0. The loss is then the
              temperature-scaled negative log-likelihood, averaged over the tokens of each answer, then over the correct
              answers of a question. A question without a correct answer contributes zero.
    """
    if arm == "grpo":
        return advantages(rewards)
    check(arm == "positive", f"Unknown arm {arm}")
    return rewards * rewards.shape[1] / rewards.sum(1, keepdim=True).clamp(min=1)


def prompt_ids(tok, task):
    text = tok.apply_chat_template(messages(task), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def demonstration(tok, task):
    """(tokens, trainable flags) for the correct query. Only the query and the end token are trainable."""
    prompt, answer = prompt_ids(tok, task), tok.encode(task["sql"], add_special_tokens=False) + [tok.eos_token_id]
    return prompt + answer, [0] * len(prompt) + [1] * len(answer)


@torch.no_grad()
def sample(model, tok, tasks, *, group, cap, temperature):
    """`group` answers per task, in order. Returns unscored answers and training sequences."""
    model.eval()
    prompts = [p for t in tasks for p in [prompt_ids(tok, t)] * group]
    answers, sequences = [], []
    for prompt, (tokens, ended) in zip(prompts, _generate(model, tok, prompts, cap, temperature), strict=True):
        answers.append(dict(text=tok.decode(tokens, skip_special_tokens=True), ended=ended, tokens=len(tokens)))
        sequences.append((prompt + tokens, [0] * len(prompt) + [1] * len(tokens)))
    return answers, sequences


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    tok.padding_side = "left"
    return tok


def load_base(path):
    from transformers import AutoModelForCausalLM
    return load_tokenizer(path), AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, local_files_only=True,
                                                     use_kernels=False, attn_implementation="sdpa")


def load_policy(path, start):
    """A trainable policy: a new LoRA if start is None, otherwise that adapter plus a frozen copy called `reference`."""
    from peft import LoraConfig, PeftModel, get_peft_model
    tok, base = load_base(path)
    if start:
        check(read(Path(start) / "progress.json")["adapter_sha256"] == checksum(Path(start) / "adapter_model.safetensors"),
              "Adapter checksum mismatch")
        model = PeftModel.from_pretrained(base, str(start), is_trainable=True, local_files_only=True)
        model.load_adapter(str(start), adapter_name="reference", is_trainable=False, local_files_only=True)
        model.set_adapter("default")
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear",
                                                lora_dropout=0.0))
    model.to("cuda")
    model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    check(all(".default." in n and "lora_" in n for n in names), "Unexpected trainable parameters")
    return tok, model, names, params


def longest(tok, tasks, count, *, with_query=False):
    """The tasks with the most tokens in the templated prompt, or in prompt plus correct query for the warm-up."""
    def tokens(task):
        return len(demonstration(tok, task)[0] if with_query else prompt_ids(tok, task))
    return sorted(tasks, key=lambda t: (-tokens(t), t["id"]))[:count]


def step_seed(seed, step):
    return seed * 100_000 + step


def distance(params, other):
    return sum((p.detach() - o).float().pow(2).sum() for p, o in zip(params, other)).sqrt().item()


def peak():
    cuda = torch.cuda.is_available()
    return dict(peak=torch.cuda.max_memory_allocated() if cuda else 0, reserved=torch.cuda.max_memory_reserved() if cuda else 0)


def update_settings(phase, recipe):
    """How this phase computes an update, as recorded in settings.json. A resumed run must have the same settings.

    recipe["update"] is optional. Without it the online arms use the old update. The only other choice is the method
    `shared_prompt` of sql_update, with exactly the keys of sql_update.PROPOSED. It has no micro-batches.
    """
    if phase == "warmup" or "update" not in recipe:
        return dict(method="trace_update" if phase == "warmup" else "grpo_update", dtype="bfloat16", micro=recipe["micro"])
    update = recipe["update"]
    check(set(update) == {"method", "dtype", "max_tokens", "diagnosed"} and update["method"] == "shared_prompt", "Unknown update method")
    check("micro" not in recipe, "shared_prompt does not use micro. Remove it from the recipe")
    check(update["dtype"] in ("bfloat16", "float32") and type(update["max_tokens"]) is int and update["max_tokens"] > 0,
          "Invalid number format or token limit")
    steps = update["diagnosed"]
    check(steps == sorted(set(steps)) and steps[:1] == [1] and all(type(s) is int for s in steps),
          "Diagnosed updates must be sorted and include update 1")
    return update


def train(folder, phase, model_path, seed, tasks, recipe, start=None, *, keep_finite=False):
    """Run `warmup`, `grpo` or `positive`. Repeating the call resumes after the last finished update.

    Every update has its own random seed. So both arms sample with the same random numbers at each update, although
    their answers differ once the weights do. Only update 1 is a comparison on identical samples.

    With the method `shared_prompt`, `kl` and `entropy` are None except at the diagnosed updates. See update_settings.
    """
    folder, online = Path(folder), phase in ARMS
    check(online or phase == "warmup", f"Unknown phase {phase}")
    check(online == (start is not None), "The online arms, and only they, need a warm-up adapter")
    guard(tasks, "online" if online else "warmup")
    size, last = recipe["batch"], recipe["updates"]
    check(last * size <= len(tasks), "Not enough tasks")
    check(not online or recipe["temperature"] == TEMP, "The loss uses the sampling temperature")
    update = update_settings(phase, recipe)
    fast = update["method"] == "shared_prompt"
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(phase=phase, seed=seed, recipe=recipe, update=update, order_sha256=order_hash([t["id"] for t in tasks[:last * size]]),
                  model_sha256=checksum(Path(model_path) / "config.json"),
                  start_sha256=checksum(Path(start) / "adapter_model.safetensors") if start else None)
    freeze(folder / "settings.json", config)
    freeze(folder / "environment.json", environment())
    if (folder / "adapter/progress.json").exists():
        progress = read(folder / "adapter/progress.json")
        check(progress["settings"] == config and progress["adapter_sha256"] ==
              checksum(folder / "adapter/adapter_model.safetensors"), "Changed training result")
        return
    seed_everything(seed)
    tok, model, names, params = load_policy(model_path, start)
    check(str(model.get_base_model().dtype) == "torch." + update["dtype"], "The model was not loaded in the number format of the settings")
    if fast:                                       # Now, and not in the middle of a run.
        check(max(len(prompt_ids(tok, t)) for t in tasks[:last * size]) + recipe["cap"] <= update["max_tokens"],
              "The longest prompt with a full answer is longer than max_tokens")
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.)
    origin = [p.detach().clone() for p in params]
    state, states = dict(config, names=names), sorted(folder.glob("state-*.pt"))
    if keep_finite and states:
        check(checksum(states[-1]) == read(states[-1].with_suffix(".sha256")), "Changed optimizer checkpoint")
    steps = restore(states[-1], state, params, opt) if states else []
    divergence = folder / "nonfinite.json"
    while len(steps) < last and not divergence.exists():
        done = len(steps)
        seed_everything(step_seed(seed, done + 1))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        batch, before = tasks[done * size:(done + 1) * size], [p.detach().clone() for p in params]
        if online:
            group = recipe["group"]
            answers, sequences = sample(model, tok, batch, group=group, cap=recipe["cap"], temperature=recipe["temperature"])
            if keep_finite and done == 0:
                freeze(folder / "first_tokens.json", dict(sha256=task_hash(sequences)))
            sampled = time.perf_counter()
            records = grade(batch, answers, group)
            scored = time.perf_counter()
            path = folder / f"rollout-{done + 1:03}.jsonl"
            _atomic_jsonl(path, records)
            rewards = torch.tensor([[a["score"] for a in r["samples"]] for r in records], dtype=torch.float)
            w, right = weights(rewards, phase), rewards.sum(1)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            training = time.perf_counter()
            try:
                if fast:
                    from sql_update import online_update
                    stats = online_update(model, opt, params, sequences, w.flatten(), tok.pad_token_id,
                                          diagnosed=done + 1 in update["diagnosed"], max_tokens=update["max_tokens"])
                else:
                    stats = grpo_update(model, opt, params, sequences, w.flatten(), tok.pad_token_id, recipe["micro"])
                check(all(math.isfinite(x) for x in stats.values() if x is not None), "Nonfinite loss")
            except (ValueError, RuntimeError) as error:
                if not keep_finite or (str(error) not in ("Nonfinite loss", "Nonfinite weights")
                                       and "is non-finite" not in str(error)):
                    raise
                # The optimizer may already have stepped. Export exactly the previous finite policy.
                with torch.no_grad():
                    for param, saved in zip(params, before, strict=True):
                        param.copy_(saved)
                freeze(divergence, dict(step=done + 1, sha256=checksum(path)))
                break
            check(done or abs(stats["kl"]) <= 1e-5, "Initial KL mismatch")
            stats.update(weight_positive=w.clamp(min=0).sum().item(), weight_negative=w.clamp(max=0).sum().item(),
                         mixed=int(((right > 0) & (right < group)).sum()), all_correct=int((right == group).sum()),
                         all_wrong=int((right == 0).sum()), reward=rewards.mean().item(),
                         capped=sum(a["status"] == "capped" for a in answers), sample_s=sampled - began,
                         score_s=scored - sampled, train_s=time.perf_counter() - training, sha256=checksum(path))
        else:
            stats = trace_update(model, opt, params, [demonstration(tok, t) for t in batch], tok.pad_token_id, recipe["micro"])
        # The gradient norm is before clipping at 1. step_norm is what the optimiser really changed.
        stats.update(step=done + 1, clipped=stats["grad_norm"] > 1, step_norm=distance(params, before),
                     moved=distance(params, origin), seconds=time.perf_counter() - began, **peak())
        steps.append(stats)
        target = folder / f"state-{done + 1:03}.pt"
        if keep_finite:
            # Publish the digest before the checkpoint becomes eligible for restore.
            staging = target.with_suffix(".pending")
            save_state(staging, state, steps, params, opt)
            _atomic_json(target.with_suffix(".sha256"), checksum(staging))
            staging.replace(target)
        else:
            save_state(target, state, steps, params, opt)
        prune(folder, done + 1, ())
        print(json.dumps({k: stats[k] for k in ("step", "seconds", "tokens", "reserved")}), flush=True)
    # Only here, from the restored steps too. So a crash after the last saved state cannot lose an update.
    _atomic_json(folder / "metrics.json", dict(steps=steps))
    adapter = folder / "adapter"
    model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
    _atomic_json(adapter / "progress.json", dict(settings=config, updates=len(steps),
                 adapter_sha256=checksum(adapter / "adapter_model.safetensors")))


def evaluate(folder, model_path, adapter, tasks, recipe, seed):
    """Greedy and `group` sampled answers per development task, resumable by batch. Returns the records of both."""
    guard(tasks, "dev_new", "dev_seen")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / "settings.json", dict(recipe=recipe, seed=seed, order_sha256=order_hash([t["id"] for t in tasks]),
                                          adapter_sha256=checksum(Path(adapter) / "adapter_model.safetensors")))
    freeze(folder / "environment.json", environment())
    model, result = None, dict(greedy=[], sampled=[])
    for mode, group, temperature in (("greedy", 1, None), ("sampled", recipe["group"], recipe["temperature"])):
        size = recipe["sequences"] // group
        for number, at in enumerate(range(0, len(tasks), size), 1):
            path, batch = folder / f"{mode}-{number:03}.json", tasks[at:at + size]
            if not path.exists():
                if model is None:
                    tok, model = load_base(model_path)
                    model = load_adapter(model, adapter).to("cuda")
                seed_everything(step_seed(seed, number))
                began = time.perf_counter()
                answers, _ = sample(model, tok, batch, group=group, cap=recipe["cap"], temperature=temperature)
                records = grade(batch, answers, group, hidden=True)
                _atomic_json(path, dict(seconds=time.perf_counter() - began, records=records))
            result[mode] += read(path)["records"]
    return result


@torch.no_grad()
def sample_to_cap(model, tok, prompts, cap, temperature):
    """Sample with an end token that does not exist, so every answer reaches the cap. Returns the answer lengths."""
    model.eval()
    never = SimpleNamespace(pad_token_id=tok.pad_token_id, eos_token_id=2 ** 31 - 1)
    return [len(tokens) for tokens, _ in _generate(model, never, prompts, cap, temperature)]


def stress(model_path, start, task, recipe, seed):
    """Peak memory of sampling and of one update, when every sequence has the longest prompt and an answer at the token cap."""
    seed_everything(seed)
    tok, model, _, params = load_policy(model_path, start)
    prompt, count = prompt_ids(tok, task), recipe["batch"] * recipe["group"]
    answer = (prompt * recipe["cap"])[:recipe["cap"]]
    sequences = [(prompt + answer, [0] * len(prompt) + [1] * len(answer))] * count

    def measure(work):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        work()
        return dict(peak(), seconds=time.perf_counter() - began)

    def sampling():
        lengths = sample_to_cap(model, tok, [prompt] * count, recipe["cap"], recipe["temperature"])
        check(lengths == [recipe["cap"]] * count, "The stress sampling stopped early")
    parts = dict(sampling=measure(sampling), update=measure(lambda: grpo_update(
        model, torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.), params, sequences,
        torch.tensor([1., -1.] * (count // 2)), tok.pad_token_id, recipe["micro"])))
    return dict(parts, reserved=max(p["reserved"] for p in parts.values()), prompt_tokens=len(prompt), sequences=count)
