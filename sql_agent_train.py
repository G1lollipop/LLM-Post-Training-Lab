"""Rollout and training for the multi-turn SQL environment, on one GPU or on the CPU with a tiny model.

Phases of train(): `traces` starts a new LoRA on supervised traces. `grpo` and `more` continue from such an adapter on the RL
questions: `grpo` learns from its own episodes, `more` is the control with as many further supervised updates.
"""
import gc
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.checkpoint import checkpoint

from e10_data import check, checksum, environment, freeze, order_hash, read
from e10_train import prune, seed_everything
from e12_train import collate, finish
from evaluate_gsm8k import _atomic_json, _atomic_jsonl
from night_worker import restore, save_state
import sql_agent
from sql_agent import MAX_NEW, STOPS, Episode, encode, observation_text, prompt_ids, summary, trace
from sql_train import distance, load_policy, pause_point, peak, step_seed
from train_grpo import TEMP, advantages, surrogate
from train_gsm8k import completion_loss

REPLAY_ROUNDING = 1e-6 # A distance of all weights together that never matters. A usual update is thousands of times longer.
INPUT_TOKENS = 24_000  # Padded input tokens in one generate(). On a T4 this many reserve 12.1 GiB. The check failed near 37,000.
SQUARED_TOKENS = 30_000_000            # Sequences x width x width in one generate(). Without any padding, float32 attention on a T4 makes
                       # two tables of 8 heads x width x width x 4 bytes for each sequence: 1.8 GiB at this limit. 8 x 3,000 needed 4.3.
PASS_TOKENS = 3_072    # Padded tokens in one training pass. A longer sequence gets a pass of its own.


# ---- Rollout ----

@torch.no_grad()
def generate(model, tok, contexts, limit, temperature):
    """Continue token contexts. Returns (tokens with the end token, ended) for each.

    Too many tokens for the memory are continued in parts, similar lengths together. Greedy texts stay the same, apart from rounding.
    Samples have the same distribution, but use other random numbers than one large batch would.
    """
    parts = list(passes([(c,) for c in contexts], range(len(contexts)), INPUT_TOKENS, max_squares=SQUARED_TOKENS))
    if len(parts) > 1:
        found = {}
        for part in parts:
            found.update(zip(part, generate(model, tok, [contexts[i] for i in part], limit, temperature), strict=True))
        return [found[i] for i in range(len(contexts))]
    if torch.cuda.is_available():                      # Blocks of another shape would stay reserved beside those of this one.
        torch.cuda.empty_cache()
    stops = tok.convert_tokens_to_ids(list(STOPS))
    width, device = max(map(len, contexts)), next(model.parameters()).device
    ids = torch.tensor([[tok.pad_token_id] * (width - len(c)) + c for c in contexts], device=device)
    mask = torch.tensor([[0] * (width - len(c)) + [1] * len(c) for c in contexts], device=device)
    options = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else dict(do_sample=False)
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=limit, use_cache=True, eos_token_id=stops,
                         pad_token_id=tok.pad_token_id, **options)
    result = []
    for tokens in out[:, width:].tolist():
        end = next((i for i, t in enumerate(tokens) if t in stops), None)
        result.append((tokens, False) if end is None else (tokens[:end + 1], True))
    return result


def play(model, tok, tasks, runner, *, group=1, temperature=None, examples=(), cap=MAX_NEW, sampler=None):
    """`group` episodes for each task, all in one batch. Greedy without a temperature.

    Returns one record per task, and one (tokens, flags) per episode in the same order. Flag 1 marks exactly the tokens that
    the policy generated, with its end tokens.
    """
    model.eval()
    episodes, sequences, used = [], [], []
    for task in tasks:
        prompt = prompt_ids(tok, task, examples)
        for _ in range(group):
            episodes.append(Episode(task, runner))
            sequences.append((list(prompt), [0] * len(prompt)))
            used.append(0)
    active = list(range(len(episodes)))
    while active:
        room = [cap - used[i] for i in active]
        outputs, following = (sampler or generate)(model, tok, [sequences[i][0] for i in active], max(room), temperature), []
        for i, limit, (tokens, ended) in zip(active, room, outputs, strict=True):
            if len(tokens) > limit:
                tokens, ended = tokens[:limit], False
            ids, flags = sequences[i]
            ids += tokens
            flags += [1] * len(tokens)
            used[i] += len(tokens)
            # Special tokens stay in the text, so that the environment sees a forged one.
            text = tok.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            observation = episodes[i].step(text, ended)
            if observation is None:
                continue
            if used[i] >= cap:                         # Nothing is left for another turn.
                episodes[i].stop()
                continue
            extra = encode(tok, observation_text(observation))
            ids += extra
            flags += [0] * len(extra)
            following.append(i)
        active = following
    records = []
    for n, task in enumerate(tasks):
        part = range(n * group, (n + 1) * group)
        records.append(dict(id=task["id"], db_id=task["db_id"],
                            samples=[dict(episodes[i].record(), tokens=used[i], length=len(sequences[i][0])) for i in part]))
    return records, sequences


@torch.no_grad()
def batching_test(model, tok, sequences, tolerance, last=40):
    """Batches and caches must not change the model. Compares each sequence alone, without cache or padding, with

    right    the padded batch of an update
    left     a left-padded batch: the start in one pass, then a piece of 7 tokens and single tokens, all with a cache
    greedy   generate() on the left-padded batch, as in a rollout: how far each chosen token is from the best one

    Values are the largest differences of log-probabilities, for the 20 best tokens at the last positions of each sequence.
    """
    from transformers import DynamicCache
    model.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device, width = next(model.parameters()).device, max(len(ids) for ids, _ in sequences)
    check(min(len(ids) for ids, _ in sequences) > last > 8, "The sequences are too short")
    logp = lambda hidden: base.lm_head(hidden).float().log_softmax(-1)
    alone = lambda ids: base.model(input_ids=torch.tensor([ids], device=device), use_cache=False).last_hidden_state[0]
    worst = lambda difference: difference.abs().nan_to_num(nan=1e9).max().item()         # max() of Python can drop a NaN.
    best = [logp(alone(ids)[-last:]).topk(20) for ids, _ in sequences]
    gap = lambda i, hidden: worst(logp(hidden).gather(1, best[i].indices) - best[i].values)

    right, _ = hidden_states(base, sequences, tok.pad_token_id)
    found = dict(right=max(gap(i, right[i, len(ids) - last:len(ids)]) for i, (ids, _) in enumerate(sequences)))
    inputs = torch.tensor([[tok.pad_token_id] * (width - len(ids)) + ids for ids, _ in sequences], device=device)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids, _ in sequences], device=device)
    cache, parts, at = DynamicCache(config=base.config), [], 0
    for size in (width - last, 7, *[1] * (last - 7)):
        parts.append(base.model(input_ids=inputs[:, at:at + size], attention_mask=mask[:, :at + size], cache=cache, use_cache=True).last_hidden_state)
        at += size
    left = torch.cat(parts[1:], 1)
    found["left"] = max(gap(i, left[i]) for i in range(len(sequences)))
    found["greedy"] = 0.0
    contexts = [ids[:-last] for ids, _ in sequences]
    for context, (tokens, _) in zip(contexts, generate(model, tok, contexts, last, None), strict=True):
        scores = logp(alone(context + tokens)[len(context) - 1:-1])
        chosen = scores.gather(1, torch.tensor(tokens, device=device)[:, None])[:, 0]
        found["greedy"] = max(found["greedy"], worst(scores.max(-1).values - chosen))
    return dict(found, lengths=[len(ids) for ids, _ in sequences], tolerance=tolerance, passed=all(v <= tolerance for v in found.values()))


# ---- Updates ----

def passes(sequences, chosen, max_tokens=PASS_TOKENS, *, max_squares=math.inf):
    """Indices for each pass, similar lengths together, at most `max_tokens` with padding, and `max_squares` for the sum of the squared
    widths. A sequence above a limit is alone."""
    part = []
    for i in sorted(chosen, key=lambda i: len(sequences[i][0])):
        width = len(sequences[i][0])
        if part and ((len(part) + 1) * width > max_tokens or (len(part) + 1) * width ** 2 > max_squares):
            yield part
            part = []
        part.append(i)
    if part:
        yield part


def largest_batches(count, longest):
    """(sequences, width) of the largest batches that generate() may run at once, for up to `count` sequences of up to `longest` tokens:
    the most sequences, the one nearest to both limits together, and the longest contexts."""
    width = lambda n: min(longest, INPUT_TOKENS // n, math.isqrt(SQUARED_TOKENS // n))
    corner = max(range(1, count + 1), key=lambda n: min(n * width(n) / INPUT_TOKENS, n * width(n) ** 2 / SQUARED_TOKENS))
    most = max(n for n in range(1, count + 1) if n == 1 or width(n) == longest)
    return [(n, width(n)) for n in sorted({count, corner, most}, reverse=True)]


def hidden_states(model, sequences, pad):
    device = next(model.parameters()).device
    inputs, mask, labels = (t.to(device) for t in collate(sequences, pad))
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state, labels


def trace_update(model, opt, params, sequences, pad):
    """Cross-entropy, averaged over all trainable tokens of the update."""
    model.train()
    opt.zero_grad(set_to_none=True)
    total, loss = sum(sum(flags) for _, flags in sequences), 0.0
    for part in passes(sequences, range(len(sequences))):
        hidden, labels = hidden_states(model, [sequences[i] for i in part], pad)
        value = completion_loss(hidden, labels, model.get_base_model().lm_head, total)
        value.backward()
        loss += value.item()
    return dict(finish(params, opt, True), loss=loss, tokens=total)


def token_logps(hidden, labels, head, chunk=128):
    """Log-probability at the sampling temperature of each trainable token, tokens per sequence, and the summed entropy."""
    targets = labels[:, 1:]
    mask = targets != -100

    def score(h, t):
        logp = (head(h).float() / TEMP).log_softmax(-1)
        return logp.gather(1, t[:, None])[:, 0], -(logp.detach().exp() * logp.detach()).sum()
    parts = [checkpoint(score, h, t, use_reentrant=False) for h, t in zip(hidden[:, :-1][mask].split(chunk), targets[mask].split(chunk))]
    return torch.cat([p for p, _ in parts]), mask.sum(1), sum(e.item() for _, e in parts)


def grpo_loss(model, sequences, weights, pad):
    """Yield the loss of each pass. Their sum is the mean over all episodes of -weight x mean log-probability gradient.

    Episodes with weight 0 have no gradient and are left out, but they still count in the mean.
    """
    chosen = weights.nonzero().flatten().tolist()
    for part in passes(sequences, chosen):
        hidden, labels = hidden_states(model, [sequences[i] for i in part], pad)
        logps, lengths, entropy = token_logps(hidden, labels, model.get_base_model().lm_head)
        loss = surrogate(logps, lengths, weights[part].to(logps.device)) * len(part) / len(sequences)
        check(math.isfinite(loss.item() + entropy), "Nonfinite loss")
        yield loss, len(logps), entropy


def grpo_update(model, opt, params, sequences, weights, pad):
    check(len(sequences) == len(weights) and bool(weights.isfinite().all()), "Need one finite weight per episode")
    model.train()
    opt.zero_grad(set_to_none=True)
    trained = entropy = 0
    for loss, tokens, value in grpo_loss(model, sequences, weights, pad):
        loss.backward()
        trained, entropy = trained + tokens, entropy + value
    check(trained == sum(sum(sequences[i][1]) for i in weights.nonzero().flatten().tolist()), "Token mask mismatch")
    done = finish(params, opt, True) if trained else dict(grad_norm=0., applied=False)
    return dict(done, trained=trained, entropy=entropy / max(trained, 1))


# ---- One resumable phase ----

def learn(model, opt, params, phase, sequences, weights, pad):
    """One update. The weights are only for grpo."""
    return (grpo_update(model, opt, params, sequences, torch.tensor(weights), pad) if phase == "grpo"
            else trace_update(model, opt, params, sequences, pad))


def release():
    """Free the memory of a model that nobody uses any more. Two of 2B in float32 do not fit on a T4, and parts of a model refer to each other."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ReplayError(RuntimeError):
    """This machine cannot repeat a finished update. That says nothing about the run, which may go on elsewhere."""


def replay(folder, states, state, params, opt, update):
    """Repeat the last finished update with its saved episodes, on this machine. Returns the distance to the saved weights and the
    length of that update. Leaves the optimizer to the caller, who restores the last state."""
    restore(states[-2], state, params, opt)
    before = [p.detach().clone() for p in params]
    saved = read(folder / states[-1].name.replace("state", "episodes").replace(".pt", ".json"))
    update(saved["sequences"], saved["weights"])
    after = [p.detach().clone() for p in params]
    restore(states[-1], state, params, opt)
    return distance(params, after), distance(params, before)


def train(folder, phase, model_path, seed, tasks, recipe, runner, start=None, *, move=None, limit=None):
    """Run one phase. Repeating the call resumes after the last finished update, with the same random numbers.

    recipe: updates, batch, lr, dtype, and for grpo also group, temperature and sequences (episodes played at once).
    move: for a run that may continue on another machine: dict(card, tolerance, saved). Every machine must have this card and the
    same packages. A resumed run first repeats its last update and stops if the error is above the tolerance. `saved(step)` is
    called after every saved update. If failed.json exists, the run ends with its last saved weights.
    limit: called with the stats of all finished updates before each new one. Returns how many updates this run gets in the end, at
    most those of the recipe. The settings of the run name the recipe, so the number may be decided while it runs.
    """
    check(phase in ("traces", "grpo", "more"), f"Unknown phase {phase}")
    check((start is None) == (phase == "traces"), "Only the traces phase starts from the base model")
    folder, size, last = Path(folder), recipe["batch"], recipe["updates"]
    check(last * size <= len(tasks), "Not enough tasks")
    check(phase != "grpo" or recipe["temperature"] == TEMP, "The loss uses the sampling temperature")
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(phase=phase, seed=seed, recipe=recipe, update=dict(dtype=recipe["dtype"], pass_tokens=PASS_TOKENS),
                  limits=[sql_agent.MAX_CALLS, MAX_NEW], order_sha256=order_hash([t["id"] for t in tasks[:last * size]]),
                  model_sha256=checksum(Path(model_path) / "config.json"),
                  start_sha256=checksum(Path(start) / "adapter_model.safetensors") if start else None)
    freeze(folder / "settings.json", config)
    machine = environment()
    if move:
        check(move["card"] in machine["gpu"], f"Needs a {move['card']}, found {machine['gpu']}")
    # The size of the memory and the name of the system differ a little between providers of the same card.
    freeze(folder / "environment.json", {k: machine[k] for k in ("gpu", "cuda", "python", "versions", "sources")} if move else machine)
    adapter = folder / "adapter"
    if (adapter / "progress.json").exists():
        check(read(adapter / "progress.json")["adapter_sha256"] == checksum(adapter / "adapter_model.safetensors"), "Changed adapter")
        return adapter
    seed_everything(seed)
    tok, model, names, params = load_policy(model_path, start, recipe["dtype"])
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.)
    state, states = dict(config, names=names), sorted(folder.glob("state-*.pt"))
    pad = tok.pad_token_id
    if move and states:
        path, entry = folder / "replays.json", dict(state=states[-1].name, gap=None, length=None, gpu_memory=machine["gpu_memory"], system=machine["system"])
        if len(states) > 1:                            # Otherwise the state before is lost or never existed. The entry then shows that nothing was checked.
            try:
                entry["gap"], entry["length"] = replay(folder, states, state, params, opt, lambda s, w: learn(model, opt, params, phase, s, w, pad))
            except (ValueError, RuntimeError) as error:
                raise ReplayError(f"This machine cannot repeat the last update: {error}") from error
        _atomic_json(path, (read(path) if path.exists() else []) + [entry])
        if entry["gap"] is not None and not entry["gap"] <= max(REPLAY_ROUNDING, move["tolerance"] * entry["length"]):
            raise ReplayError(f"This machine repeats the last update with an error of {entry['gap']:.3g} for a length of {entry['length']:.3g}, above {move['tolerance']}")
    steps = restore(states[-1], state, params, opt) if states else []
    if move and (folder / "failed.json").exists():
        last = len(steps)
    while len(steps) < last and (limit is None or len(steps) < limit(steps)):
        pause_point()
        done = len(steps)
        seed_everything(step_seed(seed, done + 1))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        began, batch, weights = time.perf_counter(), tasks[done * size:(done + 1) * size], None
        if phase == "grpo":
            records, sequences, group = [], [], recipe["group"]
            width = max(1, recipe["sequences"] // group)
            for at in range(0, size, width):
                part = play(model, tok, batch[at:at + width], runner, group=group, temperature=recipe["temperature"])
                records += part[0]
                sequences += part[1]
            path = folder / f"rollout-{done + 1:03}.jsonl"
            _atomic_jsonl(path, records)
            sampled = time.perf_counter() - began
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rewards = torch.tensor([[s["reward"] for s in r["samples"]] for r in records], dtype=torch.float)
            weights = advantages(rewards).flatten().tolist()
            stats = dict(learn(model, opt, params, phase, sequences, weights, pad), **summary(records), sample_s=sampled, sha256=checksum(path))
        else:
            sequences = [trace(tok, t) for t in batch]
            stats = learn(model, opt, params, phase, sequences, weights, pad)
        if move:                                       # Before the state, so that a saved state always has its episodes.
            _atomic_json(folder / f"episodes-{done + 1:03}.json", dict(sequences=sequences, weights=weights))
        stats.update(step=done + 1, seconds=time.perf_counter() - began, **peak())
        steps.append(stats)
        save_state(folder / f"state-{done + 1:03}.pt", state, steps, params, opt)
        prune(folder, done + 1, ())
        if move:
            for old in folder.glob("episodes-*.json"):
                if int(old.stem.split("-")[1]) < done:
                    old.unlink()
            move["saved"](done + 1)
        print(json.dumps({k: stats[k] for k in ("step", "seconds", "tokens", "reserved")}), flush=True)
    _atomic_json(folder / "metrics.json", dict(steps=steps))
    model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
    _atomic_json(adapter / "progress.json", dict(settings=config, updates=len(steps),
                                                 adapter_sha256=checksum(adapter / "adapter_model.safetensors")))
    return adapter
