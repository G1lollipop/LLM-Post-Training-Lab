"""Rollout and training for the multi-turn SQL environment, on one GPU or on the CPU with a tiny model.

Phases of train(): `traces` starts a new LoRA on supervised traces. `grpo` and `more` continue from such an adapter on the RL
questions: `grpo` learns from its own episodes, `more` is the control with as many further supervised updates.
"""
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
from sql_agent import MAX_NEW, STOPS, Episode, encode, observation_text, prompt_ids, trace
from sql_train import load_policy, pause_point, peak, step_seed
from train_grpo import TEMP, advantages, surrogate
from train_gsm8k import completion_loss

PASS_TOKENS = 3_072    # Padded tokens in one training pass. A longer sequence gets a pass of its own.


# ---- Rollout ----

@torch.no_grad()
def generate(model, tok, contexts, limit, temperature):
    """Continue token contexts. Returns (tokens with the end token, ended) for each."""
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
                episodes[i].step("", False)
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


# ---- Updates ----

def passes(sequences, chosen, max_tokens=PASS_TOKENS):
    """Indices for each training pass, similar lengths together, at most `max_tokens` with padding."""
    part = []
    for i in sorted(chosen, key=lambda i: len(sequences[i][0])):
        if part and (len(part) + 1) * len(sequences[i][0]) > max_tokens:
            yield part
            part = []
        part.append(i)
    if part:
        yield part


def hidden_states(model, sequences, pad):
    device = next(model.parameters()).device
    inputs, mask, labels = (t.to(device) for t in collate(sequences, pad))
    return model.get_base_model().model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state, labels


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

def summary(records):
    """Counts of one set of episodes, for logs and reports."""
    samples = [s for r in records for s in r["samples"]]
    right = [s for s in samples if s["reward"]]
    kinds = [kind for s in samples for _, _, kind in s["turns"]]
    share = lambda some, all_: len(some) / len(all_) if all_ else None
    return dict(
        episodes=len(samples), score=share(right, samples),
        mixed=share([r for r in records if 0 < sum(s["reward"] for s in r["samples"]) < len(r["samples"])], records),
        changed=share([s for s in samples if s.get("changed")], samples),
        repaired=share([s for s in right if s["queries"][0]["verdict"] != "same"], samples),
        broken=share([s for s in samples if not s["reward"] and s["queries"] and s["queries"][0]["verdict"] == "same"], samples),
        called=share([s for s in samples if s["turns"][0][2] == "call"], samples),
        invalid=share([k for k in kinds if k in sql_agent.INVALID or k in ("forged", "no_answer", "out_of_turns")], kinds),
        failed_queries=share([q for s in samples for q in s["queries"] if q["status"] != "ok"], [q for s in samples for q in s["queries"]]),
        # What helps to notice wrong queries that were rewarded.
        right_one_row=share([s for s in right if s["rows"] == 1], right),
        right_one_value=share([s for s in right if s["rows"] * s["columns"] == 1], right),
        right_no_table=share([s for s in right if s["no_table"]], right), right_copied=share([s for s in right if s["copied"]], right),
        undecided=sum(q["verdict"] == "undecided" for s in samples for q in s["queries"]),
        statuses={k: sum(s["status"] == k for s in samples) for k in sorted({s["status"] for s in samples})},
        kinds={k: kinds.count(k) for k in sorted(set(kinds))}, turns=len(kinds) / max(len(samples), 1),
        tokens=sum(s["tokens"] for s in samples) / max(len(samples), 1), longest=max((s["length"] for s in samples), default=0),
        query_seconds=sum(q["seconds"] for s in samples for q in s["queries"]))


def train(folder, phase, model_path, seed, tasks, recipe, runner, start=None):
    """Run one phase. Repeating the call resumes after the last finished update, with the same random numbers.

    recipe: updates, batch, lr, dtype, and for grpo also group, temperature and sequences (episodes played at once).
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
    freeze(folder / "environment.json", environment())
    adapter = folder / "adapter"
    if (adapter / "progress.json").exists():
        check(read(adapter / "progress.json")["adapter_sha256"] == checksum(adapter / "adapter_model.safetensors"), "Changed adapter")
        return adapter
    seed_everything(seed)
    tok, model, names, params = load_policy(model_path, start, recipe["dtype"])
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.)
    state, states = dict(config, names=names), sorted(folder.glob("state-*.pt"))
    steps = restore(states[-1], state, params, opt) if states else []
    while len(steps) < last:
        pause_point()
        done = len(steps)
        seed_everything(step_seed(seed, done + 1))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        began, batch = time.perf_counter(), tasks[done * size:(done + 1) * size]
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
            stats = grpo_update(model, opt, params, sequences, advantages(rewards).flatten(), tok.pad_token_id)
            stats.update(summary(records), sample_s=sampled, sha256=checksum(path))
        else:
            stats = trace_update(model, opt, params, [trace(tok, t) for t in batch], tok.pad_token_id)
        stats.update(step=done + 1, seconds=time.perf_counter() - began, **peak())
        steps.append(stats)
        save_state(folder / f"state-{done + 1:03}.pt", state, steps, params, opt)
        prune(folder, done + 1, ())
        print(json.dumps({k: stats[k] for k in ("step", "seconds", "tokens", "reserved")}), flush=True)
    _atomic_json(folder / "metrics.json", dict(steps=steps))
    model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
    _atomic_json(adapter / "progress.json", dict(settings=config, updates=len(steps),
                                                 adapter_sha256=checksum(adapter / "adapter_model.safetensors")))
    return adapter
