"""Batched two-turn generation for E12. Shared by the probe, training and evaluation."""
from pathlib import Path

import torch

from e10_data import check, checksum, read
from e12_env import Episode, observation_text, prompt_text

MODEL = Path(".models/Qwen3.5-0.8B")
PAD_LABEL = -100


def load_base(inputs="."):
    """The pinned original model and its tokenizer, in the settings used since E1."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = str(Path(inputs) / MODEL)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                                use_kernels=False, attn_implementation="sdpa")
    return tok, base


def load_adapter(base, folder):
    from peft import PeftModel
    sha = checksum(Path(folder) / "adapter_model.safetensors")
    check(read(Path(folder) / "progress.json")["adapter_sha256"] == sha, "Adapter checksum mismatch")
    return PeftModel.from_pretrained(base, str(folder), local_files_only=True)


def _generate(model, tok, contexts, limit, sample):
    """Continue token contexts. Returns (tokens up to and including the end token, ended) pairs."""
    width = max(map(len, contexts))
    ids = torch.full((len(contexts), width), tok.pad_token_id)
    mask = torch.zeros_like(ids)
    for i, context in enumerate(contexts):
        ids[i, width - len(context):] = torch.tensor(context)
        mask[i, width - len(context):] = 1
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.empty_cache()  # Without this, cached blocks can fill an 8 GB card and spill into system memory.
    options = dict(do_sample=True, temperature=sample, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
    out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=limit,
                         use_cache=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, **options)
    result = []
    for tokens in out[:, width:].tolist():
        ended = tok.eos_token_id in tokens
        result.append((tokens[:tokens.index(tok.eos_token_id) + 1] if ended else tokens, ended))
    return result


@torch.no_grad()
def rollout(model, tok, tasks, *, tools, cap, group=1, sample=None):
    """Play every task `group` times. One generated-token budget `cap` covers both turns.

    Returns one record per task and, in the same order, training sequences as (tokens, trainable flags).
    Prompt and observation tokens are never trainable.
    """
    model.eval()
    prompts = [tok.encode(prompt_text(tok, t["question"], tools), add_special_tokens=False)
               for t in tasks for _ in range(group)]
    episodes = [Episode(t["answer"], tools) for t in tasks for _ in range(group)]
    sequences = [(list(p), [0] * len(p)) for p in prompts]
    used = [0] * len(prompts)
    active = list(range(len(prompts)))
    while active:
        room = [cap - used[i] for i in active]
        outputs = _generate(model, tok, [sequences[i][0] for i in active], max(room), sample)
        following = []
        for i, limit, (tokens, ended) in zip(active, room, outputs, strict=True):
            if len(tokens) > limit:
                tokens, ended = tokens[:limit], False
            used[i] += len(tokens)
            ids, flags = sequences[i]
            ids += tokens
            flags += [1] * len(tokens)
            # Keep special tokens, so a forged marker stays visible to the environment.
            observation = episodes[i].step(tok.decode(tokens[:-1] if ended else tokens), ended)
            if observation is not None:
                if used[i] >= cap:  # The call used the whole budget, so turn two is empty.
                    episodes[i].step("", False)
                    continue
                extra = tok.encode(observation_text(observation), add_special_tokens=False)
                ids += extra
                flags += [0] * len(extra)
                following.append(i)
        active = following
    records = []
    for n, task in enumerate(tasks):
        part = range(n * group, (n + 1) * group)
        records.append(dict(id=task["id"], template=task["template"], band=task["band"],
                            samples=[dict(episodes[i].record(), tokens=used[i]) for i in part]))
    return records, sequences
