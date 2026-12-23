"""A faster online update for E13, method `shared_prompt`. The gradient is that of e12_train.grpo_update up to rounding.

Three things are left out, because they do not change the gradient:
- samples with weight 0. The loss is still divided by the number of all samples,
- repeated prompts. Every group of answers shares one pass through its prompt, and gradients flow back through that pass,
- the frozen reference, KL and entropy, except at the diagnosed updates.

Every update checks the loss, the gradient and the new weights for nonfinite values. Between diagnosed updates nobody sees
a nonfinite value in the reference, in a sample with weight 0, or in the entropy or KL of a sample with a weight. An update
without any weight then checks nothing, because it runs no model. The old update stopped in all of these cases.
"""
from itertools import groupby
import math

import torch
from transformers import DynamicCache

from e10_data import check
from e12_train import finish
from train_grpo import TEMP, surrogate, token_stats

# The proposed value of online.update in the plan. Update 1 is needed for the check that training starts at the reference.
# max_tokens counts the prompt once plus the padded answers of one pass. A larger group is split, and repeats its prompt.
# Without checkpointing autograd keeps 7 to 9 MiB per token of 2B, so 700 tokens need about 6 GiB next to the weights
# (3.5 GiB in bf16, 7 GiB in fp32).
PROPOSED = dict(method="shared_prompt", dtype="bfloat16", max_tokens=700, diagnosed=[1, 16, 32, 48, 64])


def batches(sequences, chosen, max_tokens):
    """(prompt, answers, indices) for the chosen samples. Neighbours with the same prompt are together, unless too long."""
    def split(i):
        ids, flags = sequences[i]
        start = flags.index(1)
        check(start > 0 and all(flags[start:]), "Expected one prompt and one answer")
        return ids[:start], ids[start:]
    for prompt, group in groupby(chosen, key=lambda i: split(i)[0]):
        part = []
        for i in sorted(group, key=lambda i: len(split(i)[1])):  # Short answers first, so the last one sets the width.
            check(len(sequences[i][0]) <= max_tokens, "One sample is longer than max_tokens")
            if part and len(prompt) + (len(part) + 1) * len(split(i)[1]) > max_tokens:
                yield prompt, [split(j)[1] for j in part], part
                part = []
            part.append(i)
        yield prompt, [split(j)[1] for j in part], part


def answer_states(model, prompt, answers, pad):
    """Hidden states that predict the answer tokens, and those tokens as labels, in the layout that token_stats expects.

    The prompt runs once. Its cache is repeated for each answer and stays part of the graph. Answers are padded on the
    right, where a causal model needs no mask.
    """
    body, device = model.get_base_model().model, next(model.parameters()).device
    cache = DynamicCache(config=model.config)
    first = body(input_ids=torch.tensor([prompt], device=device), cache=cache, use_cache=True).last_hidden_state[:, -1:]
    hidden = first.expand(len(answers), -1, -1)
    width = max(map(len, answers))
    labels = torch.tensor([a + [-100] * (width - len(a)) for a in answers], device=device)
    if width > 1:
        cache.reorder_cache(torch.zeros(len(answers), dtype=torch.long, device=device))
        for layer in cache.layers:
            if hasattr(layer, "update_recurrent_state"):
                # Nothing reads the state after this pass, and overwriting it in place would break the backward pass.
                layer.update_recurrent_state = lambda states, *args, **kwargs: states
        inputs = labels[:, :-1].masked_fill(labels[:, :-1] == -100, pad)
        rest = body(input_ids=inputs, cache=cache, use_cache=True).last_hidden_state
        hidden = torch.cat([hidden, rest], 1)
    # token_stats drops the last state and the first label.
    return torch.nn.functional.pad(hidden, (0, 0, 0, 1)), torch.nn.functional.pad(labels, (1, 0), value=-100)


@torch.no_grad()
def diagnose(model, sequences, pad, max_tokens):
    """Entropy of the policy and KL(policy || reference), summed over the tokens of all samples, also those with weight 0."""
    head, found = model.get_base_model().lm_head, []
    for prompt, answers, _ in batches(sequences, range(len(sequences)), max_tokens):
        states = {}
        for name in ("reference", "default"):
            model.set_adapter(name, inference_mode=name == "reference")
            states[name], labels = answer_states(model, prompt, answers, pad)
        found.append(token_stats(states["default"], states["reference"], labels, head)[2:])
    return [sum(values) for values in zip(*found)]


def action_logps(hidden, labels, head):
    """The log-probabilities of token_stats without its diagnostics."""
    targets = labels[:, 1:]
    mask = targets != -100
    logits = head(hidden[:, :-1][mask]).float() / TEMP
    return -torch.nn.functional.cross_entropy(logits, targets[mask], reduction="none"), mask.sum(1)


def online_update(model, opt, params, sequences, weights, pad, *, diagnosed, max_tokens):
    """One update. `kl` and `entropy` are None unless diagnosed. `tokens` counts all answers, `trained` those with a weight."""
    check(len(sequences) == len(weights), "Need one weight per sample")
    model.eval()                                   # There is no dropout. This turns off checkpointing, which excludes a cache.
    total, stats = sum(sum(f) for _, f in sequences), dict(entropy=None, kl=None)
    if diagnosed:
        entropy, kl = diagnose(model, sequences, pad, max_tokens)
        check(math.isfinite(entropy + kl), "Nonfinite loss")
        stats = dict(entropy=entropy / total, kl=kl / total)
    model.set_adapter("default")
    check([id(p) for p in params] == [id(p) for p in model.parameters() if p.requires_grad], "Trainable set changed")
    check(bool(weights.isfinite().all()), "Nonfinite loss")
    opt.zero_grad(set_to_none=True)
    chosen, trained = weights.nonzero().flatten().tolist(), 0
    for prompt, answers, indices in batches(sequences, chosen, max_tokens):
        hidden, labels = answer_states(model, prompt, answers, pad)
        logps, lengths = action_logps(hidden, labels, model.get_base_model().lm_head)
        # surrogate divides by the samples of this batch. The result is the mean over all samples, also those left out.
        loss = surrogate(logps, lengths, weights[indices].to(logps.device)) * len(indices) / len(sequences)
        check(math.isfinite(loss.item()), "Nonfinite loss")
        loss.backward()
        trained += len(logps)
    check(trained == sum(sum(sequences[i][1]) for i in chosen), "Token mask mismatch")
    if not chosen:
        # The old update stepped only with a nonzero gradient. Without a weight there is none.
        return dict(grad_norm=0., applied=False, **stats, tokens=total, trained=0)
    return dict(finish(params, opt, True), **stats, tokens=total, trained=trained)
