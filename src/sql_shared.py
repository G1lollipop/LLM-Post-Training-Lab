"""The faster online update for the experiment after E13. Opt-in, and in float32 only. E13 does not use this file.

It joins two parts:
- training with sql_update.online_update, method `shared_prompt`,
- sampling that computes each prompt once per task. The whole cache, attention and recurrent state, is then copied to
  every sample of that task. The rest is the unchanged generation of e12_rollout, with the same use of random numbers.

A recipe asks for both, and settings.json records them: dict(..., update=UPDATE, sampler=SAMPLER), without `micro`.
The warm-up must be in float32 too: its recipe needs dtype="float32".
Call train() of this file, not that of sql_train, which knows no `sampler` and would use the old one.
"""
from unittest.mock import patch

import torch
from transformers import DynamicCache

from e10_data import check
from sql_method import PROPOSED
import sql_train

SAMPLER = "shared_prompt"
# 700 tokens ran out of memory on a T4. The largest pass of 500 needs at most 12.9 of its 14.56 GiB by calculation, and the
# longest sample has 246 + 160 = 406 tokens. See pass_memory.py and MODAL_CHECKS.md.
UPDATE = dict(PROPOSED, dtype="float32", max_tokens=500)
_sample = sql_train.sample


def shared_cache(model, ids, mask, group):
    """The cache of all prompt tokens but the last, computed once per task and copied to its `group` rows.

    generate() runs the last token itself, for every row, because it needs the logits there.
    """
    first, seen = ids[::group], mask[::group]
    check(len(ids) % group == 0 and torch.equal(first.repeat_interleave(group, 0), ids)
          and torch.equal(seen.repeat_interleave(group, 0), mask), "The rows of a group must have the same prompt")
    seen = seen[:, :-1]
    cache = DynamicCache(config=model.config)
    # Positions as generate() counts them: from the first real token, and 0 for the padding on the left.
    model.get_base_model().model(input_ids=first[:, :-1], attention_mask=seen, position_ids=(seen.cumsum(-1) - 1).clamp(min=0),
                                 cache=cache, use_cache=True)
    # index_select makes new tensors, so no two rows share memory.
    cache.reorder_cache(torch.arange(len(first), device=ids.device).repeat_interleave(group))
    return cache


class SharedPrompt:
    """Stands in for the model in _generate. Only generate() differs: it starts from the shared cache."""
    def __init__(self, model, group):
        self.model, self.group = model, group

    def eval(self):
        self.model.eval()
        return self

    def parameters(self):
        return self.model.parameters()

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, **options):
        if self.group > 1 and input_ids.shape[1] > 1:
            options["cache"] = shared_cache(self.model, input_ids, attention_mask, self.group)
        return self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **options)


def sample(model, tok, tasks, *, group, cap, temperature):
    """sql_train.sample, with every prompt computed once. In bfloat16 rounding could change the answers."""
    check(all(p.dtype == torch.float32 for p in model.parameters()), "The shared sampler needs a float32 model")
    return _sample(SharedPrompt(model, group), tok, tasks, group=group, cap=cap, temperature=temperature)


def train(folder, phase, model_path, seed, tasks, recipe, start, **options):
    """sql_train.train for one online arm, with both parts. Resuming works as there, and refuses a changed recipe."""
    check(phase in sql_train.ARMS, "Only the online arms use the shared prompt")
    update = recipe.get("update", {})
    check(recipe.get("sampler") == SAMPLER and update.get("method") == UPDATE["method"] and update.get("dtype") == "float32",
          "The recipe must ask for the shared sampler and the shared update in float32")
    with patch.object(sql_train, "sample", sample):
        sql_train.train(folder, phase, model_path, seed, tasks, recipe, start, **options)
