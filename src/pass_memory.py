"""Calculate the peak GPU memory of one pass of the fast update (sql_update, float32), without a GPU and without weights.

It runs the real code of Qwen3.5-2B on PyTorch's meta device, which has shapes but no values, and counts the bytes of all
tensors that are alive. It uses one CPU core and about 3 s per pass, and it leaves out what only the card adds.

    python pass_memory.py CONFIG            # the config.json of Qwen3.5-2B at the pinned revision
    python pass_memory.py CONFIG 130,5,74   # other passes: prompt tokens, answers, tokens of the longest answer
"""
import json
from pathlib import Path
import sys
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import shared_check
import sql_shared
import sql_update

GIB = 2 ** 30
CARD = 14.56                      # GiB of a Kaggle T4. Modal's has 14.58.
# Measured on Kaggle T4s on 23 December: the peak of a whole fast update, and its largest pass. That is prompt tokens,
# answers, tokens of the longest answer, and answer tokens in all, which decide the size of the logits.
MEASURED = {(243, 8, 50, 364): 13.24, (244, 7, 46, 318): 12.53, (242, 8, 51, 399): 13.36, (242, 5, 51, 252): 11.74,
            (246, 8, 51, 372): 13.30, (245, 4, 68, 205): 12.05, (245, 7, 55, 274): 12.81, (246, 8, 56, 448): 13.68}
STATE = 0.10                      # The two AdamW states, and the second copy of the weights that sql_train.train keeps.


class Live(TorchDispatchMode):
    """Counts the bytes of all storages that exist, and their highest sum."""
    def __init__(self):
        super().__init__()
        self.now = self.peak = 0
        self.known = set()

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        result = function(*args, **(kwargs or {}))
        for tensor in tree_leaves(result):
            if isinstance(tensor, torch.Tensor) and tensor.untyped_storage()._cdata not in self.known:
                storage = tensor.untyped_storage()
                key, size = storage._cdata, storage.nbytes()
                self.known.add(key)
                self.now += size
                self.peak = max(self.peak, self.now)
                weakref.finalize(storage, self.gone, key, size)
        return result

    def gone(self, key, size):
        self.known.discard(key)
        self.now -= size


def load(config):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    config = Qwen3_5TextConfig(**json.loads(Path(config).read_text(encoding="utf-8"))["text_config"])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation="sdpa")
        return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear", lora_dropout=0.0)).eval()


def peak(model, prompt, answers, width, trained=None):
    """GiB at the highest point of forward and backward, with the weights and the gradients of the LoRA."""
    trained = trained or answers * width
    with Live() as live:
        for p in model.parameters():
            p.detach()                                 # Counts the weights.
            p.grad = torch.empty_like(p) if p.requires_grad else None
        hidden, _ = sql_update.answer_states(model, [5] * prompt, [[5] * width] * answers, 0)
        # Without values there is no mask to select with, so take any `trained` positions, and the loss of their tokens.
        labels = torch.full((1, trained + 1), 5, device="cpu")
        chosen = hidden[:, :-1].flatten(0, 1).index_select(0, torch.empty(trained, dtype=torch.long, device="meta"))
        del hidden
        head = model.get_base_model().lm_head
        logits = head(chosen).float() / sql_update.TEMP
        loss = torch.nn.functional.cross_entropy(logits, labels[0, 1:].to("meta"), reduction="none").sum()
        del logits, chosen
        loss.backward()
    return live.peak / GIB


def main(config, *shapes):
    torch.set_num_threads(1)
    model, gaps = load(config), []
    if shapes:
        for shape in shapes:
            print(shape, f"{peak(model, *map(int, shape.split(','))):.2f} GiB")
        return
    print("prompt, answers, longest, trained | calculated | measured on a T4")
    for shape, measured in MEASURED.items():
        gaps.append(measured - peak(model, *shape))
        print(shape, f"| {measured - gaps[-1]:.2f} | {measured:.2f}")
    limit = sql_shared.UPDATE["max_tokens"]
    print(f"The card adds {min(gaps):.2f} to {max(gaps):.2f} GiB\n\nLargest pass of {limit} tokens")
    for shortest in (100, 109):                        # The shortest prompt of any task set has 108 tokens, of the check 109.
        shape = shared_check.largest_pass(shortest, 246, shared_check.GROUP, shared_check.CAP, limit)
        highest = peak(model, *shape) + max(gaps) + STATE
        print(f"prompts from {shortest}: {shape} | {highest:.2f} GiB with the card's part and {STATE} for the state | {CARD - highest:.2f} free")


if __name__ == "__main__":
    main(*sys.argv[1:])
