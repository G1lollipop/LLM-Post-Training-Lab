"""The settings of the online update. Needs no torch, because the launcher on the owner's computer checks the plan too."""
from e10_data import check

# The proposed value of online.update in the plan. Update 1 is needed for the check that training starts at the reference.
# max_tokens counts the prompt once plus the padded answers of one pass. A larger group is split, and repeats its prompt.
# Without checkpointing autograd keeps 7 to 9 MiB per token of 2B, so 700 tokens need about 6 GiB next to the weights
# (3.5 GiB in bf16, 7 GiB in fp32).
PROPOSED = dict(method="shared_prompt", dtype="bfloat16", max_tokens=700, diagnosed=[1, 16, 32, 48, 64])


def update_settings(phase, recipe):
    """How this phase computes an update, as recorded in settings.json. A resumed run must have the same settings.

    recipe["update"] is optional. Without it the online arms use the old update. The only other choice is the method
    `shared_prompt` of sql_update, with exactly the keys of PROPOSED. It has no micro-batches.
    """
    if phase == "warmup" or "update" not in recipe:
        dtype = recipe.get("dtype", "bfloat16")
        check(dtype in ("float32", "bfloat16"), "Invalid number format")
        return dict(method="trace_update" if phase == "warmup" else "grpo_update", dtype=dtype, micro=recipe["micro"])
    update = recipe["update"]
    check(set(update) == {"method", "dtype", "max_tokens", "diagnosed"} and update["method"] == "shared_prompt", "Unknown update method")
    check("micro" not in recipe, "shared_prompt does not use micro. Remove it from the recipe")
    check(update["dtype"] in ("bfloat16", "float32") and type(update["max_tokens"]) is int and update["max_tokens"] > 0,
          "Invalid number format or token limit")
    steps = update["diagnosed"]
    check(steps == sorted(set(steps)) and steps[:1] == [1] and all(type(s) is int for s in steps),
          "Diagnosed updates must be sorted and include update 1")
    return update
