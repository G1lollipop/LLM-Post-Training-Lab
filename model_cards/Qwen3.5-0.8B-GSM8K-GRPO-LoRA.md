---
license: apache-2.0
language:
- en
library_name: peft
pipeline_tag: text-generation
# Trained on revision 2fc06364715b967f1860aea9cf38778875588b17 of the base model.
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: adapter
datasets:
- openai/gsm8k
tags:
- lora
- grpo
- reinforcement-learning
- math
- gsm8k
---

# Qwen3.5-0.8B GSM8K GRPO LoRA

A rank-8 LoRA adapter for [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (revision `2fc06364715b967f1860aea9cf38778875588b17`), trained with SFT on 3,000 GSM8K solutions and then with 64 updates of GRPO, a reinforcement learning method. It solved 93 of 192 held-out development questions.

> **The training recipe beat SFT alone in a replication, but this exact adapter was not part of it.** Five new runs of the same recipe gained 6.09 percentage points on average over the SFT-3000 adapter on 2,048 fresh questions (95% interval +4.56 to +7.62), with 11% more generated tokens. See [Replication](#replication).
>
> For this adapter alone, the gain is not established. The SFT-3000 adapter it started from solved 86 of the same 192 questions. That difference comes from one training run and is not statistically significant (17 gains, 10 losses, exact McNemar p = .248). This adapter also generated 16.7% more tokens. The SFT adapter gives shorter answers.

It is a small research artifact from [LLM-Post-Training-Lab](https://github.com/G1lollipop/LLM-Post-Training-Lab), a project that compares SFT, DPO and GRPO on one 8 GB laptop GPU. The project calls it E8 step 64. It started from the SFT-3000 adapter, published as [G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA).

## Load and run

Apply the adapter directly to the base model. **Do not load it on top of the SFT adapter.** GRPO continued training the SFT-3000 weights, so this file already contains the SFT stage and replaces that adapter.

```shell
pip install torch==2.11.0 transformers==5.27.1 peft==0.22.0
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
ADAPTER = "G1lollipop/Qwen3.5-0.8B-GSM8K-GRPO-LoRA"
PROMPT = """Solve this grade-school math problem. Show the calculations step by step, using one short equation per step, then put the final numerical answer on its own last line. Use exactly four # signs, one space, and the number, with no units or trailing punctuation.
Required last line format:
#### <number>

Question: {question}"""

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(
    BASE, revision=REVISION, dtype=torch.bfloat16,
    attn_implementation="sdpa", use_kernels=False,
)
model = PeftModel.from_pretrained(model, ADAPTER).to(device).eval()

question = "A box holds 6 pencils. Mia buys 4 boxes and gives away 5 pencils. How many pencils does Mia have left?"
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": PROMPT.format(question=question)}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)
with torch.inference_mode():
    output = model.generate(
        **inputs, max_new_tokens=384, do_sample=False, pad_token_id=tokenizer.pad_token_id,
    )
print(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip())
```

Load the base with `AutoModelForCausalLM`, as shown. The adapter was trained on the text model only, and its tensor names match that class. The tokenizer and chat template come unchanged from the base model, so this repository does not include them.

## Prompt and decoding used for the scores

The scores depend on this exact prompt. There is no system message, and thinking is off, so the chat template adds an empty thinking block:

```text
<|im_start|>user
Solve this grade-school math problem. Show the calculations step by step, using one short equation per step, then put the final numerical answer on its own last line. Use exactly four # signs, one space, and the number, with no units or trailing punctuation.
Required last line format:
#### <number>

Question: {question}<|im_end|>
<|im_start|>assistant
<think>

</think>

```

The rendered prompt ends with a blank line after `</think>`.

- Greedy decoding with one beam and at most 384 new tokens, in batches of 32 with left padding.
- BF16 weights and SDPA attention on one RTX 5060 Laptop GPU. Other hardware, batch sizes or library versions can change some answers.
- Generation stopped at `<|endoftext|>`, the default for this text model. Completed answers normally end with `<|im_end|>`, a newline and `<|endoftext|>`, and the token counts below include those tokens.
- An answer counts as correct only if its last line is exactly `#### <number>` and the number equals the reference answer.

## Results

The scores are on **development questions held out from the GSM8K train file**, not on the GSM8K test set. The official test split has not been used. Both slices were reused many times during the project, so treat the scores as exploratory. Do not compare them with published GSM8K test scores.

| Model | Primary slice (192) | Secondary slice (64) | Valid final lines (192) | Hit the 384-token cap (192) | Tokens generated (192) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 66 (34.4%) | 25 (39.1%) | 150 | 38 | 29,654 |
| SFT-3000 | 86 (44.8%) | 32 (50.0%) | 183 | 9 | 20,199 |
| **This adapter (GRPO, 64 updates)** | **93 (48.4%)** | **33 (51.6%)** | 176 | 15 | 23,572 |

Against SFT-3000 on the secondary slice, this adapter had 5 gains and 4 losses (p = 1). The p-values are not adjusted for multiple comparisons. Earlier checkpoints of the same run, at 8, 16 and 32 updates, scored 88, 85 and 83 on the primary slice.

### Replication

One run cannot show whether a recipe works, so the project repeated this one with five new training seeds (43 to 47) and the same training questions. It scored them on 2,048 other questions from the GSM8K train file that none of these models had used. The seeds, questions and decision rule were fixed in advance. SFT-3000 was scored again on the same hardware, an NVIDIA A10.

| Model | Correct (of 2,048) | Change | Gains / losses | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT-3000 | 928 (45.3%) | reference | | 1,977 | 69 | 99.1 | 4.57 |
| GRPO, seed 43 | 1,056 (51.6%) | +6.25 | 256 / 128 | 1,986 | 61 | 110.0 | 4.69 |
| GRPO, seed 44 | 1,063 (51.9%) | +6.59 | 240 / 105 | 1,993 | 52 | 106.3 | 4.88 |
| GRPO, seed 45 | 1,048 (51.2%) | +5.86 | 234 / 114 | 1,981 | 66 | 109.2 | 4.69 |
| GRPO, seed 46 | 1,039 (50.7%) | +5.42 | 238 / 127 | 1,953 | 94 | 116.0 | 4.38 |
| GRPO, seed 47 | 1,058 (51.7%) | +6.35 | 257 / 127 | 1,965 | 82 | 109.5 | 4.72 |
| **Mean of five runs** | **1,052.8 (51.4%)** | **+6.09** | | 1,975.6 | 71.0 | 110.2 | 4.67 |

Change is in percentage points. The mean change is **+6.09, 95% interval +4.56 to +7.62**, which meets the planned rule for "replicated".

- **These are not scores of this adapter.** It is the original run with seed 42, and it was not scored on the 2,048 questions. The five new adapters are not published.
- Answers were longer in every new run. Seeds 46 and 47 also hit the token cap more often than SFT-3000 and gave fewer valid final lines.
- The result covers this recipe and this one SFT-3000 checkpoint, not GRPO in general.

The [experiment log](https://github.com/G1lollipop/LLM-Post-Training-Lab/blob/main/EXPERIMENTS.md) has the full results.

## Training

- **Data.** GSM8K train file from [openai/grade-school-math](https://github.com/openai/grade-school-math) at commit `3101c7d5072418e28b9008a6636bde82a006892c`, 7,473 questions. A fixed hash order reserved 256 questions for development and left 7,217 for training. GRPO used 1,024 training questions that the SFT stage had not seen.
- **Start.** The SFT-3000 adapter: 3,000 GSM8K train solutions, 150 AdamW updates at learning rate 1e-4.
- **Sampling.** Each of the 64 updates used 16 new questions with four completions each, sampled from the current model at temperature 0.8 and top-p 1, with at most 256 new tokens and the prompt shown above.
- **Reward.** 1 if the completion ended by itself and its last line was exactly `#### <number>` with the correct number, otherwise 0. Rewards were standardized within each group of four. There was no KL penalty.
- **LoRA.** Rank 8, alpha 16, no dropout, on all linear layers of the text model except the output head. 5,411,328 trainable parameters.
- **Optimizer.** AdamW, learning rate 1e-5, no weight decay, gradient norm clipped at 1, BF16, seed 42.
- **Cost.** 409,202 sampled tokens in about 87 minutes on an RTX 5060 Laptop GPU.

## Limitations

- The scores of this adapter come from one training run with one seed. The replication supports the recipe, not this specific adapter.
- On the 192 questions it is less reliable than SFT-3000 at finishing in the required format: fewer valid final lines (176 against 183) and more answers cut off at the token limit (15 against 9).
- The secondary slice helped select the SFT-3000 starting point, and both slices informed later work.
- The base model may have seen GSM8K questions during its own training.
- The model still misses about half of the development questions. A correct final number does not show that the steps are correct.
- It was tested only on English grade-school word problems with the prompt above. Other tasks, languages, prompts, thinking mode and image input were not tested. Do not rely on its answers without checking them.

## License

The adapter is released under Apache 2.0, the license of the base model. `LICENSE` is the base model's license file, with its copyright notice. The change made here is the LoRA fine-tuning described above. The base model weights are not included and were not changed. GSM8K is published by OpenAI under the MIT license, and this repository contains none of its questions or answers.

## Files and source

- `adapter_model.safetensors` is byte-identical to the evaluated adapter, SHA-256 `b01c9f7d8dee61a6f35773fc9dfc6ce9a9a579b3fdd6cf1829f7afaa3019fa52`.
- `adapter_config.json` differs from the training output in two fields: `base_model_name_or_path` was a local folder and now names the Hugging Face base model, and `revision` now pins its commit.
- Code, experiment log and result files: [LLM-Post-Training-Lab](https://github.com/G1lollipop/LLM-Post-Training-Lab).
