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
- sft
- math
- gsm8k
---

# Qwen3.5-0.8B GSM8K SFT LoRA

A rank-8 LoRA adapter for [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (revision `2fc06364715b967f1860aea9cf38778875588b17`), fine-tuned with supervised learning (SFT) on 3,000 grade-school math solutions from the GSM8K train file. It solved 86 of 192 held-out development questions, against 66 for the original model.

It is a small research artifact from [LLM-Post-Training-Lab](https://github.com/G1lollipop/LLM-Post-Training-Lab), a project that compares SFT, DPO and GRPO on one 8 GB laptop GPU. The project calls it SFT-3000.

## Load and run

Apply the adapter directly to the base model.

```shell
pip install torch==2.11.0 transformers==5.27.1 peft==0.22.0
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
ADAPTER = "G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA"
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
| **This adapter (SFT-3000)** | **86 (44.8%)** | **32 (50.0%)** | 183 | 9 | 20,199 |

On the primary slice this adapter solved 41 questions that the original model missed and lost 21 that it had solved (exact McNemar p = .015, not adjusted for multiple comparisons). Part of the gain is formatting: 10 of the 41 gains were questions where the original model gave no valid final line.

## Training

- **Data.** GSM8K train file from [openai/grade-school-math](https://github.com/openai/grade-school-math) at commit `3101c7d5072418e28b9008a6636bde82a006892c`, 7,473 questions. A fixed hash order reserved 256 questions for development and left 7,217 for training. This adapter saw the first 3,000 training questions once.
- **Target.** The GSM8K worked solution without its `<<...>>` calculator annotations, followed by the end-of-turn token. The loss covers only the answer tokens. The prompt is the one shown above.
- **LoRA.** Rank 8, alpha 16, no dropout, on all linear layers of the text model except the output head. 5,411,328 trainable parameters.
- **Optimizer.** AdamW, learning rate 1e-4, no weight decay, gradient norm clipped at 1. 150 updates of 20 examples each, BF16, seed 42.
- **Cost.** 277,857 target tokens in about 11 minutes on an RTX 5060 Laptop GPU, with 3.03 GiB peak allocated memory.

## Limitations

- The scores come from one training run with one seed. They do not show how much results vary between runs.
- The secondary slice was used to compare SFT checkpoints and helped select this one, so its score may be optimistic.
- The base model may have seen GSM8K questions during its own training.
- The model still misses more than half of the development questions. A correct final number does not show that the steps are correct.
- It was tested only on English grade-school word problems with the prompt above. Other tasks, languages, prompts, thinking mode and image input were not tested. Do not rely on its answers without checking them.

## License

The adapter is released under Apache 2.0, the license of the base model. `LICENSE` is the base model's license file, with its copyright notice. The change made here is the LoRA fine-tuning described above. The base model weights are not included and were not changed. GSM8K is published by OpenAI under the MIT license, and this repository contains none of its questions or answers.

## Files and source

- `adapter_model.safetensors` is byte-identical to the evaluated adapter, SHA-256 `783d4795072b5e599cba0102fa2aa1695aebe970393ad7c31210591b1ddc59c7`.
- `adapter_config.json` differs from the training output in two fields: `base_model_name_or_path` was a local folder and now names the Hugging Face base model, and `revision` now pins its commit.
- Code, experiment log and result files: [LLM-Post-Training-Lab](https://github.com/G1lollipop/LLM-Post-Training-Lab).
