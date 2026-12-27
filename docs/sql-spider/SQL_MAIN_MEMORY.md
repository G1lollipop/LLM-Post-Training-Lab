# Main SQL experiment | Why the first test stopped, and the new split

26 December 2026. The worst-case batch reserved 14.3 GiB on a T4, above the limit of 14.0. No GRPO update ran.

| Worst-case batch | Padded tokens | Peak | Reserved |
|---|---:|---:|---:|
| Sampling 32 x 750 | 24,000 | 11.61 GiB | 12.13 |
| **Sampling 8 x 3,000** | 24,000 | **14.09 GiB** | **14.29** |
| Training updates, longest 4,372 | | 10.5 | 10.9 |

## Cause

- **Most memory grows with the number of tokens,** so it is the same in both batches: 7.0 GiB of weights and about 4.6 GiB for the 18 linear-attention layers and the feed-forward layers. The cache and the logits do not explain the difference. The cache of the prompt has the same size in both batches, and only the logits of the last position are computed.
- **The 6 full-attention layers can grow with the square of the length.** If no context in a batch has padding, the library passes no mask and 2 key-value heads for 8 query heads. PyTorch's fast kernels cannot do that in float32 on a T4, so it uses the plain one. It makes two tables of sequences x 8 heads x length x length x 4 bytes: **1.1 GiB for 32 x 750, but 4.3 GiB for 8 x 3,000.** With padding there is a mask, and the memory-saving kernel works.
- **The test reached this, not a real update.** Its contexts all had one length. In the first check no batch of sampled contexts was longer than 1,382 tokens. The prompts of the RL questions have at most 1,259. A real batch without padding happens (one question, 4 episodes), but is small. The real run could need this memory only if several long episodes had exactly the same length, which is possible in theory.
- **The test was also not the worst case.** The old split allowed 5 contexts of 4,372 tokens. By calculation they need about 1.3 GiB more than 8 x 3,000, which does not fit on the card.

This is calculated from the real model code without weights. The calculation gives a difference of 2.2 GiB between the two batches, and 2.5 were measured. That the padding decides was seen on a tiny model.

## Change

`generate()` still runs at most 24,000 padded tokens at once, and now also at most 30,000,000 for sequences x width x width. It also frees the cached memory before each batch, so blocks of an earlier shape do not stay reserved.

| | Before | Now |
|---|---:|---:|
| Largest batch of 3,000 tokens | 8 | 3 |
| Largest batch of 4,372 tokens | 5 | 1 |
| Largest batch of 1,250 tokens | 19 | 19 |
| Expected peak / reserved | 14.1 / 14.3 GiB measured, more possible | **about 11.7 / 12.2 GiB** |

- **Time:** no real change is expected. For the prompts of all 640 updates (five seeds) the split is the same as before. It is also the same for all 82 batches of contexts of the first check. Only contexts above about 1,250 tokens can be split more. Freeing the cache should cost less than a second for each update, which is assumed.
- **Sampled answers:** the distribution is the same. Where the split is the same, so are the random numbers. Where it differs, other answers are drawn. No run has sampled anything yet, so nothing is mixed.
- **Local scoring** has smaller batches than this limit and does not change.
- **The plan hash stays the same,** `8eeb02d228f5a0dac22639d986874bff9b9df8ffc37a20815d0a724157c13811`. No limit, question, seed, size or rule changed. The hash of the code changes, so a new store is needed.

**The first test now measures the largest batches of the new split,** computed from the limits themselves: 32 x 750, the batch that is closest to both limits (19 x 1,256), and 1 x 4,372. All without padding, the worst case for attention. An update runs before them, so that gradients and the state of AdamW are in memory too.

**Not measured:** the new split on a T4. The first test does that in the first minutes, with the unchanged limit of 14.0 GiB.
