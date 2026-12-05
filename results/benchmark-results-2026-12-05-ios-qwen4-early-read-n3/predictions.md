# Qwen4 early expert read, 3 reads against 2, on the iPhone 17: predictions

Written before the runs.

## Change

The first round (`…-qwen4-early-read/`) measured short-case tok/s:
- 3.993 / 4.012 at N = 0;
- 4.217 / 4.316 at N = 1;
- 4.608 / 4.553 at N = 2.

The second read's precision was 0.305. This round asks whether a third read still pays.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), GEMV on, 24 slots, prefill at this build's
  defaults.
- `--autorun --qwen4 --qwen4-generate --case short-explanation --slots 24 --qwen4-early-read N`
  (max-new 1024, greedy).
- Order: N = 2, 3, 3, 2, with a 5-minute cooldown between runs.

## Predictions

1. **The third read's precision: 0.20–0.32.**
2. **tok/s: N = 3 against N = 2, −5 to +6%.** The storage idle window per layer is about 2.8 ms
   (`cb1-wait` / 40), and three reads take about 3.8 ms. A wrong third read now delays the next
   layer's foreground reads by up to a read. Against that, N = 2 gained as much over N = 1 as N = 1 did
   over 0, which the window argument did not predict.
3. **Decode bytes/token: +50 to +56 MiB** over N = 2's 251.57.

**Controls:**
- Text and hit rate identical across all four runs.
- Prefill unchanged.

**Falsified if:**
- the text or the hit rate changes;
- or the third read's precision falls outside 0.15–0.40.
