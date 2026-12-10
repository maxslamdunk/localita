# Predictions: quality of ISTA's IQ3_XXS experts next to the phone's (2026-12-10)

Written before the run that scores them.

## The question

The IQ3_XXS plan swaps only the routed experts. The phone keeps its own resident weights: 8-bit MLX attention, shared expert and the rest. ISTA tuned their experts (GSQ rounding) together with their own non-expert tensors. Two things decide whether the plan is worth building:

1. **What the swap costs.** How far ISTA's IQ3_XXS experts are from BF16, next to how far the phone's experts are, with everything else held equal.
2. **Whether the pairing hurts.** Do ISTA's experts lose quality without ISTA's non-expert tensors?

## How it is measured

The harness is llama.cpp's `llama-perplexity --kl-divergence` against BF16 reference logits. It reuses an earlier quantization study's setup, unchanged:

- 2048 context, 16 chunks, the same tokens in every row;
- llama.cpp b13032 (`845648f8`) plus that study's patches;
- an H100.

Every non-expert tensor is Q8_0 in every row, the n-gram table included. Only the 120 routed-expert tensors of layers 0–39 change. The MTP layer is never run.

| Row | Routed experts |
| --- | --- |
| `base-Q8_0` | Q8_0 (control) |
| `q8ctx-phone-mlx-exp` | The phone's, exact: `unsloth/Qwen4-35B-A3B-MLX-4bit`'s 4-bit gate/up and 5-bit down, MLX affine group 64. Written as Q4_1 / Q5_1, which hold the same values (`mlx_experts_to_gguf.py`; it counts any group whose BF16 scale or bias is not exact in FP16). |
| `q8ctx-ista-IQ3_XXS-exp` | ISTA's, as published (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, IQ3_XXS build, revision `44ffdcf7`. Later revisions changed only the README.) |

Q8_0 stands in for the phone's 8-bit MLX resident weights in both expert rows. The phone keeps those either way, so they are not what this measures.

Earlier rows from the same harness and reference, for context (mean / median KLD):

| Row | Mean / median |
| --- | --- |
| Q8_0 everywhere | 0.122 / 0.0023 |
| ISTA IQ3_XXS, all their tensors (n-gram at Q8_0) | 0.341 / 0.0142 |
| ISTA IQ3_S, all theirs | 0.291 / 0.0100 |
| ISTA IQ3_S experts alone in Q8_0 | 0.281 |
| ISTA IQ2_S, all theirs | 0.476 / 0.0272 |
| ISTA IQ2_S experts alone in Q8_0 | 0.472 |
| unsloth UD-Q4_K_XL (36.2 GB, everything quantized) | 0.166 / 0.0036 |

## Predictions

| Metric | `base-Q8_0` | `q8ctx-phone-mlx-exp` | `q8ctx-ista-IQ3_XXS-exp` |
| --- | --- | --- | --- |
| Mean KLD | 0.122 ± 0.003 (repeat of the old row) | **0.15–0.20** (point 0.175) | **0.32–0.345** (point 0.330) |
| Median KLD | 0.0023 ± 0.0002 | 0.003–0.006 | 0.012–0.016 |
| Same top-1 | 92.4 ± 0.3% | 89.5–91.5% | 85–87.5% |

- **The swap's cost:** ISTA minus phone is **+0.12 to +0.19 mean KLD** (point +0.155). ISTA's experts add roughly 3–5× as much KLD over the Q8_0 base as the phone's do.
- **The pairing:** ISTA's IQ3_XXS experts in a Q8_0 model score at or below their all-theirs file (0.341). The two other builds did: IQ3_S 0.281 vs 0.291, IQ2_S 0.472 vs 0.476.

## Controls

- `base-Q8_0` repeats the old row's 0.1221 to within ±0.003 (same binary, same settings, same tokens).
- The expert file's round-trip check shows **0 differing values** for the sampled experts outside the FP16-inexact groups. Those groups should be under 0.01% of the total.
- The layout check puts the phone's experts at a relative RMS of 0.05–0.12 against BF16, which is the size of 4/5-bit rounding error. That shows the tensors line up.

## Mechanism

- **ISTA's experts:** 3.06 bpw on average, at IQ1_M to IQ3_S per layer. Learned rounding still leaves them at about 3 bits, against 4.5 bpw (gate/up) and 5.5 bpw (down) for the phone's.
- **The phone's experts:** plain round-to-nearest with no importance weighting, but 1.5–2.5 more bits per weight. Each extra bit roughly quarters the weight error.
- **The pairing:** in the IQ3_S build, ISTA's non-experts were better on their own too (in the earlier measurement), not tuned to cancel the experts' error. So taking them away should not hurt the experts.

## What would falsify it

- **The phone's experts:** mean KLD above 0.22, or below 0.14. Above 0.22 would mean MLX round-to-nearest is much worse than the K-quants it was compared with. Below 0.14 would mean expert rounding barely matters at 4–5 bits.
- **ISTA's IQ3_XXS experts:** above 0.36 in Q8_0 context, more than 1.5 sd over their all-theirs file. That would mean the pairing loses quality, and the plan would need ISTA's non-experts too. The phone could not take them without a second resident-weight format.
- **A gap outside +0.10 to +0.21 mean KLD:** the speed-for-quality trade would then be priced wrong in the plan.
- **The controls:** the base row off by more than 0.003, or the round trip showing differences outside the inexact groups. The run would be void.

## What this run does not decide

The user picks the default. This run prices the trade. The speed side is the +35–55% tok/s estimate in `results/benchmark-results-2026-12-08-ios-qwen4-iq-kernels/predictions.md`, still to be measured. Mean KLD against BF16 is not task accuracy. ISTA's model card reports benchmark scores for their full files.
