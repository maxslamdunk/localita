# Qwen4 one-token int8 GEMV on the iPhone 17: results

Scored against `predictions.md`. Logs: `A1.log`, `B1.log`, `B2.log`, `A2.log` (the A B B A runs),
`A-profile.log`, `B-profile.log` (profiled, not quoted as tok/s), `check-gemv.log` (the layer check with
the GEMV on). Script: `run-ab.sh`.

## Result: kept, on by default

| run | arm | tok/s | `cb1-wait` ms/forward | `io` ms/forward | hit rate | prefill s | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | matmul | 3.002 | 172.6 | 122.4 | 70.43% | 9.39 | 223 |
| B1 | GEMV | 3.983 | 109.9 | 123.2 | 69.64% | 8.91 | 181 |
| B2 | GEMV | 3.919 | 112.4 | 124.4 | 69.64% | 9.04 | 181 |
| A2 | matmul | 2.666 | 204.9 | 125.1 | 70.43% | 8.89 | 223 |

All runs were at `nominal`, 24 slots, greedy, the harness's default 35-token prompt, max-new 256.

- **Decode: +39.4% tok/s** in the A/B (A mean 2.834, B mean 3.951).
- **`cb1-wait`: −77.6 ms per forward** (188.7 → 111.2).
- Against the pre-A/B run of the same matmul code (3.408 tok/s, `cb1-wait` 140 ms, the slots sweep's
  24-slot run), the gain is +16% and −29 ms.

### Why the two comparisons disagree

The A arm drifted slower through the session: 3.41 tok/s at 23:54, then 3.00, then 2.67, with the
thermal state reported `nominal` throughout.

- That is the whole-run GPU speed variation `AGENTS.md` warns about (up to ~40% between runs).
- The A arm is GPU-bound, so it shows the swing. The B arm spends less of each token on the GPU and
  barely moved (3.98, 3.92).
- So the size of the effect lies between +16% and +39%, depending on which GPU state is called normal.
  Its direction is not in doubt: both B runs beat every A run, including the earlier one.

## Profiled GPU time per decode forward

| block | baseline (12-04, 137.4 total) | A profiled | B profiled | B vs A | B vs baseline | predicted |
| --- | --- | --- | --- | --- | --- | --- |
| deltanet | 46.4 | 76.7 | 28.3 | −63% | −39% | −40 to −60% |
| head | 24.0 | 38.2 | 11.0 | −71% | −54% | −40 to −65% |
| hc | 22.1 | 36.2 | 11.2 | −69% | −49% | −20 to −45% |
| routed | 22.3 | 27.7 | 27.0 | −3% | +21% | ±10% |
| full-attn | 12.6 | 21.3 | 8.7 | −59% | −31% | −35 to −60% |
| shared | 7.4 | 12.5 | 3.9 | −69% | −47% | −25 to −55% |
| router | 1.5 | 2.51 | 1.58 | −37% | +5% | ±10% |
| **total** | **137.4** | **216.3** | **92.4** | **−57%** | **−33%** | |

The A profile ran in the same slow GPU state as A1 and A2. Measured against it, every block the change
touches fell 59–71%, and the routed experts, which it does not touch, stayed level. That is the clean
control. The router's −37% is unexplained; it runs no 8-bit projection.

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | per-block GPU falls as tabled | Against same-session A: all above their ranges, routed level. Against the earlier baseline: deltanet −39% and full-attn −31% just short of the range, hc above it, routed +21%. | **Hit on direction; size outside the range both ways.** The baseline was taken in a faster GPU state. |
| 2 | `cb1-wait` −35 to −65 ms | −77.6 ms (A/B), −29 ms (vs baseline) | **Miss**, larger in the A/B and smaller against the baseline |
| 3 | tok/s +12 to +28% | +39.4% (A/B), +16% (vs baseline) | **Miss** in the A/B (larger), inside the range against the baseline |
| 4 | prefill unchanged ±5% | `io` 4.09 → 4.02 s (−1.7%), GPU wait 4.91 → 4.83 s (−1.5%) | **Hit** |
| control | `io` ±8%, hit ±1 point | `io` 123.8 → 123.8 ms; hit 70.43 → 69.64% (−0.79 points) | **Hit** |
| control | layer check: prefill top-1 all, decode top-1 ≥ 45/48 | 4 prompts: prefill 4/4, decode 93/96 (the matmul's 2-prompt check: 2/2, 46/48); router 0.9896 both; worst layer rel 0.349 at 23 (0.347 before) | **Hit** |

**Not falsified:** deltanet fell at least 25%, `cb1-wait` fell at least 20 ms, and decode top-1 stayed
at least 44/48.

The A/B's main lesson is about the record, not the kernel: a single A-arm run is not enough of a baseline
for this model on this phone. With roughly 40% of a token GPU-bound, GPU speed state now moves tok/s by
more than this change's prediction band.

## Text

Greedy text differs between arms (A: 223 tokens, SHA-256 `803f1282…`; B: 181 tokens, `7e4ea8b1…`), as
the prediction allowed, because the summation order changed. Each arm reproduced its own text exactly
across its runs.

## What is next

`cb1-wait` (111 ms) and `io` (124 ms) are now about level. The GPU's largest block is the routed experts
(27 ms), then deltanet (28 ms across 30 layers).
