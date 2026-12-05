# Qwen4 prefill read overlap on the iPhone 17: results

Scored against `predictions.md`. Logs: `off-1.log`, `on-1.log`, `on-2.log`, `off-2.log`
(2026-12-05 04:47–05:05 UTC). Script: `run-ab.sh`.

## Result: kept, on by default

| run | overlap | prefill s | prefill `io` s | prefill GPU wait s | experts read | decode tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| off-1 | off | 29.66 | 14.53 | 14.26 | 11,652 | 3.525 |
| on-1 | on | 25.36 | 14.85 | 9.59 | 11,652 | 3.514 |
| on-2 | on | 24.94 | 14.68 | 9.36 | 11,652 | 3.533 |
| off-2 | off | 36.95 | 18.35 | 17.15 | 11,652 | 2.955 |

Setup:
- `medium-review`, 438 prompt tokens, 32 new tokens, greedy.
- Warm-up `read`, matrix units off in both arms, 24 slots.
- Every run at `nominal`, battery 100% and full.
- Text identical in all four runs (`856261dc…`).

**off-2 ran in a slow state of the whole phone.** Its storage was slower (`io` +26% on the same
reads), its decode was 16% slower, and its GPU wait was longer. The overlap is not involved in either
of the first two.

Two comparisons:
- **Against off-1:** prefill **−4.3 to −4.7 s (−15%)**, GPU wait −4.7 to −4.9 s.
- **Against the mean of both off runs,** −8.2 s, which overstates it.

The matrix-unit A/B ran right after with the overlap on in both arms. Its off arms reproduce this
on arm: GPU wait 9.43–9.76 s, prefill 24.60–25.06 s.

## Scoring

| # | prediction | outcome (against off-1) | verdict |
| --- | --- | --- | --- |
| 1 | GPU wait −2.8 to −4.0 s | −4.67 to −4.90 | **Miss, larger** |
| 2 | `io` −3 to +8% | +1.0 to +2.2% | **Hit** |
| 3 | prefill −2.6 to −4.2 s | −4.30 to −4.72 | **Miss, larger** |
| control | experts read identical | 11,652 in all four | **Hit** |
| control | text identical | identical | **Hit** |
| control | decode tok/s ±8% | on-1 and on-2 within 0.5% of off-1; off-2 −16% (the slow state) | **Hit**, against off-1 |

**Not falsified.**

## Why the saving beat the routed GPU time

The prediction allowed at most the routed GPU time (3.4–3.9 s, profiled) plus 0.5 s of handoff.
The saving was 4.7–4.9 s.

The likely reason is the GPU's clock. Without the overlap the GPU sits idle for each tile's ~10 ms of
reads, 1,574 times, and each tile then starts on a GPU that has dropped its clock. With the overlap it
gets work while the reads run.

This is not measured. A profiled run cannot separate it, because profiling changes the waits.
