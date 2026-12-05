# Qwen4 prefill projections on the matrix units on the iPhone 17: results

Scored against `predictions.md`.

Logs:
- `off-1.log`, `on-1.log`, `on-2.log`, `off-2.log`: the A/B, 2026-12-05 05:10–05:28 UTC.
- `off-profile.log`, `on-profile.log`: profiled, not quoted as speed.
- `check-mpp.log`: the layer check with the matrix units on.
- `baseline-profile.log`: the cold baseline the predictions used.

Script: `run-ab.sh`.

## Result: kept, on by default

| run | matrix units | prefill s | prefill `io` s | prefill GPU wait s | experts read | decode tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| off-1 | off | 25.06 | 14.41 | 9.76 | 11,652 | 3.329 |
| on-1 | on | 17.86 | 14.64 | 2.40 | 11,648 | 3.375 |
| on-2 | on | 18.33 | 14.97 | 2.50 | 11,648 | 3.317 |
| off-2 | off | 24.85 | 14.51 | 9.47 | 11,652 | 3.520 |

Setup:
- `medium-review`, 438 prompt tokens, 32 new tokens, greedy.
- Warm-up `read`, prefill read overlap on, 24 slots.
- Every run at `nominal`, battery 100% and full.

Results:
- **Prefill −7.1 s (−28.5%)**, 24.96 → 18.10 s.
- **GPU wait −7.2 s**, 9.62 → 2.45 s.
- Text was identical across both arms over 32 tokens (`856261dc…`). Over the 524 tokens of the short
  case it was not: the 3-read A/B's first run, which had the matrix units on, wrote a different text
  from the early-read A/B (`ad431fad…` against `77acf4a3…`).

### Profiled prefill GPU time

| block | off | on | predicted |
| --- | --- | --- | --- |
| deltanet | 4.534 | 0.497 | 1.5–3.0 |
| routed | 3.403 | 3.712 | ±10% |
| hc | 1.773 | 0.239 | 0.5–1.2 |
| full-attn | 1.424 | 0.411 | 0.5–1.0 |
| router | 0.771 | 0.371 | 0.25–0.8 |
| shared | 0.553 | 0.058 | 0.15–0.4 |
| ple | 0.111 | 0.025 | |
| **total** | **12.579** | **5.324** | |

The routed experts, which do not use the kernel, are now 70% of prefill's GPU time. With the read
overlap, most of that runs under the reads.

### Quality gate (`check-mpp.log`, 4 prompts, against the reference dumps)

| | matrix units on | off (`…-qwen4-gemv/check-gemv.log`) |
| --- | --- | --- |
| prefill top-1 | 4/4 | 4/4 |
| decode teacher-forced top-1 | 92/96 | 93/96 |
| worst layer relative error | 0.349 at layer 23 | 0.349 at layer 23 |
| router agreement | 0.9879 | 0.9896 |
| final logits relative error, per prompt | 0.159 / 0.333 / 0.00065 / 0.191 | 0.093 / 0.366 / 0.00065 / 0.113 |

The third prompt is shorter than 16 tokens, so it never uses the kernel. Of the other three, the
logits moved further from the reference on two and closer on one. Top-1 held everywhere except one
decode step.

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | deltanet 1.5–3.0 s | 0.497 | **Miss, faster**: the scan is a small part of the block |
| 1 | hc 0.5–1.2 s | 0.239 | **Miss, faster** |
| 1 | full-attn 0.5–1.0 s | 0.411 | **Miss, faster** |
| 1 | shared 0.15–0.4 s | 0.058 | **Miss, faster** |
| 1 | router 0.25–0.8 s | 0.371 | **Hit** |
| 1 | routed ±10% | +9.1% | **Hit** |
| 2 | GPU wait −3.0 to −6.5 s | −7.17 | **Miss, larger** |
| 3 | `io` ±5% | +2.6% | **Hit** |
| control | experts read ±1% | −0.03% | **Hit** |
| control | decode tok/s ±8% | −2.3% (means) | **Hit** |
| gate | prefill top-1 4/4, decode ≥ 90/96, worst layer ≤ 0.52 | 4/4, 92/96, 0.349 | **Pass** |

**Not falsified.**

The ranges assumed the matrix units would be several times faster than the scalar matmul, as for
Gemma's routed experts (5.4×). They were 7–10× faster here. The scalar T-token kernel was slower than
assumed.
