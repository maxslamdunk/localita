# Qwen4 prefill chunk 256 against 1024 on the iPhone 17: results

Scored against `predictions.md`. Logs: `c256-1.log`, `c1024-1.log`, `c1024-2.log`, `c256-2.log`
(2026-12-05 05:47–06:07 UTC). Script: `run-ab.sh`.

## Result: kept; the default becomes 1024

| run | chunk | prefill s | prefill `io` s | prefill GPU wait s | experts read | peak footprint | decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c256-1 | 256 | 28.17 | 21.10 | 5.74 | 11,648 | 2.088 GB | 3.290 |
| c1024-1 | 1024 | 14.64 | 8.69 | 5.03 | 6,925 | 2.303 GB | 3.391 |
| c1024-2 | 1024 | 12.35 | 9.17 | 2.21 | 6,925 | 2.304 GB | 3.264 |
| c256-2 | 256 | 17.54 | 14.21 | 2.46 | 11,648 | 2.088 GB | 3.689 |

Setup:
- `medium-review`, 438 prompt tokens, 128 new tokens, greedy.
- Warm-up `read`, read overlap and matrix units on, 24 slots.
- Every run at `nominal`, battery 100% and full.
- Text identical in all four runs (`0749f862…`).

Results:
- **Experts read −40.5%** (11,648 → 6,925): exact, and the figure to quote.
- **Prefill time:** 22.86 → 13.50 s on the means, −9.4 s. The pairs differ a lot:
  - c256-1 ran with slow storage (21.1 s of `io` for the reads c256-2 did in 14.2 s);
  - c1024-1 and c256-1 both had a long GPU wait (5.0–5.7 s against 2.2–2.5 s).
- Against the good-state pair (c256-2, c1024-2): **17.54 → 12.35 s (−5.2 s, −30%)**.
- **Peak footprint +215 MB**, whatever the prompt's length, because scratch is sized from the cap:
  about 280 KB per token of cap.

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | experts read 6,300–7,600 | 6,925 (−40.5%) | **Hit** |
| 2 | prefill `io` 7.9–9.5 s | 8.69, 9.17 | **Hit** |
| 3 | GPU wait −0 to −2.5 s | −0.48 (means), noisy | **Hit** |
| 4 | prefill −5 to −9 s | −9.4 (means); −5.2 (good-state pair) | **Miss on the mean** (slow c256-1), hit on the clean pair |
| 5 | peak footprint +130 to +200 MB | +215 MB | **Miss**: about 280 KB a token, not 200 |
| control | decode tok/s ±8% | 3.49 → 3.33 (means, −4.6%) | **Hit** |
| control | each arm reproduces its text | yes; the arms also matched each other | **Hit** |

**Not falsified:** reads fell more than 25%, and the footprint rose less than 300 MB.

## Default

The runtime's and the app's default chunk becomes 1024, as Gemma's is on iOS.
- A prompt up to 1024 tokens now runs in one chunk. With the 2048-token context, any prompt takes at
  most two.
- The cost is +215 MB, unconditional, against a resting footprint of about 2.1 GB. That leaves plenty
  of room under the ~4.3 GB budget.
- 2048 would cost about +500 MB more and help only prompts of 1025–2048 tokens. It is not measured.
