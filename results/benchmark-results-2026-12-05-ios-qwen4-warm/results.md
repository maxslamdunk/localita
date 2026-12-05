# Qwen4 resident-weight warm-up on the iPhone 17: results

Scored against `predictions.md`. Logs: `none-1.log`, `read-1.log`, `forward-1.log`, `forward-2.log`,
`read-2.log`, `none-2.log` (the A/B, 2026-12-05 03:24–03:53 UTC). Script: `run-ab.sh`.

Also kept, not scored:
- `stalled-none-1.log`: the first attempt's none run, 01:45 UTC. That attempt stopped after it because
  the phone locked: launches on a locked phone fail without a log. Its numbers match none-1's.
- `diag-read.log`: a one-pass check of `read`, `--max-new 8`, run just before the A/B.

## Result: `read` goes into the app

| run | warm-up s | pass 1 prefill s | pass 1 GPU wait s | pass 1 `io` s | pass 1 misses | pass 2 prefill s | pass 2 GPU wait s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none-1 | 0 | 8.78 | 4.60 | 4.06 | 3157 | 5.76 | 1.46 |
| read-1 | 1.73 | 5.97 | 1.91 | 3.97 | 3157 | 5.41 | 1.41 |
| forward-1 | 3.89 | 5.53 | 1.45 | 3.97 | 3083 | 5.22 | 1.40 |
| forward-2 | 4.16 | 5.54 | 1.46 | 3.98 | 3083 | 5.74 | 1.51 |
| read-2 | 1.76 | 6.25 | 2.09 | 4.05 | 3157 | 5.39 | 1.44 |
| none-2 | 0 | 8.78 | 4.60 | 4.07 | 3157 | 5.20 | 1.38 |

All runs were at `nominal`, battery 100% and full, 24 slots, GEMV on, greedy, the 35-token default
prompt, 32 new tokens per pass. The text was identical in all twelve passes (`a6882b6c…`).

- **`read`** removes 2.6 of the 3.2 s penalty for 1.75 s of reading at load.
- **`forward`** removes all of it for 4.0 s at load.
- Counting the warm-up, the first prompt is ready after 8.78 s (none), 7.85 s (read) or 9.5 s
  (forward), measured from the load.
- In the app the warm-up runs while the user is still typing, so what they feel is the prefill itself:
  8.78 → 5.97–6.25 s with `read`.

`read` goes in, as the predictions decided beforehand: it costs no GPU work and no expert reads, and it
stops between 8 MiB chunks when a load is cancelled. The 0.5–0.6 s that only `forward` removes is the
open question below.

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | `read`: warm-up 1.4–2.6 s | 1.73, 1.76 | **Hit** |
| 1 | `read`: pass 1 GPU wait 1.4–1.9 s, within 0.5 s of pass 2 | 1.91, 2.09; 0.50 and 0.65 above pass 2 | **Miss, narrowly**: about 0.5 s of the penalty is not page-in |
| 1 | `read`: pass 1 prefill 5.4–6.1 s | 5.97, 6.25 | **Hit / miss** |
| 2 | `forward`: warm-up 2.5–4.5 s | 3.89, 4.16 | **Hit** |
| 2 | `forward`: pass 1 GPU wait 1.4–1.9 s | 1.45, 1.46 | **Hit** |
| 3 | `none`: pass 1 GPU wait 4.2–5.2 s | 4.60, 4.60 | **Hit** |
| control | prefill `io` 3.8–4.3 s | 3.72–4.21 in every pass; pass 1 3.97–4.07 | **Hit** |
| control | pass 1 misses: 3157 for none and read, up to 320 fewer for forward | 3157, 3157; forward 3083 (74 fewer) | **Hit** |
| control | decode tok/s ±8% across arms | 3.66–4.00 | **Hit** |
| control | text identical | identical | **Hit** |

**Not falsified:** `read` left pass 1's GPU wait at 1.91–2.09 s, under the 3.0 s line.

## What it says

- **H1 is most of it.** Reading the 3.03 GB file sequentially takes 1.75 s (1.73 GB/s). The GPU's first
  touch of the cold mapping costs about 3.2 s, about 0.95 GB/s.
- **H2 is the rest.** About 0.5–0.6 s remains when every page is already in the file cache, and only a
  real forward removes it. That is a cost of the GPU's first use of the buffer, of the pipelines, or of
  both.
- The file cache does not keep the file from one process to the next, 5 minutes apart. The penalty
  returned in full in none-2.

## Open

- `read` followed by `forward` might cost about 1.75 s plus a short forward, and remove the whole
  penalty. Untested.
