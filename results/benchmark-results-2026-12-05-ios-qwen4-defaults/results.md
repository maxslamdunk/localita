# Qwen4 standard benchmark at the new defaults on the iPhone 17: results

## First attempt, 24 slots: not run to completion

**Its predictions (the first half of `predictions.md`) are unscored.**

The first run, `short-1` (2026-12-05 15:06 UTC, 24 slots), stopped writing 69 s in
(`short-1-killed.log`). The other three were never launched.

At the time this was read as a locked phone. It was iOS killing the app for lack of memory:
- the 24-slot runs before and after it were killed with about 6.3 GB of memory wired;
- the phone's 16:10 CET report shows the developer daemons (`remoted`) killed for `proc-thrashing`.

The diagnosis is in `…-qwen4-slots16/`, and the fix in `…-qwen4-embedding-off-gpu/`.

## Rerun at 16 slots, embedding table read from the file: all four finished

Scored against "Revised before the rerun" in `predictions.md`. Script: `run.sh`; output:
`run-output.txt`. Logs: `short-1.log`, `medium-1.log`, `short-2.log`, `medium-2.log`, 2026-12-05
18:31–18:59 UTC.

Setup: every default, `--slots 16`, max-new 1024, greedy. Battery 100% and full; `nominal` throughout.

| run | tok/s | `io` ms/tok | `cb1-wait` ms/tok | prefill s | prefill GPU wait s | peak GB | `sys-wired` mean / end, MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short-1 | 3.927 | 117.2 | 112.0 | 7.10 | 1.22 | 1.727 | 5360 / 5335 |
| medium-1 | 3.834 | 121.6 | 116.4 | 13.76 | 4.42 | 1.748 | 5545 / 5432 |
| short-2 | 3.886 | 119.7 | 112.6 | 7.36 | 1.42 | 1.728 | 5379 / 5358 |
| medium-2 | 3.738 | 125.3 | 117.7 | 11.98 | 2.14 | 1.749 | 5379 / 5404 |

Against the first benchmark (`…-qwen4-baseline/`: 24 slots, chunk 256, before the day's changes):

| case | prefill s, baseline → now | tok/s, baseline → now |
| --- | --- | --- |
| short | 11.6 → 7.10–7.36 (**−38%**) | 3.94–4.00 → 3.886–3.927 (−2%) |
| medium | 32.2–32.7 → 11.98–13.76 (**−60%**) | 3.72–3.73 → 3.738–3.834 (+2%) |

Prefill gained the most: the matrix units, read overlap, chunk 1024 and the warm-up. Decode is level
with the morning. Two early reads gained 14.4% at 24 slots, and moving to 16 slots and this build took
that back. This build decoded about 5.6% slower than the morning's at equal settings
(`…-qwen4-early-read-n3/results.md`).

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | short tok/s 3.65–4.05 | 3.927, 3.886 | **Hit** |
| 2 | medium tok/s 3.5–4.05 | 3.834, 3.738 | **Hit** |
| 3 | short prefill 6.5–8.0 s | 7.10, 7.36 | **Hit** |
| 4 | medium prefill 11.5–15.0 s | 13.76, 11.98 | **Hit** |
| 5 | peak 1.72–1.76 GB | 1.727–1.749 | **Hit** |
| 6 | wired mean 5.25–5.50 GB | 5.36–5.38, but medium-1 5.545 | **Miss**, one run, from another process (below) |
| 7 | no kill, no new `JetsamEvent` | none; newest report is 17:15 CET | **Hit** |
| control | texts `ad431fad…` / `e870dcf7…` | identical in all four | **Hit** |
| control | hit rate, bytes/token, prefill reads | 62.04% / 59.23%; 293.70 / 304.35 MiB; 4,616 / 6,925 reads | **Hit**, exact |

Not falsified.

## The wired spike in medium-1

At 640 tokens (181 s), phone-wide wired memory read **6.20 GB**, up from 5.39 GB at 512 tokens. File
cache fell from 1.00 to 0.51 GB. It was back to 5.43 GB at the end.
- The app's footprint rose only 13 MB in that time (1.728 → 1.741 GB).
- So another process briefly wired about 0.8 GB.
- The app was not killed. Earlier today, kills came at 6.31–6.45 GB.

So the headroom that `…-qwen4-embedding-off-gpu/` put at about 0.9 GB can shrink to about 0.1–0.25 GB
while the system does its own work. 16 slots with the table read from the file finished 11 of 11 runs
today, but this is not a wide margin. If kills come back in use, the next lever is a smaller
resident file (4-bit resident layers, about −1.5 GB, a quality trade).
