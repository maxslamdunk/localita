# Qwen4 embedding table out of the GPU buffer, on the iPhone 17: results

Scored against `predictions.md`. Script: `run.sh`; its output is `run-output.txt`.

Logs, 2026-12-05, 17:26–18:22 UTC:
- `check.log`;
- the A/B: `a-1.log`, `b-1.log`, `b-2.log`, `a-2.log`;
- the stability runs: `medium-1.log`, `short-3.log`, `medium-2.log`.

## Result: kept. Wired memory −0.52 GB, output identical, no kill in 7 runs

Every run: 16 slots, every other default, max-new 1024, greedy; battery 100% and full; `nominal` throughout.
A reads the table with `pread`; B (`--qwen4-embed-gpu`) keeps it in the GPU buffer. `sys-wired` is the
phone-wide wired memory, averaged over each run's `mem tokens=…` and `mem end` lines.

| run | layout | tok/s | `io` ms/tok | `cb1-wait` ms/tok | prefill s | peak GB | `sys-wired` mean / end, MB | warm-up bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a-1 | A | 3.738 | 125.7 | 114.4 | 7.37 | 1.737 | 5399 / 5381 | 2,522,972,160 |
| b-1 | B | 3.918 | 117.4 | 112.5 | 7.06 | 1.730 | 5896 / 5877 | 3,031,531,520 |
| b-2 | B | 3.938 | 116.0 | 111.9 | 10.19 | 1.722 | 5875 / 5872 | 3,031,531,520 |
| a-2 | A | 3.946 | 116.3 | 112.8 | 6.86 | 1.737 | 5334 / 5324 | 2,522,972,160 |
| medium-1 | A | 3.915 | 118.4 | 115.1 | 12.13 | 1.749 | 5404 / 5429 | 2,522,972,160 |
| short-3 | A | 3.829 | 121.8 | 113.2 | 7.64 | 1.727 | 5354 / 5336 | 2,522,972,160 |
| medium-2 | A | 3.788 | 124.3 | 116.9 | 14.37 | 1.748 | 5384 / 5364 | 2,522,972,160 |

- Short runs: 74 prompt tokens, 524 new, hit rate 62.04%, decode 293.70 MiB/token, early-read precision
  0.480, 4,616 prefill reads (8,366.5 MiB), in every run of both layouts.
- Medium runs: 438 prompt tokens, 714 new, hit rate 59.23%, 304.35 MiB/token, precision 0.520, 6,925
  prefill reads (12,551.6 MiB).
- The check matches the last one exactly: prefill top-1 4/4, decode top-1 92/96, worst layer rel 0.349 at
  layer 23, router 0.9879.

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | wired −0.45 to −0.55 GB | means 5,367 (A) against 5,886 MB (B): **−519 MB**; at the end −522 | **Hit** |
| 2 | peak +1 to +4 MB | +11.0 MB (1.737 against 1.726 GB) | **Miss**, small. short-3 (A) peaked at 1.727, inside B's range, so most of it is run-to-run spread. |
| 3 | tok/s within ±4% | 3.842 against 3.928: **−2.2%** | **Hit** |
| 4 | short prefill within ±0.3 s | 7.12 against 8.63 s. b-2's GPU wait was 4.05 s against 1.08–1.40 in the other short runs, the known whole-run GPU swing. Without b-2: +0.06 s. | **Not scorable**; prefill reads are identical |
| 5 | no kill in 7 runs, no `JetsamEvent` | 7 of 7 finished; the newest report is 17:15 CET, from the 16-slot run | **Hit** |
| 6 | warm-up −508,559,360 B | 2,522,972,160 | **Hit**, exact |
| control | check identical | identical | **Hit** |
| control | text `ad431fad…` / `e870dcf7…` | identical in all 7 | **Hit** |
| control | hit rate and bytes/token unchanged | identical | **Hit** |

Not falsified.

## What it means

- **About 0.5 GB of headroom, not a guarantee.** Wired memory stayed at 5.32–5.43 GB through every run.
  The kills earlier today came at 6.31–6.45 GB wired, and the one at 07:20 at 5.41
  (`…-qwen4-slots16/results.md`). So 16 slots with this layout sits about 0.9 GB under the usual kill
  line. That is about the same as the 07:20 case, which `proc-thrashing` killed on other grounds.
- Seven clean runs are a small sample. Two runs at the old layout (B) also finished this time. The kills
  depended on what else the phone was doing.
- **The medium runs at A were faster than 16 slots' medium-1**: 3.915 and 3.788 against 3.515. That is
  one run against two, and the A/B shows no speed effect, so it is not attributed to the change.
- At 24 slots the new layout should wire about 5.4 + 0.61 ≈ 6.0 GB, close to the kill line. 16 slots stays
  the setting for 8 GB phones.
- **No other resident tensor can leave the buffer this way.** The embedding is the only table a token
  reads one row of. The rest of `model_weights.bin` (lm_head 508.6 MB, DeltaNet projections 1.0 GB,
  attention, hyper-connections, shared experts) is read whole on every token. The next large saving
  would be 4-bit resident layers, about 1.5 GB, which is a quality trade.
