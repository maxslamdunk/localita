# Qwen4 at 16 expert-cache slots on the iPhone 17: results

Scored against `predictions.md`. Script: `run.sh`.

Logs:
- `short-1.log`, `medium-1.log`, `short-2.log` (2026-12-05, 15:47–16:07 UTC);
- `medium-2-killed.log` (16:13 UTC), cut off when iOS killed the app.

## Result: falsified; 16 slots is not enough on its own

| run | tok/s | 24 slots | hit rate | decode MiB/token | `io` ms/token | peak | prefill s | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short-1 | 3.831 | 4.159 / 4.183 | 62.04% | 293.70 | 121.4 | 1.722 GB | 10.90 | finished |
| medium-1 | 3.515 | 3.26–3.39 (128 tok) | 59.23% | 304.35 | 138.3 | 1.742 GB | 12.35 | finished |
| short-2 | 4.051 | 4.159 / 4.183 | 62.04% | 293.70 | 111.7 | 1.721 GB | 10.72 | finished |
| medium-2 | — | — | — | — | — | — | — | **killed** at 175 s |

Setup:
- Every default of the installed build, `--slots 16`, max-new 1024, greedy.
- Battery 100% and full; `nominal` throughout.
- Short: 74 prompt tokens, 524 new. Medium: 438 prompt tokens, 714 new (medium-1).
- Text: short `ad431fad…` in both runs, the same as at 24 slots. Medium `e870dcf7…`; medium-2's text up to
  the kill is a prefix of medium-1's.

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | no memory kill | medium-2 killed, `proc-thrashing` | **Miss; falsified** |
| 2 | peak −0.55 to −0.65 GB | −0.614 GB (short) | **Hit** |
| 3 | short hit rate 57–64% | 62.04% | **Hit** |
| 4 | short tok/s 3.3–3.9 | 3.831 / 4.051, mean 3.941 (−5.5%) | **Miss**, slightly faster than the range |
| 5 | bytes/token +45 to +80 MiB | +38.32 | **Miss**, lower |
| 6 | prefill within ±0.8 s | short +0.2 to +0.5 s; medium 12.35 s, inside 24's 12.35–14.64 | **Hit** |
| 7 | medium tok/s 2.9–3.6 | 3.515 | **Hit** |
| control | prefill reads unchanged | 4,616 short and 6,925 medium, as at 24 | **Hit** |
| control | short text `ad431fad…` | identical | **Hit** |

**Why the cost was smaller than predicted.** The early read got more useful as the cache shrank. Itsprecision rose from 0.393 to 0.480 (19,614 used against 16,080). The guesses are the same, but more
of them now land on experts the smaller cache has not kept. So foreground reads rose to 84 per token
(predicted 85–100), and bytes/token rose by less. Each foreground read cost 1.33–1.45 ms against
1.56 at 24 slots, as the "less pressure" half of prediction 4 expected.

## Why the app is still killed: the resident weights are wired

The phone's `JetsamEvent` reports from today, times in CET (UTC+1), page counts × 16 KB:

| report | slots | app footprint | wired | file-backed | free | reason |
| --- | --- | --- | --- | --- | --- | --- |
| 07:20 | 24 (chunk 256) | 1.89 GB | 5.41 GB | 1.42 GB | 0.47 GB | `proc-thrashing` |
| 14:20 | 24 | 2.33 GB | 6.45 GB | 0.30 GB | 0.05 GB | `vm-pageshortage` |
| 15:41 | 24 | 2.32 GB | 6.31 GB | 0.31 GB | 0.04 GB | `vm-pageshortage` |
| 16:10 | (app already gone) | — | 1.27 GB | 1.38 GB | 5.17 GB | — |
| 17:15 | **16** | 1.73 GB | **6.35 GB** | 0.59 GB | 0.06 GB | `proc-thrashing` |

- **The 3.03 GB of resident weights are not evictable while the app runs.** `…-qwen4-slots/results.md`
  called them "clean file-backed memory that iOS may evict at any time". The reports say otherwise:
  - wired memory is 1.27 GB without the app;
  - with the app it is about 6.3 GB, roughly its footprint plus the whole resident file.
  The resident file is wrapped in `MTLBuffer`s that the GPU reads on every token, and iOS wires them
  while the GPU uses them.
- **Fewer slots did not lower wired memory at the kill:** 6.35 GB at 16 slots against 6.31–6.45 at 24.
  The 0.6 GB that 16 slots freed went to other processes before the kill: an Apple Intelligence
  inference service at 164 MB and WhatsApp at 97 MB. Then the phone ran short again.
- With about 6.3 GB wired out of 8 GB, the rest of iOS has about 1.2 GB of pageable memory. The
  compressor thrashes, and iOS kills the largest process.
- Gemma fits because its resident file is 1.26 GiB: at 24 slots it wires about 4.6 GB in all.

## Side effect: the Mac loses the phone

Each kill under this pressure also takes out the developer-tools daemons. At 17:15 `dtfileserviced`
crashed at launch with "Library not loaded: …/DTRemoteServices.framework" (errno 6). The developer
disk image had been unmounted under pressure. Until the phone restarts, every `devicectl` call fails
with "The developer disk image could not be mounted". Earlier results files read this as a locked
phone; it was a memory kill each time.

## What follows

- 16 slots costs about 5.5% on short and frees 0.6 GB. It is the better setting on 8 GB phones even
  so, but it does not make the app reliable.
- Lowering the wired total meaningfully needs a smaller resident file. 4-bit resident layers would
  save about 1.5 GB. That is a quality trade to measure (`AGENTS.md`, "What is open").
- The standard benchmark at the new defaults (`…-qwen4-defaults/`) was not run to completion. Its short run was killed at about 15:07 UTC, before this diagnosis.
