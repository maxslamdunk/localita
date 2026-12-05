# Qwen4 early expert read, 3 reads against 2, on the iPhone 17: results

Scored against `predictions.md`. Script: `run-ab.sh`.

Logs:
- `ab-n2-1.log`, `ab-n3-1.log`, `ab-n3-2.log`, `ab-n2-2.log`: the A/B (2026-12-05, 12:52–13:19 and 14:59 UTC).
- `n2-1.log`: the first try at 06:12 UTC, on the build before the warm-up and chunk
  1024 became defaults. It stopped after one run: iOS killed the second run for lack of memory
  (`JetsamEvent` 07:20 CET, `proc-thrashing`), which was read at the time as a locked phone.
- `ab-n2-2-stalled-disconnect.log`, `ab-n2-2-stalled-suspended.log`: the first two tries at the last run.
  Both stopped because iOS killed the app for lack of memory (`JetsamEvent` 14:20 and 15:41 CET,
  `vm-pageshortage`, see `…-qwen4-slots16/results.md`): 65 s in (13:17 UTC) and 105 s in (14:38 UTC).
  At the time they were read as the phone dropping off the Mac and the app being suspended. Neither
  is scored; the last run was redone at 14:59.

## Result: dropped; 2 reads per layer stays the default

| run | N | tok/s | `io` ms/token | `cb1-wait` ms/token | early reads | used | decode MiB/token | hit rate | thermal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n2-1 | 2 | 4.159 | 98.9 | 113.7 | 40,872 | 16,080 | 255.38 | 70.76% | nominal → nominal |
| n3-1 | 3 | 3.523 | 104.6 | 128.4 | 61,308 | 20,453 | 310.94 | 70.76% | nominal → fair |
| n3-2 | 3 | 3.550 | 102.4 | 126.9 | 61,308 | 20,453 | 310.94 | 70.76% | nominal → fair |
| n2-2 | 2 | 4.183 | 97.8 | 113.9 | 40,872 | 16,080 | 255.38 | 70.76% | nominal → nominal |

Setup:
- `short-explanation`, 74 prompt tokens, 524 new tokens to end of turn, greedy.
- Every default of this build: 24 slots, GEMV on, warm-up `read`, prefill overlap, matrix units,
  chunk 1024.
- Battery 100%, charging. Per token means per generated token.

Means:
- **N = 3 against N = 2: −15.2% tok/s** (3.537 against 4.171).
- `io` +5.2 ms per token; `cb1-wait` +13.9 ms per token.
- Bytes/token +55.56 MiB (+21.8%).
- The third read is right 21.4% of the time ((20,453 − 16,080) / 20,436).

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | third read's precision 0.20–0.32 | 0.214 | **Hit**, at the low end |
| 2 | tok/s −5 to +6% | −15.2% | **Miss**, three times the low end |
| 3 | bytes/token +50 to +56 MiB | +55.56 | **Hit** |
| control | text identical | `ad431fad…` in all four | **Hit** |
| control | hit rate identical | 70.76% in all four | **Hit** |
| control | prefill unchanged | 10.37–10.54 s, `io` 5.90–6.01 s, 4,616 reads in all four | **Hit** |

**Not falsified:** the text and hit rate held, and the precision stayed inside 0.15–0.40. The speed
prediction missed.

## Why the third read costs this much

The window arithmetic in the prediction was right about the size: the idle window is about 2.85 ms per
layer (`cb1-wait` 113.8 ms over 40 layers), and three reads take about 3.75 ms. What it got wrong was
where the overrun lands.

- **`io` rose 5.2 ms per token.** About 0.13 ms per layer of the third read runs past the window, and
  the layer's foreground reads wait behind it.
- **`cb1-wait` rose 13.9 ms per token, and that was not predicted.** `cb1-wait` covers only GPU work:
  attention, router and shared expert. The early reads run during it on another thread. So a third
  read in flight slows the GPU work beside it, or delays the CPU's wake-up when the GPU work completes.
  Which of these it is was not measured.
- The `fair` thermal state in both N = 3 runs costs a few percent at most (`serious` costs ~12% on
  Gemma). It cannot explain −15%.

## An aside: this build decodes about 5.6% slower than the one before it

The first try at this A/B (`n2-1.log`) ran N = 2 on the build before the warm-up and
chunk 1024 became defaults. The text, hit rate and bytes/token were identical, but:

| build | tok/s | `io` ms/token | `cb1-wait` ms/token | peak |
| --- | --- | --- | --- | --- |
| chunk 256, no warm-up (06:12 UTC) | 4.418 | 89.0 | 112.0 | 2.130 GB |
| chunk 1024, warm-up `read` (both runs here) | 4.159 / 4.183 | 98.9 / 97.8 | 113.7 / 113.9 | 2.335 GB |

Nearly all of the difference is `io` at identical bytes. Expert reads skip the file cache
(`F_NOCACHE`), so the file cache serving fewer misses can't explain it. The likely cause is memory pressure from the extra 205 MB of chunk 1024. A first guess was that
the mmapped resident weights get evicted and paged back in. The kill reports in `…-qwen4-slots16/`
show those weights stay wired, so that is not it: the pressure falls on the rest of the system
instead (compressor, other processes). This is n = 1 against
2, at different times of day. The chunk A/B's 128-token decode could not see an effect this size. A decode A/B of chunk 256
against 1024 at full length would settle it.
