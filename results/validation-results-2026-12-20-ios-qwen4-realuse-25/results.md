# Results: Qwen4 real use at 25 slots, run 1 (iPhone 17, 2026-12-20)

**Verdict: no kill and no panic, but the agreed memory limits were missed.**
Phone-wide wired reached 6.28 GB, with 8 of 92 samples above 5.6 GB, and free
memory fell under 100 MB in 27 samples. The second run was dropped in favour
of a counters-first investigation:
[`../validation-results-2026-12-20-ios-memory-counters/`](../validation-results-2026-12-20-ios-memory-counters/).

## Setup

- iPhone 17, 8 GB, iOS 26.6; build 10 (CFBundleVersion 10), Release, from
  `c24cc24`, installed over the app. It has the autorelease pool per Qwen4
  forward and the app's memory log (`a8e93e2`).
- The app, not the harness: Qwen4 format 2.0, the app's own settings. The
  slot setting is at its default; `slots=25` (i-quant slots per layer) on
  every line. Context 8,192.
- The user drove it by hand, from the steps in the control chat: a new Qwen4
  chat, a ~1,500-word essay, the phone locked mid-answer, the Photos app
  scrolled for ~30 s, then "continue with another 1,500 words" until the
  chat was full.
- Battery 80% → 60%, charging throughout; Low Power Mode off. Thermal
  nominal at the start, `serious` for most of the run.
- `watch.sh` pulled `Documents/app-memory.log` every 60 s and listed the
  phone's crash logs against a baseline taken at 13:51 UTC.

## What happened

From `analyze.py` over `logs/run1/app-memory.log`, 13:55–14:31 UTC:

| turn (UTC) | context | generated | wall | wall tok/s incl. prefill |
| --- | --- | --- | --- | --- |
| 13:55:17–13:59:43 | 0 → 1,783 | 1,737 | 266 s | 6.53 (18 s locked, 30 s in Photos) |
| 14:00:32–14:05:24 | 1,783 → 3,790 | 1,980 | 292 s | 6.78 |
| 14:06:41–14:11:12 | 3,790 → 5,730 | 1,913 | 271 s | 7.06 |
| 14:12:25–14:17:00 | 5,730 → 7,712 | 1,955 | 275 s | 7.11 |
| 14:25:18–14:26:18 | 7,712 → 8,191 | 453 | 60 s | 7.55 |
| 14:30:51 | 8,191 | 0 | 0 s | `generate-failed`: the chat was full |

- The lock (13:55:36 → 13:55:54) and the switch to Photos (Picture in
  Picture 13:56:36 → 13:57:05) passed without a pause or kill.
- **No new JetsamEvent, panic or ResetCounter.** The crash-log listing was
  the same 41 entries before and after.
- **The app's footprint** was 1.86–1.90 GB through every turn, so the
  autorelease fix holds in real use.

## Memory

| measure | value |
| --- | --- |
| samples | 92 |
| phone-wide wired, median / p90 / max | 4,958 / 5,507 / 6,275 MB |
| samples above 5,600 MB wired | 8 |
| free, minimum | 56 MB |
| samples under 100 MB free | 27 |
| wired at turn start, GPU idle | 1,516–2,654 MB |
| wired in generate lines, median | 4,971 MB |

**Wired spikes.**

- They came in three bursts:
  - 5.86 / 6.00 GB at 13:58–13:59 (context ~1.1–1.5K);
  - 6.03 / 6.21 / 5.91 GB at 14:04–14:05 (~3.3–3.6K);
  - 6.00 / 6.28 / 6.24 GB at 14:25–14:26 (~7.8–8.1K).
- Each fell back to about 5.0 GB within about 20 s.
- The app's footprint did not move during them (+2 MB).

**Wired during generation.**

- Between turns, with the GPU idle, wired is ~1.5–1.6 GB. During generation it
  is 4.9–6.3 GB.
- So generating wires another 3.5–4.7 GB that the footprint does not count:
  the app's mmapped weights and slot buffers made resident for the GPU, or
  iOS's own wiring on top.
- This log cannot tell which. The counters investigation adds
  `MTLDevice.currentAllocatedSize`, the graphics ledgers and the paging rate
  to find out.

## Against the agreed limits

| limit | result |
| --- | --- |
| wired ≤ ~5.6 GB | **missed**: 8 of 92 samples; peak 6.28 GB, above the 5.99 GB at which the 37-slot check panicked |
| free ≥ ~100 MB | **missed** in 27 of 92 samples, minimum 56 MB. Gemma's reference real use ran at 42–78 MB free, so Gemma misses it too. |
| no kill storm, no panic | met |

So wired alone does not predict the kill. 37 slots was killed for
`proc-thrashing` at 5.99 GB wired; 25 survived 6.28 GB.

## Corrections to the live reports

Reports sent while the run was going on, corrected here:

- "6 samples above 5.6 GB" for turns 1–4 was 5. With the fifth turn the
  total is 8, not 9.
- "Free below 100 MB in most samples" was 27 of 92.
- "Battery 70%" was one point in an 80 → 60% slide.
- The first status reply said build 10 had logged no turn. The run had in
  fact started at 13:55 UTC; the watcher's filter did not match build 10's
  line names.

## Files

- `watch.sh`: the watcher.
- `analyze.py`: the summary above.
- `logs/run1/app-memory.log`: the phone's log as pulled; earlier sessions'
  lines included. The run is 13:55–14:31 UTC, the lines with `battery=`.
- `logs/watch-run1.out`: the watcher's output.

The crash logs themselves are not committed (device identifiers).
