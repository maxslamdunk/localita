# Results: Qwen4 on ISTA's resident tensors (format 2.0), Phase 7

Scored against `predictions.md` (committed 15e407b and 2bd6711, before the
runs). Build `13613b0` (main after the Phase 5 merge 17deacf; the runtime is
identical to a1463d8 and 17deacf), Release, iPhone 17, 8 GB, iOS 26.6.
`ab.sh` ran long-synthesis then short-explanation, A B B A each:
**A** is the 1.x model (no flag), **B** is `--qwen4-folder qwen4-v2`. Every log's
`model-format=` matched its arm. Arguments: `--autorun --qwen4
--qwen4-generate --case <case> --qwen4-context 8192 --slots 25 --max-new
1024`, expert skipping off. The phone was **charging** throughout (70% → 95%),
Low Power Mode off. Every run started `nominal`; six of eight ended `fair` or
`serious`, so each got the 300 s cooldown. Logs are in `logs/`, with
`ab.out` as the driver's output.

## Runs

| Run | Prefill s | Decode tok/s | `cb1-wait` ms/token | `io` ms/token | Tokens | Hit | Decode MiB/token | Prefill MiB | Thermal at end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long A1 | 46.11 | 7.168 | 59.7 | 57.6 | 668 | 0.6633 | 153.66 | 29,230.3 | serious |
| long B2 | 45.78 | 6.540 | 54.5 | 71.3 | 616 | 0.6651 | 153.29 | 29,267.5 | serious |
| long B3 | 41.67 | 7.500 | 49.4 | 62.4 | 616 | 0.6651 | 153.29 | 29,267.5 | fair |
| long A4 | 44.96 | 6.517 | 65.2 | 62.7 | 668 | 0.6633 | 153.66 | 29,230.3 | serious |
| short A1 | 7.90 | 8.343 | 55.2 | 43.0 | 545 | 0.7216 | 139.02 | 5,192.4 | fair |
| short B2 | 4.90 | 8.749 | 45.6 | 47.4 | 533 | 0.7208 | 138.80 | 5,196.6 | nominal |
| short B3 | 4.74 | 8.527 | 45.6 | 48.8 | 533 | 0.7208 | 138.80 | 5,196.6 | fair |
| short A4 | 7.50 | 8.084 | 54.7 | 45.5 | 545 | 0.7216 | 139.02 | 5,192.4 | nominal |

`cb1-wait` and `io` per token are the `done` line's seconds over the tokens
generated.

## Memory

| | A (1.x) | B (2.0) |
| --- | --- | --- |
| Resident bytes (`warm mode=read bytes=`) | 2,522,972,160 on all four | 1,873,690,624 on all four |
| `sys-wired` at 128 and 256 tokens, MB (8 values per arm) | 5,495–5,813, median 5,780.5, mean 5,769 | 5,017–6,341, median 5,108.5, mean 5,304 |
| `footprint` at 128 tokens, MB, long / short | 1,854.0, 1,855.0 / 1,822.8, 1,822.7 | 1,849.3, 1,851.7 / 1,836.9, 1,835.5 |
| `available` at 128 tokens, GB, long / short | 4.588, 4.587 / 4.620, 4.620 | 4.593, 4.591 / 4.606, 4.607 |
| Peak footprint, GB, long / short | 1.916, 1.915 / 1.873, 1.873 | 1.906, 1.907 / 1.883, 1.882 |

One B value is far out: long B2 read 6,341 MB at 128 tokens and 5,612 at 256.
`sys-wired` is phone-wide, and the other seven B values sit at 5,017–5,127.

## Score

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Resident bytes 2,522,972,160 → 1,873,690,624, exact | Exactly that, on all eight runs | **Met** |
| `sys-wired` −0.55 to −0.75 GB | Median −672 MB; mean −465 MB with long B2's outlier, −689 MB without | **Met on the median.** Not falsified: no reading supports a drop under 0.4 GB except the mean that includes the outlier |
| Decode tok/s +3 to +9% | Short **+5.2%** (8.21 → 8.64, means of two). Long **+2.6%** (6.84 → 7.02), with the thermal endings mixed (B3 the only `fair` long run) | **Short met; long just under the range,** inside the ~8% run-to-run noise. No sign of a slower 2.0 decode |
| `cb1-wait` −6 to −12 ms/token | Long **−10.5** (62.4 → 52.0), short **−9.4** (55.0 → 45.6) | **Met** |
| Prefill wall, long, −2 to +2 s | **−1.8 s** (45.5 → 43.7, −4.0%) | **Met** |
| Footprint and `available` within ±40 MB | Footprint −4 MB long, +14 MB short; `available` +4 / −14 MB; peak −9 / +9 MB | **Met.** The resident saving is invisible to the jetsam view, as predicted |
| Decode bytes/token and hit rate within ±3% | Bytes/token −0.24% / −0.16%; hit +0.18 / −0.08 points | **Met** |
| Prefill bytes within ±2% | +0.13% long, +0.08% short | **Met** |
| Fitted-guess precision 0.60–0.63 | Long 0.618 (A) / 0.615 (B). Short 0.539 (A) / 0.544 (B) | **Long met; short outside the range on both arms.** The range was taken from long runs only; precision is unchanged between arms in both cases, which is what the control was for |
| Arm A's long text SHA `e8d2efc20453a3aa`, 668 tokens, prefill 29,230.3 MiB, hit 0.6633 | All four, on A1 and A4 | **Met.** The merge left the 1.x path byte-identical |
| Generated text changes | Long `e1cedb8cb36706aa` (616 tokens), short `613c43db67b4f6fe` (533 tokens) on B; each arm repeats its own text exactly | **Met** |

## Not predicted

- **Short prefill: 7.70 → 4.82 s (−37%)**, first text at 7.97 s on B
  against 11.74 s on A1. The expert reads are the same (4,595 against 4,599
  experts, `io` 3.9 s both), but the GPU wait in prefill fell from 3.43–3.68 s
  to 0.80–0.90 s. Long's prefill GPU wait fell too, 19.4 → 17.2 s, the same
  ~2.5 s. A cost of roughly 2.5–3 s that does not scale with prompt length is
  gone, so it is per-prefill overhead on the 1.x path, not projection
  throughput. Which one is not identified: a profiling pair on short would
  tell. It is user-visible: every short chat message starts ~3 s sooner.
- **`io` per token rose** on B by +3.7 ms (short) and +6.7 ms (long, with
  B2's `serious` run in it) at the same bytes. As the prediction's mechanism
  said, a shorter `cb1` leaves the early read less GPU time to hide under, so
  part of the `cb1-wait` saving reappears as exposed storage time. That is why
  decode gains ~3–5% for a ~10 ms (~17%) cut in `cb1-wait`.

## What this means

- Format 2.0 is not slower anywhere it was measured, and is faster in decode
  (+3–5%), long prefill (−4%) and especially short prefill (−37%), at the same
  bytes and hit rate. Phase 5's layer checks put its output closer to the
  references than 1.x.
- The memory saving is real for the phone (resident bytes −649 MB, phone-wide
  wired about −0.67 GB) and invisible to the app's footprint and its jetsam
  headroom. So it does not create room for more expert slots: 12 more slots
  would cost ~0.57 GB of footprint against the same limit as today. The
  migration doc's "25 → 37 slots" framing for this decision does not hold.
- Nothing here argues against Phase 6 (enabling the in-app upgrade).

## Follow-up: the short-prefill profiling pair (profiling runs, not quoted as tok/s)

One `--qwen4-gpu-profile` short run per arm, same build, 1.x first, then a
240 s pause. Both started `nominal` and ended `nominal`, on charge (95%).
Logs: `logs/prof-short-A.log`, `logs/prof-short-B.log`.

| | 1.x profiled | 2.0 profiled | 1.x in the A/B (A1, A4) | 2.0 in the A/B (B2, B3) |
| --- | --- | --- | --- | --- |
| Prefill wall, s | **4.96** | 5.10 | 7.90, 7.50 | 4.90, 4.74 |
| Prefill GPU wait, s | 1.02 | 1.02 | 3.68, 3.43 | 0.90, 0.80 |
| Prefill GPU time (`[gpu-time prefill profiled]`), s | 1.230 | 1.298 | — | — |
| `sys-free` at load, MB | 1,111 | 42 | 273, 38 | 1,358, (B3 not read) |

**The profiled 1.x run did not show the cost.** Its prefill matched 2.0's,
and the GPU work itself was the same on both models (1.23 against 1.30 s).
So the 2.5–3 s is not in 1.x's kernels, and it is not a defect of the 1.x
code worth fixing before 1.x is deleted. What differed was the phone's state
at load: both slow 1.x runs began with 38–273 MB free, and the fast profiled
one with 1,111 MB free.

The likely mechanism, not proven: under memory pressure, some of 1.x's
2.52 GB of mmapped resident pages are evicted between the warm read and the
first forward. The first prefill then waits on the GPU to fault them back in
from storage, and 2.5–3 s is 1.5–2 GB at storage speed. 2.0's resident set is
649 MB smaller, so it is less exposed. One sign of that: the profiled 2.0 run
began with only 42 MB free and was still fast (n=1).

So the −37% in the A/B is a real effect of 2.0's smaller resident set on a
loaded phone, rather than 1.x being slow in general. On a phone with plenty of
free memory, short prefill is about the same on both.

## Correction (2026-12-20): the slots conclusion is likely wrong

"What this means" above says the memory saving "does not create room for
more expert slots", because the app's footprint did not move. That treats
the footprint as the limit. The earlier Qwen4 kills say otherwise:

- they came at 1.7–2.9 GB of footprint;
- they were for `vm-pageshortage` or `proc-thrashing`;
- phone-wide wired was near 6.3 GB at each one
  (`../benchmark-results-2026-12-05-ios-qwen4-slots16/results.md`).

The binding limit is phone-wide wired and free memory, which 2.0 cut by
about 0.67 GB. That is room for roughly 12–14 more i-quant slots. A slot
sweep on 2.0 tests this:
[`../benchmark-results-2026-12-20-ios-qwen4-slots-v2/`](../benchmark-results-2026-12-20-ios-qwen4-slots-v2/).
