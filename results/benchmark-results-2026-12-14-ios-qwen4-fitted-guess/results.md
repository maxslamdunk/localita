# Qwen4's early read with a fitted next-layer guess — results

iPhone 17 (8 GB), iOS 26.6, Release at `acc59e6`, ISTA IQ3_XXS experts,
25 slots, 2 early reads per layer, keep-alive on, expert skipping off, greedy.
`run-ab.sh`, N F F N per case, 5-minute cooldowns. Battery 100%, on the charger
throughout (`charging`, then `full`). Logs in `ab/`. `predictions.md` was
committed first, in the same commit as the code.

- **N:** the plain guess, layer L+1's own router (today's default).
- **F:** `--qwen4-early-guess qwen4-next-layer-guess.bin`, SHA-256
  `86b5de62daa6d21e…`, the file `fit_qwen4_guess.py` wrote
  ([`fit-output.txt`](fit-output.txt)).

## What happened during the run

`short-f2` was disturbed by another process. During that run wired memory rose
to 6.51 GB against 5.43–5.59 GB in every other run, and the memory compressor
made 1.16 M compressions, against 51–141 K in the other short runs. Its reads
took 1.635 ms each, against 1.18–1.34 ms. Its bytes, hit rate and text were
those of `short-f1`. One more short pair, `short-f3` then `short-n3`, ran
right after the A/B, with the same script and cooldowns (`run-short-extra.sh`).
`short-f2` stays in the tables below; the means are given with it and without
it.

## Runs

`io` and `cb1-wait` are run totals per token generated. Storage busy is the time
at least one expert read was in flight, over decode's time.

| Run | tok/s | `io`, ms | `cb1-wait`, ms | MiB/token | Precision | Storage reads | Storage busy | Mean read, ms | Thermal at end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short N1 | 7.868 | 51.9 | 55.0 | 153.25 | 0.379 | 77,309 | 0.864 | 1.277 | nominal |
| short F1 | 8.150 | 44.9 | 55.1 | 139.98 | 0.538 | 70,376 | 0.852 | 1.240 | nominal |
| short F2 *(disturbed)* | *6.510* | *61.3* | *60.1* | 139.98 | 0.538 | 70,376 | 0.856 | *1.635* | nominal |
| short N2 | 7.547 | 54.6 | 55.3 | 153.25 | 0.379 | 77,309 | 0.864 | 1.337 | nominal |
| short F3 | 8.413 | 42.7 | 55.1 | 139.98 | 0.538 | 70,376 | 0.852 | 1.183 | nominal |
| short N3 | 7.706 | 52.8 | 55.4 | 153.25 | 0.379 | 77,309 | 0.864 | 1.296 | nominal |
| medium N1 | 7.602 | 54.8 | 56.4 | 157.95 | 0.408 | 96,365 | 0.866 | 1.294 | nominal |
| medium F1 | 8.036 | 46.3 | 56.2 | 143.06 | 0.584 | 87,051 | 0.853 | 1.237 | fair |
| medium F2 | 7.922 | 47.5 | 56.2 | 143.06 | 0.584 | 87,051 | 0.855 | 1.262 | fair |
| medium N2 | 7.066 | 60.1 | 57.8 | 157.95 | 0.408 | 96,365 | 0.865 | 1.428 | fair |

**Controls, all held:** text identical in every run of each case (`8acf334e…`
short, 559 tokens; `b71e733e…` medium, 678), and the same as arm B of
`…-12-13-ios-qwen4-keepalive-iq/`; hit rate 71.91% and 70.01% in every run;
prefill bytes 5,200.8 and 7,852.8 MiB in every run; 43,602 and 52,884 early
reads in every run of each case.

Means per arm:

| Case | N tok/s | F tok/s | F against N | `io` N → F | `cb1-wait` N → F | MiB/token | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short, without F2 | 7.707 | 8.282 | **+7.5%** | 53.1 → 43.8 | 55.2 → 55.1 | **−8.7%** | 0.379 → **0.538** |
| short, with F2 | 7.707 | 7.691 | −0.2% | 53.1 → 49.6 | 55.2 → 56.8 | −8.7% | 0.379 → 0.538 |
| medium | 7.334 | 7.979 | **+8.8%** | 57.5 → 46.9 | 57.1 → 56.2 | **−9.4%** | 0.408 → **0.584** |

Storage reads fell 9.0% short and 9.7% medium.

Prefill seconds varied from 4.9 to 13.0 s with no pattern by arm (short N3 took
7.5 s, medium N2 13.0 s), at identical prefill bytes. The guess is not used in
prefill.

## Scoring

| # | Prediction | Measured | Verdict |
| --- | --- | --- | --- |
| 1 | Precision: short 0.45–0.56, medium 0.48–0.58 | 0.538, 0.584 | short **hit**; medium **missed high,** by 0.004 |
| 2 | Bytes/token −4 to −11%, point −7.5% | −8.7%, −9.4% | **Hit** |
| 3 | `io` −3 to −10 ms/token | −9.3 (short, without F2), −10.6 (medium) | short **hit**; medium **missed, by being larger** |
| 4 | tok/s +3 to +10%, point +6% | +7.5% short without F2 (−0.2% with it), +8.8% medium | **Hit,** both, without F2; with F2, short **missed** |
| 5 | `cb1-wait` ±3 ms | −0.1, −0.9 (+1.6 short with F2) | **Hit** |
| 6 | Storage busy −0.01 to −0.06 | −0.012, −0.011 | **Hit,** at the bottom of the range |
| controls | text, hit rate, prefill bytes, early reads per token | all identical | **Held** |

No falsifier fired: precision rose by 0.16–0.18, text and hit rate held, and no
arm's mean fell by more than 3%, `short-f2` included.

## What it means

- **The fit carried over.** Offline, on held-out corpus tokens with the cache
  replayed cold, the fit raised 2-read precision 1.35× (0.537 → 0.723). On the
  phone it rose 1.42× short and 1.43× medium. The Q8_0 activations and corpus
  text were close enough to the phone's own decode.
- **The gain is about twice Gemma's.** On Gemma the fitted guess gave +4–5%
  over the plain one (`…-10-03-ios-fitted-guess/`). Qwen4's plain guess
  started lower (0.38–0.41), and Qwen4 reads two experts early per layer,
  not one.
- **Time followed bytes nearly one for one:** −8.7 to −9.4% bytes gave
  +7.5 to +8.8% tok/s. Storage stayed 85% busy, so the reads saved went to
  foreground misses, not to idle time.
- **The cost is memory:** the file is 39 MiB, mapped into a GPU buffer, so
  wired. Wired memory in the F runs, 5.43–5.59 GB, was within the N runs'
  range; `short-f2`'s 6.51 GB was another process.
- **Not yet in the app.** The harness loads the file from `Documents/`. Making
  it the default would mean shipping the 39 MiB file with the app, as Gemma's
  11.1 MB guess ships in the runtime's `NextLayerGuess/` resources.

## Decision

The user made the fitted guess Qwen4's default on 2026-12-14. The runtime
ships the file in `NextLayerGuess/` (`qwen4-35b-a3b.bin`, keyed in `index.json`
by the pinned source's `sourceSnapshotHash`), and the harness's
`--qwen4-early-guess router` turns it off.
