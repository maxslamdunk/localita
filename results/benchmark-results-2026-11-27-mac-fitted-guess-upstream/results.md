# Results: fitted guess on upstream main, M1 MacBook Air

Scores [`predictions.md`](predictions.md). Runtime: upstream fork branch
`fitted-guess` at `c630106` (upstream `f24e598` plus the PR). M1 MacBook Air
8 GB (`MacBookAir10,1`), macOS 26.6.1, Swift 6.3.3, on AC power, thermal
nominal at every sample. Script [`run.sh`](run.sh), logs in [`runs/`](runs/),
one row per run in `MEASUREMENTS.md`.

**Every prediction holds except the fitted-vs-router range, which two of six
pairs exceeded on the high side, and one falsifier, triggered by a run the lid
close disturbed.** The controls held exactly.

## What ran

- **2026-11-27, aborted.** The Mac slept on battery from about 14:00 to 20:13
  during pair 1 ([`runs-aborted-sleep/ABORTED.md`](runs-aborted-sleep/ABORTED.md)).
  Not quoted. `run.sh` then gained an AC check and `caffeinate`.
- **2026-11-28, discarded.** Unplugged at 20:01:42 during pair 1's first run;
  the script stopped itself. The warmups were rerun because 25 h passed before
  the measured runs ([`runs/discarded/`](runs/discarded/README.txt)).
- **2026-11-29 20:52–22:42, the measured runs**: nine warmups, pair 1, pair 2,
  27 processes, all `stop=endOfTurn`. Memory free 60–65% during the measured
  runs (28% at the start).
- **The lid was closed at 21:44:39**, 41 s into pair 1's medium fitted run.
  `pmset -g log` shows a clamshell DarkWake, a wake 9 s later (wake time
  8.6 s), and clamshell sleep with DarkWake between every later process.
  `caffeinate -i -s` does not prevent clamshell sleep. That run took 187.2 s of
  decode against 163.8 s (warmup) and 161.4 s (pair 2) for the same work.
- **2026-11-30 15:46–16:00, the rerun of pair 1's medium case**
  ([`rerun.sh`](rerun.sh)), lid open (checked before each run), one discarded
  short fitted run first, the run that preceded it in pair 1. The Mac had just
  woken and been plugged in: Spotlight was indexing and `kernel_task` was at
  ~50% CPU during the discarded run (3.260 tok/s, against 4.599–4.634 on
  11-29), and Chrome held a video wake lock. Memory free 61–65% during the
  three measured runs. The rerun's absolute speeds are 1–7% under 11-29's;
  only its within-pair ratios are used.

## Speed

tok/s, pair 1 with the medium rerun, then pair 2:

| | off | router | fitted | router vs off | fitted vs router | fitted vs off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short, pair 1 | 3.624 | 4.412 | 4.634 | +21.7% | +5.0% | +27.9% |
| short, pair 2 | 3.587 | 4.269 | 4.599 | +19.0% | +7.7% | +28.2% |
| medium, pair 1 (rerun) | 3.202 | 3.668 | 3.815 | +14.6% | +4.0% | +19.1% |
| medium, pair 2 | 3.315 | 3.855 | 4.119 | +16.3% | +6.8% | +24.3% |
| long, pair 1 | 2.971 | 3.590 | 3.798 | +20.8% | +5.8% | +27.8% |
| long, pair 2 | 2.990 | 3.422 | 3.627 | +14.4% | +6.0% | +21.3% |

The disturbed medium pair 1 of 11-29: off 3.239, router 3.709, fitted 3.552
(router vs off +14.5%, fitted vs router **−4.2%**).

## Scoring

| Prediction | Measured | Verdict |
| --- | --- | --- |
| fitted vs router +2 to +6% per pair | +4.0 to +7.7%; 4 of 6 in range, short pair 2 (+7.7) and medium pair 2 (+6.8) above it | **range missed high** in 2 of 6 |
| router vs off +12 to +22% (short, medium) | +14.6 to +21.7% | held |
| router vs off +10 to +20% (long) | +20.8, +14.4% | **pair 1 missed high by 0.8 points** |
| router precision 0.65 to 0.75 | 0.685 / 0.704 / 0.723 | held |
| fitted precision 0.80 to 0.90, above router in every case | 0.831 / 0.843 / 0.870 | held |
| Control: text identical across modes | `9c3bd04e…`, `d1f5e61b…`, `3fce8764…` in every run of each case, warmups, discarded runs and rerun included | held |
| Control: `needed/tok` identical, router vs fitted | 77.45 / 83.93 / 92.08 in every run | held |
| Falsifier: fitted at or below router in a pair | the disturbed 11-29 medium pair 1 (−4.2%); not in its rerun | **triggered once, by the disturbed run** |

The precision figures, `needed/tok` and text are also identical to the
October run of the fork code on this Mac
(`results/benchmark-results-2026-10-07-early-read-v3/`), so the rebuild on
upstream did not change what is read. Fitted vs router was +4.3 / +4.7 / +4.0%
there (median of 4 pairs); here the mean of 2 pairs is +6.4 / +5.4 / +5.9%.

The refit ([`refit/fit-output.txt`](refit/fit-output.txt)) reproduced the
shipped file byte for byte (SHA-256 `b1824244…dc3dcd`) from 2,119 decode
tokens of the seven app prompts, held-out precision router 0.705, fitted 0.848
at 16 slots. The live precisions above match its per-prompt replay to within
0.002 (router 0.686 / 0.704 / 0.722, fitted 0.832 / 0.842 / 0.869).

## What this does not show

- Bytes/token and hit rate: upstream's CLI does not print `[expert-io …]`.
- Two pairs per case, one Mac. Other hosts are in the PR's limitations.
