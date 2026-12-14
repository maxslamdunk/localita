# Qwen4 on ISTA experts: GPU keep-alive, and one early read against two — results

iPhone 17 (8 GB), iOS 26.6, Release at `3f0d578`, 25 slots, greedy.
`run-ab.sh`, A B C C B A per case, 5-minute cooldowns, battery 100% and
charging throughout. Logs in `ab/`. `predictions.md` was committed first.

- **A:** today's default, keep-alive off, 2 early reads.
- **B:** `--qwen4-keepalive`, 2 early reads.
- **C:** `--qwen4-keepalive --qwen4-early-read 1`.

## What happened during the run

The first `short-B2` was killed 35 s in. At token 128 the phone's wired
memory was 6.09 GB, against 5.4 GB in the runs before. Something else on the
phone had taken about 0.7 GB, and iOS kills near 6.3 GB. devicectl then
answered `InternalError` to every request touching the app until the phone
was rebooted (`short-B2-killed.log`). `short-B2` and `short-A2` ran after the
reboot and a 5-minute wait, so the short case's second half ran about 40
minutes after its first.

## Runs

`io` and `cb1-wait` are run totals per token generated. Storage busy is the
time at least one expert read was in flight, over decode's time.

| Run | tok/s | `io`, ms | `cb1-wait`, ms | MiB/token | Early-read precision | Storage busy | Thermal, start → end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short A1 | 6.649 | 52.3 | 77.9 | 153.25 | 0.379 | 0.764 | nominal → nominal |
| short B1 | 7.843 | 51.4 | 55.4 | 153.25 | 0.379 | 0.864 | nominal → nominal |
| short C1 | 7.515 | 60.1 | 56.0 | 122.01 | 0.457 | 0.703 | nominal → nominal |
| short C2 | 7.623 | 58.6 | 56.2 | 122.01 | 0.457 | 0.698 | nominal → nominal |
| short B2 | 7.368 | 56.4 | 55.4 | 153.25 | 0.379 | 0.864 | nominal → nominal |
| short A2 | 6.373 | 53.9 | 81.9 | 153.25 | 0.379 | 0.752 | nominal → nominal |
| medium A1 | 5.400 | 58.2 | 104.1 | 157.95 | 0.408 | 0.672 | nominal → nominal |
| medium B1 | 7.635 | 54.5 | 56.3 | 157.95 | 0.408 | 0.866 | nominal → fair |
| medium C1 | 7.508 | 60.5 | 57.3 | 127.83 | 0.491 | 0.692 | nominal → fair |
| medium C2 | 7.204 | 64.4 | 57.4 | 127.83 | 0.491 | 0.704 | nominal → fair |
| medium B2 | 7.472 | 56.1 | 56.2 | 157.95 | 0.408 | 0.866 | nominal → fair |
| medium A2 | 5.410 | 57.1 | 106.1 | 157.95 | 0.408 | 0.658 | nominal → fair |

**Controls, all held:** text identical in all six runs of each case
(`8acf334e…` short, 559 tokens; `b71e733e…` medium, 678); hit rate 71.91% and
70.01% in every arm; bytes/token identical between A and B; prefill bytes
5,200.8 and 7,852.8 MiB in every run.

Means per arm:

| Case | A tok/s | B tok/s | B against A | C tok/s | C against B | `cb1-wait` A → B | `io` A → B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short | 6.511 | 7.606 | **+16.8%** | 7.569 | −0.5% | 79.9 → 55.4 | 53.1 → 53.9 |
| medium | 5.405 | 7.554 | **+39.8%** | 7.356 | −2.6% | 105.1 → 56.3 | 57.7 → 55.3 |

## Scoring the predictions

| # | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| 1 | B − A `cb1-wait`: short −12 to −25, medium −20 to −38 ms | −24.5, −48.9 | short **hit**, medium **missed, by being larger** |
| 2 | B − A `io`: +3 to +15 ms | +0.8, −2.4 | **Missed:** `io` did not rise |
| 3 | B against A: short 0 to +12%, medium +5 to +20% | +16.8%, +39.8% | **Missed high,** both |
| 4 | C − B bytes/token: −20 to −40 MiB | −31.2, −30.1 | **Hit** |
| 5 | C against B: −3 to +8% | −0.5%, −2.6% | **Hit,** at the low end |
| 6 | C's precision 0.42–0.60 | 0.457, 0.491 | **Hit** |
| 7 | Storage busy: A 0.55–0.75, B 0.70–0.90, C 0.60–0.85 | A 0.758 and 0.665, B 0.864–0.866, C 0.70 | **Hit,** but short A by 0.008 over |
| 8 | Mean time per read 0.6–1.1 ms | 1.26–1.58 | **Missed:** the figure is each read's own duration, which includes waiting behind the other reads in flight. Busy time per read is 0.80–0.88 ms |
| controls | text, hit rate, A = B bytes, prefill bytes | all identical | **Held** |

No falsifier fired.

## What it means

- **The keep-alive is worth more on ISTA experts than on the MLX ones**
  (+11.7% short, +17.9% medium on 2026-12-07). Without it, medium's GPU wait
  is 105 ms/token; with it, both cases fall to about 56. The GPU slowed down
  through these runs' shorter reads more than the microbenchmark's 0.5 ms
  and 2 ms points suggested.
- **`io` did not rise this time.** The mechanism in the predictions, two early
  reads spilling past a shorter GPU window, did not show. ISTA's reads take
  0.80–0.88 ms of storage each, so two fit in the roughly 1.4 ms of GPU work
  per layer that remains.
- **One early read is not better.** It reads 20% fewer bytes with better
  precision, and is 0.5–2.6% slower. Two stay the default.
- **Storage is now 86–87% busy with the keep-alive.** Anything that saves
  GPU time without cutting reads, speculative decoding included, is capped at
  about 1 / 0.865, **+16%**, the same ceiling that stopped speculative decoding
  on Gemma (ORCH-16). Further speed has to come from reading less: expert
  skipping, a better early-read guess, more slots.
- **Heat:** every medium run but A1 ended at `fair`, A2 included, so the
  phone warmed over the session on the charger, not only under the keep-alive.
  Its energy cost is measured separately (power check below).

## Not measured

- Sampling as the app runs it, and multi-turn chats.
- Energy in joules. The power check below has only Apple's impact score.
- 12 GB phones, where the app uses 38 slots.

## Power check (profiling)

Run after the A/B, at `6f3caaf`, with `run-power.sh` and `summarize-power.py`.
These are profiling runs: Instruments' Power Profiler was attached, so their
speeds are not quoted as tok/s. One medium run per arm under a fixed 240 s
recording, 5-minute cooldowns, phone on the charger at 100%/full.

**Deviations from the predictions.** They planned one run each of A, B and C.
This ran A B B A and no C, and lost B1. Instruments gives no energy figure on
an iPhone, only Apple's unitless per-process CPU and GPU power-impact score
about twice a second. The battery drain figure reads 0 on the charger. So this
measures the impact score, not energy.

| Run | Text | Generated | GPU impact x s | CPU impact x s | GPU impact per token | CPU impact per token | Seconds GPU impact > 0 | `io` / `cb1-wait`, ms/token | Thermal (start → end) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | `b71e733e…` | 678 | 927.2 | 338.0 | 1.37 | 0.50 | 134 | 58.7 / 101.8 | nominal → nominal |
| B1 | lost | — | — | — | — | — | — | — | nominal |
| B2 | `b71e733e…` | 678 | 1689.0 | 412.6 | 2.49 | 0.61 | 102 | 56.0 / 57.5 | nominal → fair |
| A2 | `b71e733e…` | 678 | 1022.4 | 339.9 | 1.51 | 0.50 | 131 | 54.3 / 103.8 | nominal → fair |

**B1 was lost.** The app exited at 83 s, mid-decode, with `exit(0)` according
to Instruments and no error line in its log. Its text up to there matches
B2's exactly. The cause is unknown. It has not happened outside Instruments.

**Scoring.**

- *GPU power during decode is higher with the keep-alive:* **hit, on the
  score.** The per-sample GPU score during decode sits around 2–4 without the
  keep-alive and around 7 with it.
- *Energy per token within −5% to +15% of A's:* **not scored; the score says
  miss.** Per generated token, B2's GPU score is +73% over the mean of A1 and
  A2, and its CPU score +22%, for a run 34% faster.

**What it means.** By Apple's score, the keep-alive costs about 1.7 times the
GPU impact per token. That is an upper bound more than a measurement. The score
counts time the GPU is awake. The keep-alive keeps it awake with one spinning
simdgroup, which draws far less than real work at the same clock. Whether the
battery cost is +10% or +70% needs a drain test off the charger: the same
prompt repeated for a fixed time per arm, reading the battery level. Until
then the keep-alive stays opt-in. Making it the default is the user's call,
and this check gives no reason to rush it.

Logs: `power/run-*.log`. Instruments exports: `power/power-*-*.xml`. The
traces themselves were deleted after export.
