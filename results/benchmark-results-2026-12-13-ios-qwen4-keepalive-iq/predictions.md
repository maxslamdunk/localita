# Qwen4 on ISTA experts: GPU keep-alive, and one early read against two — predictions

Written 2026-12-13, before any run. iPhone 17 (8 GB), iOS 26.6, Release,
Qwen4-35B-A3B with ISTA's IQ3_XXS experts (the only experts since today), 25
slots.

## Why

On the old MLX experts at 16 slots, the GPU keep-alive (`--qwen4-keepalive`)
measured +11.7% short and +17.9% medium tok/s. `cb1-wait` fell 53–58 ms/token
and `io` rose 13–20%, because the early read overlapped less
(`results/benchmark-results-2026-12-06-ios-gpu-idle/`). It was never measured on
the ISTA experts. They already cut `cb1-wait` to 76–99 ms/token, and each
layer's reads now take about 1.3 ms instead of about 3.

The early read issues two guesses per layer by default. That count was chosen
on the MLX experts at 16 slots. On ISTA at 25 slots its precision is 0.379, so
about 48 of 78 early reads per token are wasted, about 36% of decode bytes.
They cost nothing while storage would otherwise sit idle, but the keep-alive
takes that idle time away.

## Arms

All arms use `--autorun --qwen4 --qwen4-generate --case <case> --slots 25`,
greedy, with defaults otherwise:

- **A**, today's default: keep-alive off, 2 early reads.
- **B**: `--qwen4-keepalive`, 2 early reads.
- **C**: `--qwen4-keepalive --qwen4-early-read 1`.

Order per case: A1 B1 C1 C2 B2 A2, short then medium, 5-minute cooldowns
(`run-ab.sh`). The long case does not fit Qwen4's 2K context.

New this run: a `storage` line gives decode's expert reads, the sum of their
durations, and the union of their intervals (`busy_s`). Storage reads one at a
time, so `busy_s / decode_s` is how busy storage was. That share caps any
scheme that cuts GPU time without cutting reads, speculative decoding among
them, at about 1 / share.

Baseline, from the 2026-12-10 protocol's IQ arm (same build of the experts,
25 slots): short 6.83–6.86 tok/s, `io` 51 and `cb1-wait` 76–77 ms/token;
medium 5.76–5.95 tok/s, `io` 55–60 and `cb1-wait` 86–99 ms/token. A run today
gave 6.07 tok/s short, so the arms are compared with each other, not with
that baseline.

## Predictions

| # | What | Predicted |
| --- | --- | --- |
| 1 | B against A, `cb1-wait` | short −12 to −25 ms/token; medium −20 to −38 |
| 2 | B against A, `io` | +3 to +15 ms/token, both cases |
| 3 | B against A, tok/s | short 0 to +12%; medium +5 to +20% |
| 4 | C against B, bytes/token | −20 to −40 MiB |
| 5 | C against B, tok/s | −3 to +8% |
| 6 | C against B, early-read precision | 0.42–0.60 (the first guess is the better one) |
| 7 | Storage busy share | A 0.55–0.75; B 0.70–0.90; C 0.60–0.85 |
| 8 | Mean time per read | 0.6–1.1 ms, every arm |

**Controls**, which must not move:

- Text SHA-256 identical across all six runs of a case (neither switch changes
  the output): short `8acf334e…`, medium `b71e733e…`.
- Hit rate identical across all arms of a case (71.91% and 70.01% on
  2026-12-10).
- Bytes/token identical between A and B; prefill bytes identical across all
  arms (both switches act in decode only).

## Mechanisms

1. Per layer the GPU now idles for about 1.3 ms of reads (`io` ≈ 51 ms over 40
   layers). The 2026-12-06 microbenchmark measured no slowdown after 0.5 ms idle
   and a 3–4× slowdown after 2 ms, so the slowdown at 1.3 ms is partial, and the
   keep-alive wins less than it did on the MLX experts.
2. As then, a shorter GPU window leaves the two early reads less time, so a
   layer's own misses queue behind them.
3. With one early read, the 27 or so wasted reads per token go away. The
   roughly 12 fewer used guesses become foreground misses. With the keep-alive
   on, storage idle time is short, so dropping the wasted reads should matter
   more than losing the used ones.

## What would falsify it

- Any control moving.
- B slower than A in both cases.
- B's `cb1-wait` within 5 ms of A's: the GPU would not be slowing down at
  these idle lengths.
- `busy_s` above `decode_s`, or `mean_read_ms` above 2: the measurement is
  wrong, not storage.

## Power

Not part of the A/B. After it, one medium run per arm under the Instruments
Power Profiler, labelled as profiling and not quoted as tok/s. Predicted:
GPU power during decode is higher in B and C than in A, and energy per
generated token is within −5% to +15% of A's. This is a guess: it has never
been measured here.
