# Qwen4 early expert read on the iPhone 17: results

Scored against `predictions.md`. Logs: `e0-1.log`, `e1-1.log`, `e2-1.log`, `e2-2.log`, `e1-2.log`,
`e0-2.log` (2026-12-05 03:58–04:38 UTC). Script: `run-ab.sh`.

## Result: kept; two reads per layer beat one

| run | N | tok/s | `io` ms/fwd | `cb1-wait` ms/fwd | early reads | used | precision | decode MiB/token | hit rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0-1 | 0 | 3.993 | 119.4 | 110.2 | 0 | 0 | — | 164.65 | 71.61% |
| e1-1 | 1 | 4.217 | 103.0 | 112.1 | 21,333 | 9,938 | 0.466 | 202.41 | 71.61% |
| e2-1 | 2 | 4.608 | 85.6 | 107.0 | 42,666 | 16,436 | 0.385 | 251.57 | 71.61% |
| e2-2 | 2 | 4.553 | 86.5 | 107.4 | 42,666 | 16,436 | 0.385 | 251.57 | 71.61% |
| e1-2 | 1 | 4.316 | 99.7 | 110.3 | 21,333 | 9,938 | 0.466 | 202.41 | 71.61% |
| e0-2 | 0 | 4.012 | 119.0 | 110.5 | 0 | 0 | — | 164.65 | 71.61% |

Setup:
- `short-explanation`, 74 prompt tokens, 547 new tokens to end of turn, greedy.
- 24 slots, GEMV on.
- Every run at `nominal`, battery 100% and full.
- Per forward means per generated token, as in the benchmark.

Means:
- **N = 1: +6.6% tok/s** (4.267 against 4.003), `io` −17.9 ms, bytes/token +22.9%.
- **N = 2: +14.4% tok/s against off, +7.4% against N = 1**, `io` −33.2 ms against off, bytes/token
  +52.8% against off.
- The second read is right 30.5% of the time ((16,436 − 9,938) / 21,333).

The app and the harness default become **2 reads per layer**. Whether a third read pays is the next
A/B (`…-qwen4-early-read-n3/`).

## Scoring

| # | prediction | outcome | verdict |
| --- | --- | --- | --- |
| 1 | N = 1 precision 0.45–0.65 | 0.466 | **Hit**, at the low end |
| 1 | N = 1 `io` −18 to −32 ms per forward | −17.9 | **Miss, by 0.1 ms** |
| 1 | N = 1 `cb1-wait` +0 to +4 ms | +0.85 | **Hit** |
| 1 | N = 1 tok/s +7 to +14% | +6.6% | **Miss, narrowly** |
| 1 | N = 1 bytes/token +14 to +24% | +22.9% | **Hit** |
| 2 | second read's precision 0.25–0.45 | 0.305 | **Hit** |
| 2 | N = 2 against 1: −8 to +8% | +7.4% | **Hit, at the edge** |
| control | hit rate identical | 71.61% in all six | **Hit** |
| control | text identical | `77acf4a3…` in all six, the benchmark's short text | **Hit** |
| control | prefill unchanged | 11.80–12.17 s, `io` 5.74–6.14 s, 4,591 reads in all six | **Hit** |

**Not falsified:** the text and hit rate held, N = 1's `io` fell by more than 10 ms, and its precision
was over 0.35.

## Why two reads paid here, unlike Gemma

Gemma's second read cost 15–26% on the same phone (`…-10-08-ios-early-read-x2/`). Two things differ:

- **Qwen4's reads are 1.9 MB, against Gemma's 3.4 MB**, so a read takes 1.2–1.3 ms against 2.1–2.2 ms.
  Two reads fit the storage idle window of about 2.8 ms (`cb1-wait` 110 ms over 40 layers). Gemma's
  two did not.
- **Qwen4's misses are cheap to stage.** `cb1-wait` even fell 3 ms at N = 2, within noise.

The prediction's "−8 to +8%" for N = 2 leaned too hard on Gemma's result. The arithmetic of the window,
which favoured two reads, was the better guide.

## Cost

- Decode reads +87 MiB per token at N = 2 against off: more storage traffic, so more energy per token.
  It is not measured here.
- Each staging buffer is 1.9 MB, so the peak footprint rose 4–7 MB.
