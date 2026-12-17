# Results: Qwen4 decode attention on the grouped kernel, read in place

Scored against `predictions.md` (committed in 31f4474, before these runs).
iPhone 17 (8 GB, iOS 26.6), Release built from 31f4474, every Qwen4 default,
IQ3_XXS experts, `--slots 25 --max-new 1024 --qwen4-context 8192` unless
noted. One binary; A = `--qwen4-ungrouped-attention` (the old kernel over a
gathered copy), B = default. 5-minute cooldowns, A B B A per case,
2026-12-17 20:55–21:58Z. The phone was **unplugged** for the A/B runs
(battery 100% → 75%), on the charger for the profiled pair. Logs in `logs/`;
`textsha.sh` hashes each log's generated text. The device kernel suites pass
on the phone first: 253 tests in 69 suites (`logs/device-kernel-suites.log`).

## Verdict

| Prediction | Predicted | Measured | |
| --- | --- | --- | --- |
| 1. `fa-attn`, long-synthesis, profiled | 1.5–4.0 ms/forward, under 60% of A | **2.70** against 14.06 (10.52 at B's clock): **26%** | **held** |
| 1. `idx-gather` | absent | absent | **held** |
| 1. net GPU saving | 5–10 ms/forward | **9.5** at B's clock | **held** |
| 2. short-explanation tok/s | +0 to +2% | **−9.4%** (8.183 → 7.412); B2 had a slow-storage run | **missed** (noise) |
| 2. medium-review tok/s | +1 to +4% | **−0.4%** (7.967 → 7.934) | **missed** |
| 2. long-synthesis tok/s | +3 to +8% | **+1.8%** (7.370 → 7.504) | **missed**: the falsifier "within ±2% with the saving in the profile" |
| 3. Text byte-identical, A vs B | identical | identical in all three cases | **held** |
| 3. Hit rate, reads, bytes/token | identical | identical (0.7191 / 0.7001 / 0.6607; 70,376 / 87,051 / 86,789 reads) | **held** |
| 3. Peak footprint | ±10 MB | −4.5 MB (long), ≤ 0.6 MB (others) | **held** |
| 4. 8192 vs 2048 context, short, tok/s | −1% to 0% | **+3.1%** (7.658 → 7.897) | **missed**, the harmless way, inside noise |
| 4. Text | identical | identical | **held** |
| 4. Peak footprint | +0.16 to +0.19 GB | **+0.168 GB** | **held** |

## What it means

**The kernel does what it should on the GPU.** At ~3K context, attention
(`fa-attn` plus the gather) fell from 12.2 to 2.7 ms per token at equal GPU
clock. `cb1-wait`, the GPU work the CPU waits on, fell by **5.9 ms/token**
in the long case (63.0 → 57.0) and 1.8 in the medium.

**Decode is storage-bound, so wall time barely moves.** Storage was busy
84–86% of every decode. The read counts are identical, so storage busy time
is set by bytes and read speed alone. Only storage's idle time per token can
shrink:

| ms/token | long A | long B | medium A | medium B |
| --- | --- | --- | --- | --- |
| `cb1-wait` | 62.9–63.0 | 56.9–57.2 | 56.4–56.5 | 54.5–54.8 |
| `io` | 51.7–55.6 | 54.1–57.5 | 46.3–48.1 | 47.2–49.5 |
| storage idle (decode − busy) | 21.5–21.9 | 18.0–18.4 | 18.0–18.6 | 17.9–18.7 |
| mean read, ms | 1.26–1.34 | 1.31–1.39 | 1.24–1.28 | 1.24–1.30 |

Much of what the GPU saved moved into `io`. The early reads run while the GPU
works; a shorter GPU phase leaves them in flight when the layer's `io` begins,
so `io` waits on them. Long-case storage idle fell 3.5 ms/token. At equal
read speed that is about +2.6% tok/s; +1.8% was measured. Mean read time
(1.17–1.71 ms) moves tok/s more than the kernel does: short-explanation B2
read at 1.707 ms against 1.17–1.31 in the other three runs, and it is the
whole −9.4%.

**So the larger context costs short chats nothing, and long chats are slower
mostly because they read more.** With every run on the new kernel, the
expert-cache hit rate falls from 0.7191 (short) to 0.6607 (long), and
decode bytes/token rise from 139.98 to 154.32 MiB (+10.2%). On a
storage-bound phone, that is most of the ~8% gap between short (8.2 tok/s)
and long (7.4–7.5) here. Attention cost had added up to ~12 ms of GPU work
per token past 2K. The kernel removes most of it, but storage hid most of it
anyway.

## Decision

The grouped kernel stays on by default (it is in 5c1a6c6). The output is
bit-identical. It saves ~10 ms of GPU work per token at 2K+ context, and
+1.8% tok/s in the long case. It may matter more on phones with faster
storage, where decode is less storage-bound; that is untested.

## Not settled

- Whether the GPU saving lowers power or heat. The runs here did not measure
  it.
- The ~8% short-to-long gap is decided by hit rate. The levers there are the
  Gemma ones (slots, early-read guess, skipping); none is Qwen4-specific to
  attention.
