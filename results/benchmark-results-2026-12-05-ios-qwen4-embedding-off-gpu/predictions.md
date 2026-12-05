# Qwen4 embedding table out of the GPU buffer, on the iPhone 17: predictions

Written before the runs.

## Change

`model_weights.bin` was one `MTLBuffer`, and iOS wires every page of a buffer the GPU uses. The
kill reports in `…-qwen4-slots16/` show about 6.3 GB wired when iOS killed the app, at 16 and at
24 slots.

The 8-bit embedding table's weight bytes are 508,559,360 B at offset 0 of the file, page-aligned. A
token reads one 2,048 B row of them. The resident buffer now starts after them, and each forward
`pread`s its tokens' rows into a staging buffer (`Qwen4EmbeddingRows`). The table's scales and
biases (31.8 MB) stay in the buffer. Their rows are copied to staging too, and the embed kernel runs
unchanged on the staged rows. `--qwen4-embed-gpu` restores the old layout.

The kernel reads the same bytes in the same order, so the output must not change.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), every default, **16 slots**. 24 slots is
  killed too often to finish an A/B.
- New in the harness: `mem` lines with phone-wide `sys-wired`, `sys-free` and `sys-compressor`,
  after the warm-up, every 128 tokens and at the end.
- Script: `run.sh`, in three steps:
  1. **Check:** `--qwen4-check qwen4-dumps-v1` against the reference dumps.
  2. **A/B:** `short-explanation`, max-new 1024, greedy, file (A) against `--qwen4-embed-gpu` (B), in
     the order A B B A, 5-minute cooldowns.
  3. **Stability:** medium, short, medium in file mode, 5-minute cooldowns. With A/B, that makes
     2 short and 2 medium runs at the new layout.

## Predictions

1. **Phone-wide wired memory: −0.45 to −0.55 GB in A against B,** at the end of decode and over the
   run's `mem` lines.
   - The mechanism removes 508.6 MB of wired pages.
   - Other processes move wired memory by a few hundred MB between runs, so compare means.
2. **Peak footprint: +1 to +4 MB in A.** The staging buffers are 1024 × (2,048 + 128 + 4) B, about
   2.2 MB. The table's pages are file-backed and don't count toward the footprint.
3. **tok/s: A against B within ±4%.** A adds one 2 KB `pread` per token, a few µs against a
   ~250 ms token.
4. **Prefill: A against B within ±0.3 s.** Short prefill adds 74 row reads; the medium case's 438
   come from the file cache after the warm-up.
5. **Stability:** none of the 7 generate runs is killed, and no `JetsamEvent` names the app.
   **Confidence is low.** The 07:20 CET kill had 5.41 GB wired, and this change should leave about
   5.8 GB at 16 slots.
6. **Warm-up:** `bytes` falls by 508,559,360, to 2,522,972,160.

**Controls:**
- **Check:** identical to the last check (`…-prefill-mpp/check-mpp.log`): prefill top-1 4/4, decode
  teacher-forced top-1 92/96, worst layer rel 0.349 at layer 23, router 0.9879.
- **Text:** `ad431fad…` for short in all four A/B runs; `e870dcf7…` for medium.
- **Counters:** hit rate 62.04% and decode bytes/token 293.70 MiB for short, as in `…-qwen4-slots16/`.

**Falsified if:**
- any check figure or any text changes;
- or wired memory falls by less than 0.35 GB.
