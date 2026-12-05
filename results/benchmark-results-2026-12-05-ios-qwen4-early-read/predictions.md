# Qwen4 early expert read on the iPhone 17: predictions

Written before the runs.

## Change

This is Gemma's early read (CACHE-10), on the same streamer machinery: staging buffers, adoption into
the planned slot, and a skipped foreground read.

- During layer L's GPU pass (cb1), layer L+1's router scores layer L's router input into a separate
  logits buffer.
- After layer L's own reads, the `N` best-scoring experts that L+1's cache does not hold are read into
  staging buffers.
- L+1's plan adopts each staged expert it misses.
- The guess is the unfitted router guess. No fitted guess exists for Qwen4.
- Decode only: prefill never issues one.
- Switch: `--qwen4-early-read N`, with 0 for off.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), GEMV on, 24 slots, no warm-up.
- `--autorun --qwen4 --qwen4-generate --case short-explanation --slots 24 --qwen4-early-read N`
  (max-new 1024, greedy).
- Order: N = 0, 1, 2, 2, 1, 0, with a 5-minute cooldown between runs.

## Baseline

From the 2026-12-05 benchmark's `short-1` (GEMV on, the same case):

- 4.001 tok/s, 547 tokens;
- `io` 118.3 ms and `cb1-wait` 111.0 ms per forward;
- hit rate 71.61%, so about 91 misses per token, at about 1.30 ms of `io` each.

The storage idle window per layer is about `cb1-wait` / 40 = 2.8 ms, which is two reads long.

## Predictions

1. **N = 1 against 0:**
   - live precision (used / issued) 0.45–0.65. Gemma's unfitted guess was 0.55–0.61, and Qwen4's
     hyper-connections may make layer L's router input a worse stand-in for L+1's;
   - `io` −18 to −32 ms per forward;
   - `cb1-wait` +0 to +4 ms (one more 256×2048 router per layer);
   - **tok/s +7 to +14%**;
   - decode bytes/token +14 to +24%: about 39 early reads per token, of which the wasted ones add bytes.
2. **N = 2 against 1:**
   - the second read's precision is 0.25–0.45;
   - tok/s between −8% and +8%.
   - Qwen4's reads are 1.9 MB against Gemma's 3.4 MB, so two fit the window where Gemma's two did not.
     But each wasted read still occupies storage when the next layer's foreground reads begin.

**Controls:**
- Hit rate identical across arms (the plan does not change).
- Generated text byte-identical across all six runs: adopted bytes are the same bytes.
- Prefill bytes and time unchanged.

**Mechanism:** storage sits idle during each layer's GPU pass. Reading a likely miss then takes it off
the next layer's serial `io`.

**Falsified if:**
- N = 1 changes the text or the hit rate (a correctness bug, not a miss);
- or N = 1's `io` falls less than 10 ms per forward;
- or N = 1's precision is under 0.35.
