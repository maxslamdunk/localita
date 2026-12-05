# Qwen4 prefill read overlap on the iPhone 17: predictions

Written before the runs.

## Change

Prefill runs each layer's routed experts in tiles of 8. Until now each tile read its misses, ran, and
was waited for before the next tile's reads began. With the overlap, tile k+1's reads run while tile
k's GPU work does:

- tile k+1's cache plan avoids tile k's slots;
- tile k is waited for only before the shared token lists and argument buffer are rewritten.

Tiles still run in queue order, so the sums are the same. Switch: `--qwen4-no-overlap` (on by
default in this build).

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), GEMV on, 24 slots.
- `--autorun --qwen4 --qwen4-generate --case medium-review --max-new 32 --slots 24 --qwen4-warm read
  --qwen4-no-mpp [--qwen4-no-overlap]`, greedy.
  - The warm-up takes out most of the first-prefill penalty (`…-qwen4-warm/`), which would otherwise
    add about 3 s of noise to the GPU wait.
  - The matrix units are held off in both arms, because their own A/B comes next.
- Order: off, on, on, off, with a 5-minute cooldown between runs.

## Baseline

The profiled run of 2026-12-05 (`--qwen4-no-mpp --qwen4-no-overlap`, cold), medium case:
- prefill 32.98 s: `io` 15.01 s, GPU wait 16.99 s;
- 11,652 experts read;
- GPU time 13.16 s, of which routed experts 3.89 s over 1,574 tiles (2.5 ms each).

A tile's 8 reads take about 10 ms, so its GPU work fits inside the next tile's reads.

## Predictions

1. **Prefill GPU wait: −2.8 to −4.0 s.**
   - Up to 3.9 s of routed GPU work moves under the reads, less the last tile of each of the 80
     layer-chunks (about 0.2 s).
   - About 0.3 ms of handoff per tile (about 0.5 s) also goes.
2. **Prefill `io`: −3 to +8%.** The same reads, now sharing memory bandwidth with the GPU.
3. **Prefill: −2.6 to −4.2 s.**

**Controls:**
- Experts read identical (11,652), all misses: the plan changes which slot a miss lands in, not what
  is read.
- Generated text byte-identical across all four runs: the same kernels on the same bytes, in the same
  order.
- Decode tok/s within ±8%.

**Mechanism:** storage and the GPU work at the same time instead of taking turns, tile by tile.

**Falsified if:**
- the GPU wait falls less than 1.5 s;
- or the text or the expert count differs between arms.
