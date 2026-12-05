# Qwen4 prefill chunk 256 against 1024 on the iPhone 17: predictions

Written before the runs.

## Change

The harness's `--qwen4-chunk N` sets the prefill chunk; the runtime's default is 256. Each chunk reads,
for every layer, the experts its own tokens route to, so an expert two chunks both use is read twice.
The medium prompt (438 tokens) runs as 256 + 182 at the default and as one chunk at 1024.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), GEMV on, 24 slots, the other prefill switches
  (read overlap, matrix units) at their defaults in this build.
- `--autorun --qwen4 --qwen4-generate --case medium-review --slots 24 --max-new 128 --qwen4-warm read
  --qwen4-chunk N`, greedy. The warm-up takes out most of the first-prefill penalty, about 3 s of
  noise.
- Order: 256, 1024, 1024, 256, with a 5-minute cooldown between runs.

## Baseline

The 2026-12-05 benchmark's medium runs (chunk 256): prefill 32.2–32.7 s, `io` 14.6–15.0 s, GPU wait
16.8 s, 11,652 experts read, all misses. Peak footprint 2.14 GB.

## Estimate of the reads

A power law `unique(n) ∝ n^a` through the short prompt (74 tokens, 114.8 experts per layer) and the
medium prompt's two chunks (291 per layer together) gives `a ≈ 0.22`, and 170 per layer for one chunk
of 438: about 6,800 reads. Gemma's medium prefill fell 42.1% for the same change (PF, 2026-09-22).

## Predictions

1. **Experts read: 6,300–7,600** (−35 to −46%).
2. **Prefill `io`: 7.9–9.5 s** (about 1.25 ms per read).
3. **Prefill GPU wait: −0 to −2.5 s.** The same tokens go through the same projections; fewer, fuller
   routed tiles save some fixed cost per tile.
4. **Prefill: −5 to −9 s** against the 256 arm. (Stated as a difference because the warm-up and the
   other prefill changes move the 256 arm away from the benchmark's 32.2–32.7 s.)
5. **Peak footprint: +130 to +200 MB**, since scratch is sized from the chunk cap (about 200 KB per
   token), whatever the prompt's length.

**Controls:**
- Decode tok/s within ±8%.
- Each arm reproduces its own text exactly. The arms may differ from each other: the chunk boundary
  changes the summation order in the DeltaNet scan and attention.

**Mechanism:** an expert used by both chunks is read once instead of twice.

**Falsified if:**
- reads fall less than 25%;
- or the 1024 arm's peak footprint rises more than 300 MB.
