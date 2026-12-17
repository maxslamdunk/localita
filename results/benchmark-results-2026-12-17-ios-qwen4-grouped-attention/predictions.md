# Predictions: Qwen4 decode attention on the grouped kernel, read in place

Written 2026-12-17, before the phone runs that score it. iPhone 17 (8 GB),
Release, IQ3_XXS experts, `--slots 25` (the app's 16 affine slots).

## Why this exists

The user saw Qwen4 slow down past 2K tokens once the context could grow to
8K, and did not expect it. GPU profiles of the old build (instrumented, not
speed figures, `results/validation-results-2026-12-17-qwen4-sparse-attention/logs/prof-*.log`
and `sweep-*.log`) say where the time goes:

- **Short chats pay almost nothing for the larger context.** At 74 prompt
  tokens and 256 new, every section of `[gpu-time decode profiled]` matched
  between `--qwen4-context 2048` and `8192`, except the indexer's per-token
  key work, `idx-prep`, at **0.35 ms/forward** (~0.5% of the 64–68 ms GPU
  total). The −14% tok/s seen once (7.61 → 6.53) was run-to-run noise: in the
  profiled pair the 8192 run was the faster one (8.060 against 7.344 tok/s).
- **Long chats are slower because decode attention is slow, sparse or not.**
  `fa-attn` is 0.83–0.92 ms/forward at ~100–330 keys, **7.55** at 1,900 keys
  (still dense), and **7.83–11.50** at ~3K context, where each of the 10
  full-attention layers attends to 2,051 selected keys. Gathering those keys
  adds `idx-gather` 1.2–1.5 ms; scoring and selecting the blocks
  (`idx-scores`, `idx-select`) 1.3–1.8 ms.

Qwen4's decode attention ran the per-Q-head split-KV kernel
(`attention_decode_partial`, `useGroupedVector: false`): one threadgroup per Q
head and chunk, so each K/V row is read by all 8 Q heads of its group, with
two threadgroup barriers per key. Gemma's full layers left that kernel on
2026-10-01 for the grouped vector one, which saved 12–19 ms/token at ~3.3K
context (`results/benchmark-results-2026-10-01-grouped-attention/`).

## The change

- `attention_decode_full_grouped_vec_partial` becomes a template over head dim;
  a head-dim-256 instance serves Qwen4 (16 Q heads over 2 KV heads). Dense
  decode uses it.
- An indexed instance reads sparse rows straight from the caches through the
  selection, so the gather copy is gone.
- Both are **bit-identical** to the old path: `Qwen4IndexerTests`
  `groupedDenseDecodeMatchesBitwise` (1 to 8,192 keys) and
  `inPlaceDecodeMatchesGatherBitwise` (positions 2,051 to 8,190), and Gemma's
  `GroupedAttentionIdentityTests` still pass, on the Mac. The device kernel
  suites are run on the phone before the A/B.
- `--qwen4-ungrouped-attention` restores the old path in the same binary.

## Predictions

A = `--qwen4-ungrouped-attention` (old), B = default (new). One binary,
A B B A per case, 5-minute cooldowns. `real-generation-v1` cases,
`--qwen4-context 8192 --slots 25 --max-new 1024`.

### 1. GPU time (one profiled pair, `--qwen4-gpu-profile`, long-synthesis)

| Section, ms/forward | A (old) | B (new) |
| --- | --- | --- |
| `fa-attn` | 7.5–11.5 (as profiled) | **1.5–4.0** |
| `idx-gather` | 1.2–1.5 | **absent** |
| every other section | | within the pair's whole-run GPU ratio, ±10% |

Net GPU saving: **5–10 ms/forward** at 2,051 attended keys.

### 2. Decode tok/s (the A B B A runs, mean of the two per arm)

| Case | Context range in decode | Predicted B vs A |
| --- | --- | --- |
| short-explanation | ~75 → ~1,100, dense | **+0 to +2%** |
| medium-review | prompt → +1,024, dense | **+1 to +4%** |
| long-synthesis | ~2,950 → ~3,975, sparse | **+3 to +8%** |

Short and medium sit inside the ~8% run-to-run noise. Only the long case is
expected to clear it, and the profile in (1) is the sharper test.

### 3. Controls, which must not move

- Generated text: **byte-identical** between A and B in every case (SHA-256
  of the `.txt`). The kernels are bitwise equal.
- Expert-cache hit rate and `io` read count: identical per case (same
  routing, same tokens).
- Prefill: unchanged. Prefill attention is a different kernel; prefill
  seconds may wander with thermal.
- Peak footprint: within ±10 MB (the gather scratch stays allocated).

### 4. The context setting on short chats (separate, B build)

short-explanation, `--qwen4-context 2048` against `8192`, A B B A:

- tok/s: **−1% to +0%** (`idx-prep`'s 0.35 ms of ~130–150 ms per token).
- Text byte-identical (the indexer changes nothing below 2,052 tokens).
- Peak footprint **+0.16 to +0.19 GB** at 8192 (KV and indexer buffers).

## Mechanism

The grouped kernel loads each K and V row once per KV head instead of once
per Q head (8× fewer reads), and it reduces each score inside one
SIMD-group instead of across the threadgroup with two barriers per key.
Reading the selected rows in place removes a 2 × 2,051 × 1 KiB copy per
layer and a dispatch.

## What would falsify it

- Any byte of generated text differing between A and B: the kernel is not
  what the tests say it is on the A19.
- `fa-attn` on B above 4.0 ms/forward at ~3K context, or not below 60% of A's
  in the same profiled pair: grouping is not the lever on this GPU, and the
  cost is elsewhere (the score chain per key, or occupancy at 32 threadgroups).
- Long-synthesis B within ±2% of A, with the profile showing the saving: the
  GPU saving does not reach wall time (hidden under `io`).
- Short-chat 2048 vs 8192 worse than −3% in the A B B A mean: the larger
  context costs something the profile does not see (memory pressure, wiring).
