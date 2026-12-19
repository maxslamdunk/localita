# Predictions: Qwen4 prefill attention on the TensorOps kernel (head dim 256)

Written 2026-12-19, before any phone run of the change (code at `d6f211e`).
Audit item 4 in
`results/research-results-2026-12-18-qwen4-inherited-assumptions/results.md`.

## The change

Qwen4's dense full-attention prefill (10 layers, head_dim 256, 16 query heads
over 2 KV heads, scale 1/16) ran the scalar tiled kernel, one threadgroup per
query and head, because `Qwen4FullAttention` asked for `.causalTiled`
outright and the TensorOps selector accepted only Gemma's 512/16/2 at scale
1.0. The TensorOps kernel (`matmul2d`, 8 query heads × 64 keys per step, FP32
scores and accumulation) is now a template over head dim with a 256
instantiation. Only dense prefill moves: decode (T = 1) and the sparse
prefill past 2,051 positions (`qwen4_attn_prefill_sparse`) run the same
kernels as before.

## Protocol

- iPhone 17, one binary, runtime switch: **A** = `--qwen4-tiled-attention`
  (the old kernel), **B** = default (TensorOps).
- `--autorun --qwen4 --qwen4-generate --qwen4-context 8192 --slots 25
  --max-new 1024`, the app's other defaults, as the 2026-12-17 runs.
- **long-synthesis** (2,951 tokens, 3 chunks: two dense, one sparse) A B B A,
  then **medium-review** (438 tokens, one dense chunk) A B B A; 5-minute
  cooldowns. Battery level, charging state and thermal state recorded at every
  run; stop if the battery is under 25% or Low Power Mode is on.
- One profiling pair on long with `--qwen4-gpu-profile` (A, then B), labelled
  profiling, for the `fa-attn` figure. Not a speed figure.
- Base: main at the time of the run (stated in results.md), which will
  include the 4a routed-prefill change if it has merged. The prediction is
  about the A/B delta, which the switch isolates.

## What moves

| Metric | Prediction | Basis |
| --- | --- | --- |
| Long `fa-attn` GPU s (profiling) | **13.5 → 6–9 s** (−4.5 to −7.5 s) | 13.53 s on 2026-12-17 covers all 3 chunks. The two dense chunks hold 2.10M of the 3.95M query–key pairs per head (53%); the sparse third chunk keeps its kernel. Dense part ≈ 5.4–8.1 s (40–60% of the time, the sparse kernel's per-pair cost being unknown), and TensorOps runs it 4–10× faster (9–11× for Gemma at 512, PF-17; the 8×64×256 tile is half as deep, so less efficient). |
| Long prefill wall | **−4 to −7.5 s** (about −6 to −12% of ~64 s) | Prefill attention sits in `cb1` before the layer's router, not under a read, so GPU time saved is wall time saved, nearly 1:1. |
| Medium prefill wall | **−0.1 to −0.4 s** (of ~9.4 s; inside run-to-run noise) | One dense chunk, 0.10M pairs per head: ~0.3 s of attention today. |
| Long and medium decode tok/s | **unchanged** (±8%, noise) | Decode kernels untouched. |

## Controls

- **Prefill bytes: within ±0.5%, not necessarily identical.** The TensorOps
  kernel is not bit-identical to the tiled one (different reduction order), so
  hidden states shift by FP16 rounding, and a few later routing decisions can
  flip. The 4a change saw ~0.1% from the same mechanism.
- **Generated text: not byte-identical.** Same mechanism; greedy text may part
  after some tokens. What must hold: the layer check against the existing fp32
  dumps (`--qwen4-check`) stays at its current level, prefill top-1 4/4 and
  decode top-1 within 3 of today's 92/96.
- Decode bytes/token and hit rate: within noise (±3%), since only the text
  path can move them.
- `fa-qkv`, `idx-*`, routed, deltanet GPU figures in the profiling pair:
  unchanged within the ~40% whole-run GPU-speed noise; read `fa-attn`'s share
  of total GPU time beside its seconds.

## Mechanism

The tiled kernel computes each score as a threadgroup reduction over 256
lanes, one key at a time, so the GPU spends most of its time in barriers and
scalar FMAs (48 GFLOP/s measured on the long prompt). The TensorOps kernel
does 8 heads × 64 keys per `matmul2d` on the matrix units and reuses each
key tile across the 8 query heads that share it.

## What would falsify it

- `fa-attn` on long above 10 s, or long prefill wall improving by under 3 s:
  the dense share or the speedup is smaller than assumed.
- Long prefill wall improving by more than 9 s: the dense share was
  mis-estimated, or the sparse kernel changed (it should not).
- Decode tok/s moving beyond noise, or the layer check getting worse beyond
  the stated bounds: something other than dense prefill attention changed.
