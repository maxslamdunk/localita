# Qwen4 prefill projections on the matrix units on the iPhone 17: predictions

Written before the runs.

## Change

`qwen4_mpp_int8_affine_f16` runs prefill's 8-bit projections as `matmul2d` tiles (64 tokens × 64 rows
× 128 of K) on the matrix units, with FP32 accumulation. It applies where a chunk has at least 16
tokens and the output row count is a multiple of 128. The other cases, and decode, keep their
kernels. On the M1 it matches the CPU reference within a relative error of 3.6e-4 on 9 shapes
(`Qwen4LinearTests`). Switch: `--qwen4-no-mpp`.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), GEMV on, 24 slots, prefill read overlap on.
- `--autorun --qwen4 --qwen4-generate --case medium-review --max-new 32 --slots 24 --qwen4-warm read
  [--qwen4-no-mpp]`, greedy.
- Order: off, on, on, off, with a 5-minute cooldown between runs.
- Then one profiled run per arm (`--qwen4-gpu-profile`), not quoted as speed.
- Then the layer check against the reference dumps with the matrix units on (`--qwen4-check`).

## Baseline

The profiled run of 2026-12-05 (matrix units and overlap off, cold), medium case: prefill GPU time
13.16 s.

| block | s |
| --- | --- |
| deltanet | 4.55 |
| routed | 3.89 |
| hc | 1.83 |
| full-attn | 1.43 |
| router | 0.79 |
| shared | 0.55 |

Every block but the routed experts runs 8-bit projections. The DeltaNet block also holds its scan,
which this change does not touch. Its share is unknown, so the ranges are wide.

## Predictions

1. **Profiled GPU time per block:**
   - deltanet 1.5–3.0 s;
   - hc 0.5–1.2 s;
   - full-attn 0.5–1.0 s;
   - shared 0.15–0.4 s;
   - router 0.25–0.8 s;
   - routed experts within ±10%.
2. **Prefill GPU wait: −3.0 to −6.5 s**, so prefill falls by the same.
3. **Prefill `io`: within ±5%.**

**Controls:**
- Experts read within ±1%. Routing can flip on near ties, so the count is not exact.
- Decode tok/s within ±8%: one-token steps never use the kernel.
- Each arm reproduces its own text. The arms may differ from each other.

**Quality gate (`--qwen4-check`, 4 prompts):**
- prefill top-1 4/4;
- decode teacher-forced top-1 at least 90/96 (93/96 without it, GEMV check);
- worst layer relative error at most 0.52, which is 1.5× the 0.349 without it.

**Mechanism:** the scalar T-token matmul spends about 31 ms of GPU per prompt token. The matrix units
do the same multiply-adds several times faster, as they did for Gemma's routed experts (5.4×, PF-19).

**Falsified if:**
- the GPU wait falls less than 1.5 s;
- or the gate fails.
