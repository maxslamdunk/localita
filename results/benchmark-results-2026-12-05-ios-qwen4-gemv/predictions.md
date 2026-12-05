# Qwen4 one-token int8 GEMV on the iPhone 17: predictions

Written before the runs.

## Change

- **New kernel:** decode's 8-bit resident projections take `qwen4_int8_gemv_f16` instead of the T-token
  matmul `qwen4_int8_mm_f16`. The new kernel uses 16-byte weight loads and four rows per simdgroup, which
  share each load of x.
- **Projections covered:** DeltaNet in/out, attention q/k/v/o, hyper-connection down/up, shared expert,
  PLE and the head.
- **Not covered:** the routed experts (4-bit, their own kernel).
- **Switch:** `--qwen4-no-gemv` gives arm A (old), the default gives arm B (new). One binary.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted).
- Harness `--autorun --qwen4 --qwen4-generate --max-new 256 --slots 24`, greedy, default 35-token prompt
  (not `real-generation-v1`).
- Order A B B A, with a 5-minute cooldown between runs.
- Plus one profiled run per arm (`--qwen4-gpu-profile`), not quoted as tok/s.

## Baseline

From the 2026-12-05 profiled run, at 24 slots and 64 tokens, GPU ms per decode forward:

| block | ms |
| --- | --- |
| deltanet | 46.4 |
| head | 24.0 |
| routed | 22.3 |
| hc | 22.1 |
| full-attn | 12.6 |
| shared | 7.4 |
| router | 1.5 |
| **total** | **137.4** |

- The resident 8-bit bytes per token add up to about 2.37 GB, read at about 23 GB/s.
- Unprofiled at 256 tokens: 3.408 tok/s, `cb1-wait` 140 ms per forward, `io` 124 ms per forward.

## Predictions

1. **Profiled GPU time per decode forward:**
   - deltanet −40 to −60% (to 19–28 ms);
   - head −40 to −65% (to 8–14 ms);
   - full-attn −35 to −60%;
   - shared −25 to −55%;
   - hc −20 to −45% (it also runs norm and mix kernels the change does not touch);
   - routed and router unchanged (±10%).
2. **`cb1-wait` per forward:** −35 to −65 ms.
3. **Decode tok/s:** +12 to +28%.
4. **Prefill:** unchanged (±5% on its `io` and GPU wait), because prefill's T > 1 keeps the matmul.

**Controls:**
- `io` per forward and the hit rate should stay within ±8% and ±1 point.
- The summation order changes, so greedy text need not be byte-identical. As a quality control, the layer
  check (`--qwen4-check`) should keep prefill top-1 at 2/2 and teacher-forced decode top-1 at ≥ 45/48.

**Mechanism:**
- The matmul kernel, run at T = 1, gives each lane two byte loads per 64-column group, with an 8-token
  inner loop of which seven are dead. That leaves too few bytes in flight to use the memory bus.
- The GEMV issues 16-byte loads for four rows at once.

**Falsified if:**
- deltanet GPU time falls less than 25%;
- `cb1-wait` falls less than 20 ms;
- the layer check's decode top-1 drops below 44/48.
