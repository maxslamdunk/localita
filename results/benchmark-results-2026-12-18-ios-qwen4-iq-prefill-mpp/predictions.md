# Predictions: Qwen4's i-quant routed prefill on the matrix units

Written 2026-12-19, before the phone A/B that scores it. The kernel work and
its targets are in [`targets.md`](targets.md).

## Setup

- **Device:** iPhone 17 (8 GB), Release, ISTA IQ3_XXS-mix experts.
- **Harness:** the Qwen4 harness, at `--qwen4-context 8192 --slots 25
  --max-new 1024`. Expert skipping is off, the harness default.
- **Cases:** the three `real-generation-v1` prompts.
- **Order:** A B B A per case, with 5-minute cooldowns. Battery and charging
  state are recorded at every run.
- **The two builds,** installed over each other:
  - **A** is `adf46b4`, the simple `qwen4_moe_iq_prefill_*` kernels: today's
    prefill, the same code as main's `980f54b` for Qwen4.
  - **B** is this branch: `qwen4_moe_iq_mpp_*` on the matrix units.

  There is no runtime switch because B deletes the simple kernels.
- **Profiling run:** one long-prompt `--qwen4-gpu-profile` run per build. It
  is instrumented, not a speed figure.

## Baseline

The last measurement of A's code is 2026-12-17, in
[`…-12-17-ios-qwen4-grouped-attention/logs/`](../benchmark-results-2026-12-17-ios-qwen4-grouped-attention/logs/),
build B there (non-profiled):

| | prefill_s | prefill io_s | gpu_wait_s | prefill_mib |
| --- | --- | --- | --- | --- |
| long (2951 tok, 3 chunks) | 63.81–64.76 | 21.26–21.84 | 38.05–38.78 | 29,243.8 |
| medium (438 tok) | 9.27–9.78 | 5.7–6.0 | 2.7–3.25 | 7,852.8 |
| short (74 tok) | 5.23–7.71 | ~3.8 | 1.2–3.6 | 5,200.8 |

In the profiled long run, routed GPU time is **34.54 of 56.42 GPU-s**.

## What moves, by how much

| Metric | A (predicted = baseline) | B, predicted |
| --- | --- | --- |
| Long, routed GPU-s (profiled) | ~34.5 | **2.5–6** |
| Long, `prefill_s` | ~64 | **47–53** (−17 to −27%) |
| Long, `gpu_wait_s` | ~38 | **21–27** |
| Medium, `prefill_s` | ~9.5 | **8.0–9.4** (−0.3 to −1.5 s) |
| Medium, `gpu_wait_s` | ~3 | **1.5–2.7** |
| Short, `prefill_s` | 5–8 | unchanged within its noise (±0.5 s against the A runs of the same session) |
| Peak footprint | | −5 to −12 MB (the `acts` buffer goes from 16.8 MB to 8.65 MB) |

## The controls, which should not move

- **Prefill bytes, exact.** `prefill_mib`, `experts` and `missed` are
  identical between A and B in every case. Tile composition and the plan are
  untouched.
- **Prefill `io_s`.** Unchanged within ±1.5 s: the same reads, one at a time.
- **Decode tok/s.** Unchanged within the ~8% run-to-run noise. Decode runs
  the same kernels.
- **Generated text.** Near-identical. B rounds weights and activations to
  FP16, and A computed in FP32, so the KV cache differs in the last bits.
  - The first ~32 generated tokens (the log's first two `text` lines,
    `text-head2` in `ab.sh`) should match in all three cases.
  - Whole-text SHA-256 may differ, and so may decode bytes/token once the
    text diverges.
  - Within B (B2 against B3), text is byte-identical: the kernels are
    deterministic.

## The mechanism

- **What A pays.** A decodes every i-quant weight row once per token and
  expert on the shader cores, at 172 GFLOP/s useful. A long-prompt tile of 8
  experts then costs ~10 ms of GPU work against ~6.3 ms of reads. The prefill
  overlap hides the reads behind the GPU, and the GPU is what the CPU waits
  for: `gpu_wait_s` 38 s = ~22 s of non-routed GPU work + ~13 s of routed
  overhang + handoffs.
- **What B changes.** B decodes each weight row once per 32-pair tile into
  FP16 and runs the matrix units. On the M1 this is 6.3× faster: 543 → 85.8
  ms per chunk-layer (`bench-m1-simple.txt`, `bench-m1-mpp.txt`). The A19 has real matrix units, so
  routed GPU time should fall ≥ 6×.
- **Where the long prompt lands.** The routed phase becomes bound by reads
  (~1 ms of GPU work against ~6.3 ms of reads per tile), and the routed
  overhang leaves `gpu_wait_s`. What remains is the non-routed GPU time
  (attention, DeltaNet, router, shared expert, ~22 s) plus reads (~21.6 s)
  plus CPU (~4.5 s). Hence ~49 s, not the audit's 30–35 s: reads and
  non-routed GPU time do not overlap each other.
- **Why medium and short gain less.** Medium's tiles were already close to
  bound by reads (5.9 ms GPU against 6.7 ms reads per tile), so it gains
  little. Short has almost no routed GPU work.

## What would falsify it

- Any change in `prefill_mib`, `experts` or `missed` between A and B.
- Long `prefill_s` above 55 s in B, or below 45 s. The second would mean the
  model of the wait is wrong, for example that reads were not the bound.
- Routed GPU-s above 8 in B's profile, or B's kernel benchmark under 0.6
  TFLOP/s useful on the A19.
- B2 and B3 producing different text, or the first 32 tokens differing from
  A in any case.
- Decode tok/s moving by more than ~10% in either direction.
