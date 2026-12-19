# Prefill experiments

<a id="pf-21"></a>
### PF-21: Qwen4 i-quant routed prefill on the matrix units (iPhone 17)

- **Hypothesis:** Qwen4's routed prefill ran "simple" kernels that decode
  each i-quant row again for every token, 34.5 of 56.4 GPU-seconds on the
  long prompt. Decoding a tile of blocks to half once, then `matmul2d`, as
  [PF-19](#pf-19) did for Gemma, should take most of that off.
- **Variants tested:** one tile loader per i-quant type (IQ1_M to IQ3_S,
  `decode16`), feeding `qwen4_moe_iq_mpp_*`; KS = 32, DOWN_KS = 32, DR = 64
  after a sweep on the A19. Two builds installed over each other, long and
  medium A B B A.
- **Evidence:** long prefill 62.74 / 69.92 → 46.76 / 46.44 s (**−25.5%**),
  `gpu_wait` 36.9 / 38.9 → 20.7 s, reads and decode unchanged. Prefill bytes
  −0.15% (long), +0.05% (medium). Medium was confounded by `serious` thermal
  in both B runs.
- **What changed the conclusion:** the "identical prefill bytes" control
  missed. B writes routed outputs in FP16, which moves later layers' routing
  by a few experts.
- **Final disposition:** Production; the simple kernels were deleted
  (`results/benchmark-results-2026-12-18-ios-qwen4-iq-prefill-mpp/`).
- **Lesson:** Prefill bytes are exact only while the numerics are. A kernel
  that rounds differently changes routing, so the control becomes "within a
  fraction of a percent", with the text checked for a plausible divergence.

<a id="pf-22"></a>
### PF-22: Qwen4 dense prefill attention on TensorOps at head dim 256 (iPhone 17)

- **Hypothesis:** Qwen4's dense full-attention prefill (10 layers, head dim
  256, 16/2 heads) ran the scalar tiled kernel, because the TensorOps
  selector accepted only Gemma's 512/16/2 at scale 1.0. The `matmul2d`
  kernel (8 query heads × 64 keys per step), templated on head dim, should
  cut `fa-attn` from 13.5 to 6–9 s on the long prompt.
- **Variants tested:** one binary with a runtime switch
  (`--qwen4-tiled-attention`), long A B B A plus a profiling pair. Medium (one
  438-token chunk, ~0.3 s of attention) was skipped on purpose.
- **Evidence:** long prefill **−4.3 s (−9.3%)**, `fa-attn` GPU 12.17 →
  8.10 s, every other GPU phase unchanged to the millisecond. Prefill bytes
  +0.10%. Layer check unchanged.
- **What changed the conclusion:** the saving was at the low end, because
  the long prompt's third chunk runs past 2,051 positions on the sparse
  kernel, which this change leaves alone. Inferred, not split by chunk: that
  chunk is now 6.7–7.6 s of the remaining 8.1 s.
- **Final disposition:** Production, both platforms; the iOS path is
  explicit and fails loudly without the pipeline
  (`results/benchmark-results-2026-12-19-ios-qwen4-prefill-attention-tensorops/`).
- **Lesson:** On a hybrid dense/sparse prompt, size an attention change by
  the dense share of the time, not by the kernel's own speedup.

[Previous: Attention and KV cache](05-attention-and-kv-cache.md) |
[Experiment inventory](../EXPERIMENT_INVENTORY.md) |
[Optimization journey](../../OPTIMIZATION_JOURNEY.md) |
[Next: Fusions, head, and orchestration](07-fusions-head-and-orchestration.md)

Production prefill uses 128-token chunks, projection-specific GEMV/QMM
selection, bounded staged affine MPP for INT4 projections, and batched routed
MoE. Several candidates improved one shape, allocation count, or host but
failed the M2 long-row gate.

| Current result | Disposition |
| --- | --- |
| Chunk 128, staged affine MPP, and batched routed MoE | Production |
| TensorOps full attention | Production when the pipeline builds; Apple8 M2 verified; tiled fallback when unavailable or incompatible |
| Shared/fetch overlap v3 | Rejected and removed |
| Shared INT8 QMM, deeper lookahead, and argument-buffer rings | Rejected on M2 |

## Shape and scheduling

<a id="pf-01"></a>
### PF-01: Mixed QMM and GEMV dispatch

- **Hypothesis:** Matrix kernels help only where token count and projection shape
  amortize setup.
- **Variants tested:** QMM and repeated GEMV by projection at `T = 32`.
- **Evidence:** QMM was slower for full Q and neutral for SWA Q; KV/O and
  other projection families benefited.
- **What changed the conclusion:** The
  shape matrix replaced a single global rule.
- **Final disposition:** Production
  policy.
- **Lesson:** Select prefill kernels by projection and shape.

<a id="pf-02"></a>
### PF-02: Chunk size 128

- **Hypothesis:** Larger chunks would amortize per-chunk work without breaking
  the 8 GB budget.
- **Variants tested:** 32 and 128 tokens per chunk on M2.
- **Evidence:** Prefill fell from 15.80 to 9.34 s at 121 tokens, 49.80 to 26.61 s
  at 527, and 92.89 to 52.35 s at 1017.
- **What changed the conclusion:** Nothing;
  memory and correctness gates passed.
- **Final disposition:** Production.
- **Lesson:** A configuration sweep can unlock more than a new kernel.

<a id="pf-03"></a>
### PF-03: Deeper tile lookahead

- **Hypothesis:** Two pending tiles and four experts per tile would hide more
  expert reads.
- **Variants tested:** Production depth one/eight experts and depth
  two/four experts.
- **Evidence:** The candidate regressed 527-token prefill from
  26.61 to 33.38 s and 1017 from 52.35 to 73.88 s because tile dispatches
  doubled.
- **What changed the conclusion:** Scheduling cost exceeded hidden I/O.
- **Final disposition:** Rejected.
- **Lesson:** More lookahead is useful only when
  it does not multiply dispatch work.

<a id="pf-04"></a>
### PF-04: SIMD-cooperative routed MoE

- **Hypothesis:** SIMD cooperation would accelerate grouped routed prefill.
- **Variants tested:** Row/expert-parallel and SIMD-cooperative kernels.
- **Evidence:** Kernel time regressed from 1.410 to 4.619 ms.
- **What changed the conclusion:** Cooperation removed useful row and expert
  parallelism.
- **Final disposition:** Rejected and removed.
- **Lesson:** The decode
  parallelism lesson also applies to prefill's grouped expert work.

<a id="pf-05"></a>
### PF-05: Shared-expert INT8 QMM v2

- **Hypothesis:** The dense shared expert should use QMM once token count exceeds
  the `M = 1` regime.
- **Variants tested:** Legacy GEMV, full QMM v2, and a phase-1
  hybrid.
- **Evidence:** QMM was faster for `M >= 16` and slower at `M = 1`. Medium rows
  improved modestly, but the final 1017-token M2 row regressed from 45.59 to
  52.01 s. The hybrid beat legacy but not full v2.
- **What changed the conclusion:**
  Long-row M2 behavior broke the shape-local promotion case.
- **Final disposition:** Rejected as production.
- **Lesson:** A mixed-length policy needs
  representative short, medium, and long gates.

## Allocation and overlap

<a id="pf-06"></a>
### PF-06: Routed metadata reduction

- **Hypothesis:** One sorted-pair buffer could replace three routed metadata
  buffers.
- **Variants tested:** Three-buffer and one-buffer grouping.
- **Evidence:** Allocations fell from 90 to 30 in the small case and 360 to 120
  in the larger case.
- **What changed the conclusion:** No throughput claim was
  needed; the change improved bounded allocation and clarity.
- **Final disposition:** Production; bounded-allocation cleanup.
- **Lesson:** Record allocation improvements
  without inventing a speed result.

<a id="pf-07"></a>
### PF-07: Argument-buffer reuse v1

- **Hypothesis:** Reusing bindings across streamed tiles would reduce encoder
  work.
- **Variants tested:** Per-tile allocation and a first reuse design.
- **Evidence:** The candidate failed its runtime gate and raised lifetime
  concerns.
- **What changed the conclusion:** Allocation reduction did not improve
  the production schedule.
- **Final disposition:** Rejected and removed.
- **Lesson:** GPU resource reuse requires both lifetime proof and wall-time value.

<a id="pf-08"></a>
### PF-08: Argument-buffer ring v2 and v3

- **Hypothesis:** A small ring could eliminate most argument-buffer allocations.
- **Variants tested:** Per-dispatch allocation and two ring designs on M2 and M5.
- **Evidence:** Allocations fell from 21,217 to two, but M2 1,017-token prefill
  and TTFT regressed about 9%. On M5, v3 improved prefill and TTFT by only
  0.2-0.3%, below the 2% action gate, and one 527-token repeat reversed
  direction slightly.
- **What changed the conclusion:** Allocation count moved dramatically while wall time did not.
- **Final disposition:** Rejected and removed.
- **Lesson:** Mechanism counters are
  diagnostics, not acceptance metrics.

<a id="pf-09"></a>
### PF-09: Shared/fetch overlap on M2

- **Hypothesis:** Decode's shared-MLP/I/O overlap would transfer to chunked
  prefill.
- **Variants tested:** Serial and overlapping shared expert/fetch paths.
- **Evidence:** The candidate improved 121 and 527 tokens by about 1% and 5.3%,
  then materially regressed 1017 tokens.
- **What changed the conclusion:** The
  long M2 row reversed the short and medium gains.
- **Final disposition:**
  Rejected on production M2.
- **Lesson:** A successful decode schedule may not
  transfer to long prefill.

<a id="pf-10"></a>
### PF-10: Shared/fetch overlap v3 on M5

- **Hypothesis:** M5 scheduling and tensor paths might change the overlap
  trade-off.
- **Variants tested:** Balanced, thermally controlled control/candidate rows
  at 527 and 1017 tokens.
- **Evidence:** The candidate improved about 2.2-2.3% at
  both lengths.
- **What changed the conclusion:** The balanced M2 revalidation was
  order-sensitive and materially regressed long prefill. The user judged the
  2.2-2.3% M5 gain too small to justify a separate scheduler branch.
- **Final disposition:** Rejected and removed.
- **Lesson:** A small host-specific win may cost more complexity than it
  returns.

## Installation and startup policy

<a id="pf-11"></a>
### PF-11: Trusted installation receipt

- **Hypothesis:** A trusted receipt could skip model SHA verification and reduce
  time to first token.
- **Variants tested:** Full hash and receipt-trusted load.
- **Evidence:** The receipt avoided 6.741 s of hashing in one 527-token
  attribution row. Clean medians improved 37.95% at 121 tokens and 11.52% at
  527, but regressed 38.65% at 1,017 because full hashing had warmed expert-file
  pages.
- **What changed the conclusion:** The switch changed
  integrity semantics and cache state.
- **Final disposition:** Conditional integrity policy, not a production
  kernel-speed claim.
- **Lesson:** Separate trust policy from
  compute performance.

## Production compute paths and gates

<a id="pf-12"></a>
### PF-12: Staged affine MPP INT4

- **Hypothesis:** Expand only a 32x64 affine INT4 tile into 4 KiB threadgroup
  memory, then use MPP matmul without a full expanded buffer.
- **Variants tested:**
  Packed QMM and bounded staged MPP across projection shapes and quality
  endpoints.
- **Evidence:** Weighted M128 work improved about 73.8%; stable
  512-token prefill improved 11.421% and TTFT 10.947%. A 36-endpoint quality gate
  passed.
- **What changed the conclusion:** An initial 0.09375 logit delta had
  caused a false rejection; distributional quality showed acceptable or improved
  behavior.
- **Final disposition:** Production; reversed rejection.
- **Lesson:**
  Bounded dequantization can unlock matrix hardware without violating the model
  memory rule. See [METH-01](09-validation-and-measurement-lessons.md#meth-01).

<a id="pf-13"></a>
### PF-13: Direct shader-local UInt4

- **Hypothesis:** A direct packed UInt4 path could avoid staged half tiles.
- **Variants tested:** Retired packed QMM, direct UInt4, and current staged MPP.
- **Evidence:** At M128, direct UInt4 beat the retired path by 68.46% but lost to
  staged MPP by 20.40%; at M32 it lost to staged MPP by 38.61%.
- **What changed the conclusion:** The current winner, not the retired baseline, set the gate.
- **Final disposition:** Rejected.
- **Lesson:** Compare new work with today's best
  path.

<a id="pf-14"></a>
### PF-14: QMM threadgroup reuse

- **Hypothesis:** Reusing activation tiles across output rows would accelerate
  the remaining packed QMM families.
- **Variants tested:** Current and reuse
  kernels by projection.
- **Evidence:** Individual families improved 3.2-9.7%
  with exact output, but fresh attribution left only about 0.41% whole-prefill
  opportunity.
- **What changed the conclusion:** Earlier promotions had shrunk the
  target.
- **Final disposition:** Rejected after re-attribution.
- **Lesson:** Local
  speedup times current share determines value.

<a id="pf-15"></a>
### PF-15: Batched routed MoE

- **Hypothesis:** Grouping same-expert token rows would amortize affine setup
  within the existing bounded scratch budget.
- **Variants tested:** Pair and
  batched routes with 495,616 bytes of scratch, isolated kernels, balanced M2
  rows, and quality endpoints.
- **Evidence:** Isolated time fell from 4943.704 to
  3415.312 microseconds, a 30.91% gain. Balanced 121/527 prefill improved about
  2.0-2.2%; quality matched the reference gate.
- **What changed the conclusion:**
  The first removal used invalid exact cross-process output comparison. A later
  same-process/distributional gate reversed it.
- **Final disposition:** Production;
  reversed rejection.
- **Lesson:** Batching can improve streamed MoE without
  expanding model-scale scratch. See
  [METH-01](09-validation-and-measurement-lessons.md#meth-01).

<a id="pf-16"></a>
### PF-16: Long prefill endpoint gate

- **Hypothesis:** Chunked production prefill would retain quality and bounded RSS
  beyond the short fixtures.
- **Variants tested:** Sixteen endpoints through 3707
  tokens against the scalar reference.
- **Evidence:** Aggregate delta-NLL was
  +0.002588; top-1 matched 16/16. Chunked RSS was 888.3 MiB versus 1517.9 MiB for
  scalar, with no model-scale heap staging.
- **What changed the conclusion:** A single sensitive 1,024-token endpoint
  outlier did not persist at neighboring lengths.
- **Final disposition:** Production validation.
- **Lesson:** Long endpoint sweeps
  separate a local tie from a systematic quality change.

<a id="pf-17"></a>
### PF-17: TensorOps full-prefill attention

- **Hypothesis:** One threadgroup could process all eight Q heads in a full
  attention GQA group, reuse K/V reads, and map QK/PV onto cooperative matrix
  operations.
- **Variants tested:** Production tiled attention, four-head grouped online
  softmax, and an eight-head TensorOps path with FP32 QK/PV accumulation.
- **Evidence:** TensorOps was 11.24x faster at isolated 16K and 11.63x at 64K.
  Same-input 32K prefill fell from 491.09 to 204.29 seconds, a 2.404x
  end-to-end speedup, with identical post-prefill RSS. Direct attention
  reference checks passed through 64K, and frozen MLX-relative endpoints
  matched top-1 at 8K/16K/32K/64K. On Apple8 M2, the same pipeline measured
  9.027-9.294x faster than tiled attention in isolation and reduced a matched
  6,784-token prefill from 419.469 to 243.100 seconds without increasing the
  measured footprint. The frozen 8K MLX-relative endpoint selected the
  reference top-1.
- **What changed the conclusion:** Exact production-logit identity falsely
  rejected a valid floating-point reduction order. Direct attention error and
  independent MLX quality gates isolated top-k routing amplification instead
  of a shader semantic defect.
- **Final disposition:** Production when the MSL 4 TensorOps pipeline builds;
  Apple8 M2 is verified. Incompatible shapes and pipeline-build failures use
  the automatic causal-tiled fallback. M3 and M4 remain unmeasured.
- **Lesson:** Reordered floating-point kernels need a direct numerical oracle
  plus model-quality gates, not identity with one reduction order.

<a id="pf-18"></a>
### PF-18: Prefill time breakdown on the iPhone 17

- **Hypothesis:** On the phone, routed-expert work and expert reads would
  dominate prefill. Storage was busy only ~20 of the long prompt's 68 s, so the
  rest needed splitting before any kernel was ported from
  [zw5/ane-fieldfare](https://github.com/zw5/ane-fieldfare).
- **Variants tested:** The `[prefill-time …]` footer, with and without
  `--prefill-profile` (the attention block split into five timed command
  buffers), and with and without `--trust-install` (no SHA-256 of the layer
  files). Seven runs: `medium-review` and `long-synthesis`, 24 slots.
- **Evidence:** The long prefill is GPU-bound: GPU busy 61–67 s of 68–79 s.
  It splits into three parts of about equal size:
  - routed experts, 23–27 s;
  - the shared expert, ~17 s, because it runs the decode GEMV once per token;
  - attention, ~17 s, almost all of it the sliding-window layers on the
    scalar tiled kernel.

  Projections take ~4 s. Storage is busy 16–26 s, about 70% of it under GPU
  work. The first-touch SHA-256 of the layer files warms the file cache, so
  the long prefill is 5–11 s faster with it than without. It costs +0.8 s on
  medium. Profiling changed no output and no wall time beyond noise.
- **What changed the conclusion:** The shared expert's share (25%) is far
  above the ~10% assumed when a Core ML shared FFN was ruled out. Attention
  is as large as routed work.
- **Final disposition:** Instrumentation kept: the footer, plus
  `TURBO_FIELDFARE_PREFILL_PROFILE`, see
  [Runtime controls](../../RUNTIME_CONTROLS.md). The sizing sets the port order
  (`results/benchmark-results-2026-11-04-ios-prefill-breakdown/`).
- **Lesson:** Split a phase by GPU timestamps before porting a kernel for it.
  The storage-busy estimate left 48 s unattributed, and that time was GPU
  compute in three equal parts, not one.

<a id="pf-19"></a>
### PF-19: Routed experts on the matrix units (iPhone 17)

- **Hypothesis:** The long prefill's routed GPU time (23 s of 68,
  [PF-18](#pf-18)) would fall several-fold on the A19's matrix hardware, and
  the routed phase would then be bounded by its expert reads.
- **Variants tested:** zw5/ane-fieldfare's `587953b` kernels against the
  thread-per-row kernels, in one binary (`--no-routed-tensorops`). Long and
  medium A B B A, short A B. The kernels use:
  - same-expert tiles of ≤32 pairs;
  - 32×64×32 `matmul2d` with FP32 accumulation;
  - FP16 activations at a power-of-two scale per pair and 64-row block;
  - gate/up loads split to `ushort` for the load-width rule.

  Two endpoint quality gates.
- **Evidence:**
  - Long prefill 67.13 → 55.19 s (−17.8%), medium −14.6%, short +0.73 s on
    one pair.
  - GPU routed time 23.2 → 4.3 s. `drain` 11.8 → 0.8 s; `fetch` unchanged at
    ~16 s.
  - Prefill bytes within 0.15%. Text identical over 32 tokens.
  - The gate inside the model's own reply passed: mean ΔNLL −0.0012 nats,
    top-1 24/24.
  - The 186 device kernel tests pass on the A19.
  - On the M1 a 43-token prompt's routed GPU time rose 0.88 → 1.70 s.
- **What changed the conclusion:** The first gate, with endpoints inside the
  user turn, failed: ΔNLL up to 3.55 nats. The model's distributions there
  are near degenerate (8–23 nats on the prompt's own next word, the same on
  the Mac and with `--prefill off`), so rounding moved them by nats. Scoring
  inside the reply, where the model is in distribution, separated rounding
  from defects.
- **Final disposition:** Production where the tensor pipelines build.
- **Lesson:** A quality gate has to sit where the model is in distribution.
  Endpoints in an instruction-tuned model's user turn measure chaos, not
  kernels.

<a id="pf-20"></a>
### PF-20: Layer at a time across chunks (iPhone 17)

- **Hypothesis:** After [PF-19](#pf-19)
  the long prompt's routed phase was bound by its reads. Each of its three
  1024-token chunks re-read about 106 of each layer's 128 experts, which 24
  slots cannot keep. Running a layer's routed experts once over the whole
  prompt would read each expert once per layer: about −60% bytes.
- **Variants tested:** The idea is from zw5/ane-fieldfare `c17d0c2`, which
  moves layers outside chunks. That alone reads the same bytes here, because
  the expert cache is per layer. So each layer's attention block and shared
  expert run chunk by chunk, into prompt-wide rows (62,000 B a token), and
  then its routed experts, reduce and tail run once over the prompt. Only a
  prompt from an empty KV qualifies, up to 4096 tokens. The A/B was
  `--no-layer-major-prefill` in one binary: long and medium A B B A, hashed,
  then long A B B A with `--trust-install`.
- **Evidence:**
  - Long prefill bytes 30,561.02 → 11,140.47 MiB (−63.5%, 3,478 reads).
  - Wall 54.52 → 44.81 s hashed (−17.8%), and 67.27 → 50.73 s trusted
    (−24.6%).
  - Text identical on the phone and on the M1. Medium (one chunk)
    unchanged. Peak footprint +132 MB.
  - On the M1 at chunk 128, long bytes fell −93.9%.
- **What changed the conclusion:** With the first-load SHA-256, the routed
  reads came mostly from the file cache: storage was busy 1.58 s for 11 GB.
  The hash reads each layer file sequentially just before that layer's
  routed step. A loaded model does not hash, so the trusted set, with real
  reads at about 11 ms, is the closer guide to a new chat.
- **Final disposition:** Production, both platforms.
- **Follow-up:** It commits nothing before its last layer, so a GPU refusal
  (a lock mid-prefill) first restarted it from zero. Since 2026-11-06 the
  retry resumes from the first unfinished layer. That needed the residual
  stream in two alternating buffers, so the rows are now 67,632 B a token
  (`results/benchmark-results-2026-11-06-ios-prefill-resume/`).
- **Lesson:** A literal port can save nothing when the cache design differs.
  Here what matters is when each expert is read, not which loop is outermost.

[Previous: Attention and KV cache](05-attention-and-kv-cache.md) |
[Experiment inventory](../EXPERIMENT_INVENTORY.md) |
[Optimization journey](../../OPTIMIZATION_JOURNEY.md) |
[Next: Fusions, head, and orchestration](07-fusions-head-and-orchestration.md)
