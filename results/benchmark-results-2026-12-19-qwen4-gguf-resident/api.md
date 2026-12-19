# `Qwen4GGUFLinear`: the encode API for Phase 5

Phase 4b's kernels for Qwen4's resident GGUF projections. They are not wired
into `Qwen4ForwardRunner`. This note is for whoever wires them in Phase 5. The
source is `Sources/TurboFieldfare/Kernels/Quant/Qwen4GGUFLinear.swift`, with
the shaders in `Sources/TurboFieldfare/Metal/Quant/qwen4_gguf_linear.metal`
and the block decoders in `qwen4_gguf_loader.metal`.

## What it computes

`y[t, r] = Σ_k W[r, k] · x[t, k]`, for `r` in `0..<m`, `k` in `0..<n` and `t`
in `0..<t`. It accumulates in FP32, and `x` and `y` are FP16. There is no
bias, scale or activation: those stay in the runner's own kernels.

- **`W`** is the GGUF tensor's bytes as stored: `m` rows of `rowBytes(cols: n)`.
  GGUF `ne0` is `n` (the input) and `ne1` is `m` (the output). The bytes are
  not repacked. They are read in place from the mmapped weights `MTLBuffer`.
- **Types** (`Qwen4GGUFTensorType`, raw value = ggml's `ggml_type`):

  | Case | Raw value | Values per block | Bytes per block |
  | --- | --- | --- | --- |
  | `.q8_0` | 8 | 32 | 34 |
  | `.q4K` | 12 | 256 | 144 |
  | `.q5K` | 13 | 256 | 176 |
  | `.q6K` | 14 | 256 | 210 |
  | `.iq4xs` | 23 | 256 | 136 |
  | `.bf16` | 30 | 16 (a pseudo-block) | 32 |

  The F32 router (`ffn_gate_inp`), shared gate (`ffn_gate_inp_shexp`) and
  conv1d are BF16 in our file, so they take `.bf16`. Norms stay F32 and do
  not go through this type.

## Decode and prefill

There is one entry point. `t` picks the kernel:

| `t` | Kernel | Grid | Notes |
| --- | --- | --- | --- |
| 1, `n ≥ 512` | `qwen4_gguf_gemv_<s>` | `ceil(m / 8)` × 64 threads | 32 lanes per row, 4 rows per simdgroup |
| 1, `n < 512` | `qwen4_gguf_gemv16_<s>` | `ceil(m / 16)` × 64 threads | 16 lanes per row (`hc_*_up`, K = 256) |
| > 1 | `qwen4_gguf_mpp_<s>` | `ceil(m / 64)` × `ceil(t / 64)` × 128 threads | matrix units, 64 tokens × 64 rows, K step 64 |

**Nothing falls back.** `Qwen4GGUFLinear.kernel(t:m:n:type:)` throws
`unsupportedShape` in these cases:

- `n` is not a multiple of the block's values or of 16;
- `t > 1` and `n` is not a multiple of 64;
- `m` or `t` is 0.

`selection(t:m:n:type:)` returns the pipeline name. It throws
`matrixUnitsUnavailable` when `t > 1` on a device without MSL 4 tensor ops, and
`missingPipeline` when a pipeline is absent.

Phase 5 should call `selection` for every resident tensor at load, as
`Qwen4ForwardRunner` already does for the routed prefill, so that a gap fails
at load and not mid-prompt. The test
`Qwen4GGUFLinearTests.everyResidentShapeSelectsAFastPath` covers every
resident shape at `t` = 1, 2, 70 and 1024.

## The calls

```swift
let linear = try Qwen4GGUFLinear(context: metal)   // builds every pipeline once

// Its own compute encoder, on a command buffer:
try linear.encode(commandBuffer: cb, type: .q5K,
                  weights: weightsBuffer, weightsOffset: tensorOffset,
                  x: xBuffer, xOffset: 0, y: yBuffer, yOffset: 0,
                  m: 12_288, n: 2048, t: tokens,
                  xStride: nil, yStride: nil)

// Or into an encoder the runner already has open (no encoder per dispatch):
try linear.encode(encoder: enc, type: .q5K, weights: ..., m: ..., n: ..., t: ...)
```

## Offsets, strides and alignment

| Argument | Unit | Requirement | Why |
| --- | --- | --- | --- |
| `weightsOffset` | bytes | even | Blocks are read as `ushort`; GGUF blocks are 2-byte aligned (`Metal/AGENTS.md`). Every block size is even, so a row start is even whenever the tensor start is. |
| `xOffset` | bytes | multiple of 8 | `x` is read as `half4`. |
| `xStride` | elements between tokens | multiple of 4; default `n` | Same reason. Only `t > 1` reads it. |
| `yOffset` | bytes | even | Stored one `half` at a time. |
| `yStride` | elements between tokens | any; default `m` | Only `t > 1` reads it. |

A shape or offset that breaks these throws `unsupportedShape` before anything
is encoded.

## Sub-row ranges of fused tensors

Rows are independent, so any row range `[r0, r1)` of a fused tensor is just a
smaller matrix. No block straddles two rows. Pass:

- `weightsOffset = tensorOffset + r0 * type.rowBytes(cols: n)`;
- `m = r1 - r0`;
- `y` and `yOffset` pointing at the destination of that part.

For a destination laid out `[t, width]`, pass `yStride = width`.

- **`attn_qkv_gate`** (`n` = 2048, `m` = 12,288; Q4_K, Q5_K or IQ4_XS). There
  are two ways to run it:
  - **One dispatch**, into a `[t, 12288]` buffer (`yStride` 12,288 or the
    default). Downstream kernels then read the Q, K, V and gate parts at their
    column offsets with stride 12,288.
  - **One dispatch per part**, each with its own `weightsOffset`, `m`, `y` and
    `yStride`. Use this when the parts must land in separate buffers.

  One dispatch costs the least at `t = 1`: four GEMVs of a quarter of the rows
  each pay four launches for the same bytes. The part boundaries are in the
  runner's Qwen4 config; this API takes any row range.
- **`ssm_beta_alpha`** (`.bf16`, `n` = 2048, `m` = 64). The same applies. At
  `m` = 64 a single dispatch is one MPP tile row, or 8 GEMV threadgroups, so
  split it only if the consumers need separate buffers.

## Numerics

- Each kernel's block decode is bit-exact against ggml's `dequantize_row_*`.
  The decode-only kernels `qwen4_gguf_dequant_<s>` are checked against the CPU
  reference `GGUFResidentReference`, which is itself hashed against ggml on 32
  golden blocks per type (llama.cpp@e922afc).
- The GEMV applies each 16-value chunk's scale and minimum once
  (`dot16`), so its sum order differs from a dequantize-then-dot.
- The MPP path rounds the decoded weights to FP16 in threadgroup memory.
- Both stay inside `Tolerance.fp16Reduction` against the FP32 reference.
