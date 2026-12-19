# Targets: Qwen4 runtime on format 2.0 (ISTA Phase 5), kernels

Written before the kernels, as `AGENTS.md` ("Shaders") asks. Phase 5 wires
every resident tensor of a 2.0 folder by its GGUF type. The projections go
through Phase 4b's `Qwen4GGUFLinear` unchanged (its targets and M1 results
are in `../benchmark-results-2026-12-19-qwen4-gguf-resident/`). This file
covers only the shader changes Phase 5 itself makes. The wall-clock phone
A/B of 1.x against 2.0 is Phase 7's, with its own predictions.

## What changes in Metal

Two kernels read quantized weights inside a fused step instead of through a
linear. Each gets a typed variant; neither is split, because both are a
gather plus a decode with no product to hand to `Qwen4GGUFLinear`:

| Step | 1.x kernel | 2.0 kernel |
| --- | --- | --- |
| Embedding rows into the 4 streams | `qwen4_embed_int8_streams` (8-bit affine rows, BF16 scales and biases) | `qwen4_embed_bf16_streams` (the BF16 rows read with `pread`) |
| n-gram rows into the PLE input | `qwen4_ple_dequant_rows` (72 B 4-bit records) | `qwen4_ple_dequant_rows_q8_0` (136 B Q8_0 rows) |

Seven kernels read a small per-channel vector (norm weight, `dt_bias`,
`A_log`) as BF16. In 2.0 those vectors are F32 (`resident_index.json`; the
installer narrows only the router, the shared-expert gate and `ssm_conv1d`).
Each kernel becomes a template on the vector's type. The BF16 instantiation
keeps the old name and the old body, so 1.x is the same code:

- `qwen4_hc_norm`, `qwen4_hc_mix` (`hc_*_norm`, `output_hc_norm`)
- `qwen4_attn_qk_prep` (`attn_q_norm`, `attn_k_norm`)
- `qwen4_idx_prep`, `qwen4_idx_blocks` (`indexer.q_norm`, `indexer.k_norm`)
- `qwen4_ple_gate`, `qwen4_ple_conv_add` (`ple_norm_key`, `ple_norm_query`,
  `ple_norm_conv`; `ple_conv1d` stays BF16)
- `qwen4_deltanet_gated_norm` (`ssm_norm`)
- `qwen4_deltanet_recurrent`: the 2.0 instantiation also reads F32 `ssm_a`
  (`g = ssm_a[j] * softplus(a + dt_bias)`, no `exp`) and runs in llama.cpp's
  tiled value-head order (value head j reads key head `j % 16`, not `j / 2`).

## Roofline targets (M1, about 60 GB/s achievable)

| Kernel | Bytes at T = 1024 | Floor at 60 GB/s | Target | Compared with |
| --- | --- | --- | --- | --- |
| `qwen4_embed_bf16_streams` | reads 4 MiB, writes 32 MiB | 0.63 ms | within 1.2× of the 1.x kernel at T = 1024; ≤ 20 µs at T = 1 | `qwen4_embed_int8_streams`, which writes the same 32 MiB |
| `qwen4_ple_dequant_rows_q8_0` | reads 2.1 MiB, writes 4 MiB | 0.10 ms | within 1.2× of the 1.x kernel at T = 1024 | `qwen4_ple_dequant_rows` (4-bit) |
| F32 vector variants (7 kernels) | +1 to +32 KiB of weights per dispatch | – | within 5% of the BF16 instantiation (noise) | the BF16 instantiation, same shape |
| `qwen4_deltanet_recurrent_v2` | as 1.x | – | ≤ the BF16 instantiation + 3% at T = 1 and T = 1024 | `qwen4_deltanet_recurrent` |

All of these are small next to a layer: at T = 1 every one is dispatch-bound,
and the decode forward on the phone is storage-bound (storage busy 84–86%).
The targets exist to catch a mistake (a serial loop, a strided write), not to
claim a speed-up.

## Correctness targets

- Each new or changed kernel against the CPU reference
  (`TurboFieldfareValidationSupport`), seeded `SplitMix64`, named tolerance,
  in `Tests/TurboFieldfare/Core/Kernels/**` so the device bundle compiles it.
- `qwen4_embed_bf16_streams`: bit-exact (a BF16 to F32 widening).
- `qwen4_ple_dequant_rows_q8_0`: bit-exact against `GGUFResidentReference`'s
  Q8_0 decode rounded once to FP16.
- F32 variants: an F32 vector holding BF16-representable values gives the
  BF16 instantiation's output bit for bit, and arbitrary F32 vectors stay
  inside the existing tolerances against the CPU reference.
- `qwen4_deltanet_recurrent_v2`: the same logical layer in grouped (1.x) and
  tiled (2.0) layout gives the same core output after un-permuting the heads,
  inside `Tolerance` against the reference.
