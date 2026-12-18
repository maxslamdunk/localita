# ISTA's F32 router, shared-expert gate and conv1d are BF16 widened (2026-12-18)

The check behind decision 1c in
[`docs/QWEN4_ISTA_MIGRATION.md`](../../docs/QWEN4_ISTA_MIGRATION.md#phase-1-scope-decisions-the-user-makes).
[`check_f32_low_bits.py`](check_f32_low_bits.py) range-reads every F32
`ffn_gate_inp` (router, 40), `ffn_gate_inp_shexp` (shared-expert gate, 40) and
`ssm_conv1d` (30) tensor of layers 0–39 from ISTA's IQ3_XXS GGUF at the pinned
revision `44ffdcf`, about 85 MB in all, and counts values whose low 16 bits
are not zero. Output: [`check_f32_low_bits-output.txt`](check_f32_low_bits-output.txt).

**Result: 0 of 110 tensors have a value with non-zero low bits.** Every value
is exactly a BF16 number widened to F32, so storing these tensors as BF16
(truncating the low half) is lossless: a relayout, not a requantization.
That saves 41.9 MB (router), 0.2 MB (shared-expert gate) and 2.0 MB
(conv1d) of wired memory.

The norm weights, `ssm_a` and `ssm_dt.bias` do have non-zero low bits (the
converter computed them in F32) and stay F32; they total under 3 MB.
