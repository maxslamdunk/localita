# ISTA's GGUF tensors against the runtime's MLX tensors

How every resident tensor family in ISTA's GGUF
(`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@44ffdcf`, split 1 IQ3_XXS and the split 2
Q8_0 n-gram table) relates to the tensor the runtime reads today from
`unsloth/Qwen4-35B-A3B-MLX-4bit@f8a5065`. This is for Phase 5 of
[the migration](../../docs/QWEN4_ISTA_MIGRATION.md). It is measured, not read
off the converter: [`mapping_check.py`](mapping_check.py) dequantized both sides
on layers 0, 1, 38 (linear attention), 3, 39 (full attention), PLE layer 1, the
globals and the n-gram table, and compared them row by row
([`raw/mapping_check.json`](raw/mapping_check.json),
[log](raw/ista-ref-mapping-30734490.log)). The transforms match llama.cpp's
converter at 845648f8 (`conversion/qwen4exp.py`, `conversion/qwen.py`).
The routed experts are out of scope: the runtime has read ISTA's experts since
2026-12-13.

## How to read the numbers

The metric is relative RMS per row, `||gguf - mlx|| / ||mlx||`, with the median
and the worst row. Unrelated rows give about 1.3 to 1.4. Two 8-bit
quantizations give about 0.01. BF16 against MLX 8-bit gives 0.005 to 0.009, and
that error is MLX's: GGUF holds the original BF16. 4- to 6-bit ISTA types against
MLX 8-bit give 0.02 to 0.10. A permutation is settled by block matching: each
GGUF block of rows (one head) is compared with every MLX block, and the
best match must be the predicted one. The second-best match sits at 0.8 to 1.3,
so no match is ambiguous.

## Conventions

- **Shapes.** GGUF lists dims as `[ne0, ne1]` = `[in, out]`. In memory, rows
  are the output dimension and each row is contiguous. That is the same layout
  as MLX `[out, in]`, so "as is" below means the same row order.
- **Tiled value heads.** In linear-attention layers, llama.cpp's converter
  stores the 32 DeltaNet value heads in **tiled** order, not grouped:
  **GGUF value head `n` = MLX value head `(n % 16) * 2 + n / 16`**. So in GGUF
  order, value head `n` reads key head `n % 16`. In MLX order it reads key
  head `n / 2`. The data confirms the permutation in every tensor it touches,
  with 100% of blocks as predicted. Where a tensor mixes key and value parts,
  only the value part is permuted.
- **Norm weights.** Every norm the runtime folds to `1 + w` is stored as `1 + w`
  in the GGUF too, in F32 computed from the BF16 `w`. MLX holds `1 + w` rounded
  to BF16, hence the 0.0017 to 0.002 differences. `ssm_norm`
  (`linear_attn.norm`) is unshifted on both sides.
- **"BF16 widened".** F32 tensors whose low 16 bits are all zero hold BF16
  values exactly: `ffn_gate_inp`, `ffn_gate_inp_shexp`, `ssm_conv1d`,
  `ssm_dt.bias`, `ssm_norm`. They can be stored as BF16 losslessly
  (decision 1c). `ssm_a` and the folded norms are real F32.

## The table

Layer sets: linear = the 30 layers with `L % 4 != 3`, full = the 10 with
`L % 4 == 3`, all = 0 to 39. `blk.40` is the MTP head; skip it. "rel" is median / worst row.

| GGUF tensor | Layers | Type in ISTA's file | GGUF dims | MLX tensor (today) | Transform from MLX semantics to GGUF | rel, measured |
| --- | --- | --- | --- | --- | --- | --- |
| `blk.L.attn_qkv_gate.weight` | linear | Q4_K / IQ4_XS / Q5_K (per layer) | [2048, 12288] | `linear_attn.in_proj_qkv` (8192 rows) ++ `in_proj_z` (4096 rows), 8-bit | Rows `0:2048` q (16 heads × 128) and `2048:4096` k: as is. Rows `4096:8192` v and `8192:12288` z (gate): 32 heads × 128 in tiled order | 0.090–0.101 / 0.146; identity 1.26 |
| `blk.L.ssm_beta_alpha.weight` | linear | BF16 | [2048, 64] | `in_proj_b` ++ `in_proj_a` (32 rows each), 8-bit | Rows `0:32` = **b (beta)**, `32:64` = **a (alpha)**, each in tiled head order | 0.0068–0.0086 / 0.010; identity 1.3 |
| `blk.L.ssm_a` | linear | F32 | [32] | `linear_attn.A_log` | `ssm_a = -exp(A_log)`, tiled head order | 2e-8 (F32 rounding) |
| `blk.L.ssm_dt.bias` | linear | F32 (BF16 widened) | [32] | `linear_attn.dt_bias` | tiled head order | 0 (exact) |
| `blk.L.ssm_conv1d.weight` | linear | F32 (BF16 widened) | [4, 8192] | `linear_attn.conv1d.weight` [8192, 4, 1] BF16 | `[channel][tap]` as MLX (squeezed). Channels `0:4096` (q, k) as is, `4096:8192` (v) in tiled order, 128 per head | 0 (exact) |
| `blk.L.ssm_norm.weight` | linear | F32 (BF16 widened) | [128] | `linear_attn.norm.weight` | as is. Shared by all heads, so no reorder; not `1 + w` (`1 + MLX` would give 0.5) | 0 (exact) |
| `blk.L.ssm_out.weight` | linear | Q6_K / Q5_K / Q4_K / IQ4_XS | [4096, 2048] | `linear_attn.out_proj`, 8-bit | **columns** (input) in tiled head order, 128 per head; rows as is | 0.025–0.090 / 0.18; identity 1.37 |
| `blk.L.attn_q.weight` | full | IQ4_XS / Q4_K / Q5_K | [2048, 8192] | `self_attn.q_proj`, 8-bit | as is: 16 heads × [query 256, gate 256] interleaved per head. No reorder (32/32 blocks identity) | 0.091–0.095 / 0.14 |
| `blk.L.attn_k.weight`, `attn_v.weight` | full | BF16 | [2048, 512] | `k_proj`, `v_proj`, 8-bit | as is | 0.0065–0.0087 |
| `blk.L.attn_output.weight` | full | Q5_K / Q4_K / Q6_K | [4096, 2048] | `o_proj`, 8-bit | as is | 0.045–0.093 / 0.14 |
| `blk.L.attn_q_norm.weight`, `attn_k_norm.weight` | full | F32 | [256] | `q_norm`, `k_norm` (folded `1 + w`) | as is: both `1 + w` (`MLX - 1` would give 1.7–3.3) | 0.0017–0.0018 |
| `blk.L.indexer.q_proj.weight` | full | BF16 | [2048, 512] | `indexer.index_qk_proj` rows `0:512` | the first 512 rows (4 heads × 128) of the fused projection | 0.0062–0.0069 |
| `blk.L.indexer.k_proj.weight` | full | BF16 | [2048, 128] | `indexer.index_qk_proj` rows `512:640` | the last 128 rows | 0.0071–0.0084 |
| `blk.L.indexer.q_norm.weight`, `indexer.k_norm.weight` | full | F32 | [128] | `indexer.q_layernorm`, `k_layernorm` (folded) | as is: both `1 + w` | 0.0018–0.0020 |
| `blk.L.hc_attn_down_inject.weight`, `hc_ffn_down_inject.weight` | all | Q8_0 | [8192, 260] | `{attn,mlp}_hyper_connection.input_mix_weight_down` (260 rows), 8-bit | as is: rows `0:256` mix-down, `256:260` inject. MLX had already merged them the same way | 0.0096–0.0143 / 0.036 |
| `blk.L.hc_attn_up.weight`, `hc_ffn_up.weight` | all | Q8_0 | [256, 8192] | `input_mix_weight_up`, 8-bit | as is | 0.011–0.012 / 0.036 |
| `blk.L.hc_attn_norm.weight`, `hc_ffn_norm.weight` | all | F32 | [8192] | `hc_norm` (folded) | as is: both `1 + w`, `[stream][2048]` | 0.0017–0.0019 |
| `blk.L.ffn_gate_inp.weight` (router) | all | F32 (BF16 widened) | [2048, 256] | `mlp.gate.weight` BF16 (not quantized in MLX) | as is | **0, bit-exact** |
| `blk.L.ffn_gate_inp_shexp.weight` | all | F32 (BF16 widened) | [2048] | `mlp.shared_expert_gate` [1, 2048], 8-bit | as is: the one row | 0.0069–0.0073 (MLX's 8-bit error) |
| `blk.L.ffn_{gate,up,down}_shexp.weight` | all | Q8_0 | [2048, 512] / [512, 2048] | `mlp.shared_expert.{gate,up,down}_proj`, 8-bit | as is | 0.008–0.011 / 0.019 |
| `blk.1.ple_key.weight` | 1 | BF16 | [2048, 8192] | `ple.key_proj`, 8-bit | as is | 0.0053 |
| `blk.1.ple_value.weight` | 1 | BF16 | [2048, 2048] | `ple.value_proj`, 8-bit | as is | 0.0053 |
| `blk.1.ple_conv1d.weight` | 1 | BF16 | [4, 8192] | `ple.conv1d.weight` [8192, 4, 1] BF16 | `[channel][tap]` as MLX (squeezed) | 0 (exact) |
| `blk.1.ple_norm_{key,query,conv}.weight` | 1 | F32 | [8192] | `ple.norm_key`, `norm_query`, `norm_conv` (folded) | as is: both `1 + w` | 0.0014–0.0017 |
| `per_layer_token_embd.weight` (split 2) | 1 | Q8_0 | [128, 160003584] | `ple.ple_embedding.ngram_embedding.{0..15}`, **4-bit** | table `h`, row `i` = GGUF row `head_offsets[h] + i` (offsets = cumulative prime sizes, in `qwen4exp.ple.head_offsets`). Rows `160003086:160003584` (498) are padding, never addressed, and **not zero** | 0.089–0.092 / 0.123 (MLX's 4-bit error); the neighbouring table gives 1.40 |
| `token_embd.weight` | – | BF16 | [2048, 248320] | `model.embed_tokens`, 8-bit | as is | 0.0072 / 0.015 (512 sampled rows) |
| `output.weight` | – | Q6_K | [2048, 248320] | `lm_head`, 8-bit | as is | 0.019 / 0.026 (512 sampled rows) |
| `output_hc_down.weight` | – | BF16 | [8192, 256] | `hyper_connection_mixer.input_mix_weight_down`, 8-bit | as is | 0.0066 |
| `output_hc_up.weight` | – | BF16 | [256, 8192] | `hyper_connection_mixer.input_mix_weight_up`, 8-bit | as is | 0.0066 |
| `output_hc_norm.weight` | – | F32 | [8192] | `hyper_connection_mixer.hc_norm` (folded) | as is: both `1 + w` | 0.0017 |

The per-layer type of each quantized family is in
[`gguf_tensors.json`](../research-results-2026-12-18-qwen4-inherited-assumptions/gguf_tensors.json).
For example, `attn_qkv_gate` is Q4_K in layers 0, 2, 5, 6, 26 and 38, IQ4_XS in
1, 4, 9, 29, 30, 32–34, 36 and 37, and Q5_K in the other 14.

## What Phase 5 has to decide

**The tiled value-head order is the one real change.** Everything else is
"as is" or a fixed elementwise rule (`-exp`, a row split). Two ways to handle it:

1. **Run in tiled order** (recommended). Load every tensor as stored. In the
   DeltaNet step, value head `n` reads key head `n % 16` instead of `n / 2`.
   The conv, the gated norm, `z`, `beta`, `alpha`, `A` and `dt` all follow, and
   `ssm_out`'s columns already expect tiled order. Today that index is
   `const uint kh = j / 2;` in `qwen4_dn_recurrent`
   (`Sources/TurboFieldfare/Metal/Attention/qwen4_deltanet.metal`, with the
   comment "v head j reads q/k head j / 2"). It becomes `j % 16`. The conv
   and the gated norm work per channel and per head, so they do not care about
   the order. Nothing is permuted at install. The recurrent state's head order
   changes with it, which matters only inside a forward.
2. **Permute back to grouped at install.** Rows of `attn_qkv_gate`,
   `ssm_beta_alpha`, `ssm_a`, `ssm_dt.bias` and `ssm_conv1d` move as whole rows,
   which is byte-exact for every quantized type here (a row of 2048 values is
   whole super-blocks). **`ssm_out` cannot be un-permuted byte-exactly**: its
   permutation is over columns in 128-value chunks, and Q4_K/Q5_K/Q6_K/IQ4_XS
   super-blocks are 256 values wide. The runtime would then have to store the
   gated-norm output in tiled order before `ssm_out`, which is option 1 at one
   site.

Two smaller points:

- **`ssm_a` is `-exp(A_log)`.** The same kernel reads `A_log` as BF16 today
  and computes `A = exp(a_log[j])`, then `g = -A * softplus(a + dt_bias)`.
  With ISTA's tensor, `g = ssm_a[j] * softplus(a + dt_bias)`, from an F32
  buffer. That drops one `exp` per head and the BF16 rounding of `A_log`. The
  measured difference from `-exp(A_log)` is 2e-8.
- **Norm values change by the BF16 rounding of `1 + w`** (rel 0.0017–0.002).
  They are not a transform, but they mean a layer check against today's MLX
  build cannot be exact even where everything else is BF16.

## Not used by the runtime

- `blk.40.*` (the MTP head).
- The GGUF chat template: it is "for compatibility only" and differs from
  unsloth's. The runtime renders turns with its own encoder.
- Token types 248060–248065 (FIM and repo tokens) are marked control (3) in the
  GGUF, where `tokenizer.json` says non-special (4). Ids and strings agree. This
  affects only llama.cpp's own text parsing
  ([check output](raw/check_tokenizer_config-output.txt)).
