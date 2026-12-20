# Qwen4-35B-A3B port: spec and work split

Status: in progress on the local `qwen4` branch, started 2026-12-04. Scope is
**text-only v1** on the iPhone. Vision and MTP come later. The sparse-attention
indexer, needed past 2,051 tokens, was built and checked on the phone on
2026-12-17 (see "Sparse attention" below). The app's context is 8,192 by
default since 2026-12-18, the user's choice (2,048 before); since 2026-12-20
Settings takes any size from 2K to 32K, with a memory warning.

Source, since 2026-12-19 (format 2.0): ISTA's GGUF,
[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
pinned, for every weight; the tokenizer and configs still come from unsloth's
repository. Format 1.x, until 2026-12-19, was repacked from
[`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
(mlx-lm layout, 34.9 GB, 7 text shards); the sections on the source's
quantization below describe that build. The official model is
[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (BF16).

Reference implementations, read rather than run, saved outside the repo when
the port started:

- `transformers/models/qwen4_moe/modeling_qwen4_moe.py` (official math;
  `torch_recurrent_gated_delta_rule` and `torch_chunk_gated_delta_rule` are the
  DeltaNet references);
- `mlx_lm/models/qwen4_exp/{layers,checkpoint}.py` (the layout of the 4-bit build);
- `mlx/backend/metal/kernels/quantized.h` (5-bit packing).

## Config (text)

| Field | Value |
| --- | --- |
| layers | 40: `[linear, linear, linear, full] × 10`, full at 3, 7, …, 39 |
| hidden | 2048, carried as **4 hyper-connection streams** (8192 floats) |
| vocab | 248,320, embedding and head **untied**, both 8-bit |
| routed experts | 256 per layer, top-8, softmax then renormalise the top 8 |
| expert FFN | SwiGLU (`silu(gate) * up`), intermediate 512 |
| shared expert | 1 per layer, SwiGLU, intermediate 512, scaled by `sigmoid(shared_expert_gate · h)` |
| full attention | 16 q heads, 2 kv heads, head_dim 256, scale `1/16`, q/k RMS-norm per head, output gate |
| RoPE | NeoX (`rotate_half`) on the **first 64 of 256** dims, theta 1e7. Text-only M-RoPE is plain RoPE because all three position rows are equal. |
| Gated DeltaNet | 16 k heads × 128, 32 v heads × 128, conv kernel 4, state FP32 32×128×128 per layer |
| n-gram PLE | before layer index **1** (`ple_layer_ids: [2]` means `layer_idx + 1 == 2`) |
| rms eps | 1e-6 everywhere |
| eos | 248044 (also bos) |
| final logit softcap | none |

## Quantization in the source (`group_size` 64, affine, BF16 scales and biases)

| Tensors | Bits |
| --- | --- |
| `embed_tokens`, `lm_head` | 8 |
| `linear_attn.in_proj_{qkv,z,a,b}`, `out_proj` | 8 |
| `self_attn.{q,k,v,o}_proj`, `indexer.index_qk_proj` | 8 |
| `mlp.shared_expert.*`, `mlp.shared_expert_gate` | 8 |
| `*_hyper_connection.input_mix_weight_{down,up}`, `hyper_connection_mixer.*` | 8 |
| `ple.key_proj`, `ple.value_proj` | 8 |
| `mlp.switch_mlp.{gate,up}_proj` (routed) | **4** |
| `mlp.switch_mlp.down_proj` (routed) | **5** |
| `ple.ple_embedding.ngram_embedding.{0..15}` | 4 |
| `mlp.gate.weight` (router), all norms, `conv1d.weight`, `A_log`, `dt_bias` | BF16, unquantized |

Packing is MLX's: little-endian `uint32` words, low bits first. 4-bit and 8-bit
match `Quantization.swift`. **5-bit:** eight values per five bytes, as a
little-endian bitstream, so value `j` of a group of eight occupies bits
`[5j, 5j + 5)` of the 40-bit little-endian integer formed by those five bytes.
A 512-wide 5-bit row is 320 B.

**Norm weights in this build are already `1 + w`.** mlx-lm folds `q_norm`,
`k_norm`, `q_layernorm`, `k_layernorm`, `hc_norm`, `norm_key`, `norm_query` and
`norm_conv` at conversion time. So every RMS norm here is `x * rsqrt(mean(x²) +
eps) * weight`, with no `1 +`. `linear_attn.norm` was never a `1 + w` norm.

**Merged hyper-connection rows:** each layer's `input_mix_weight_down` has 260
rows. Rows 0–255 are the mix-down projection and rows 256–259 are the
checkpoint's `block_inject_weight`. The final `hyper_connection_mixer` has 256
rows and no inject.

## Per-expert blob (routed, one per expert in `packed_experts/layer_XX.bin`, installs before 2026-12-13 only)

| Part | Offset | Size |
| --- | --- | --- |
| gate weight (512 × 2048, 4-bit) | 0 | 524,288 |
| gate scales, biases (512 × 32 BF16 each) | 524,288 | 32,768 + 32,768 |
| up weight, scales, biases | 589,824 | 589,824 |
| down weight (2048 × 512, 5-bit; 320 B rows) | 1,179,648 | 655,360 |
| down scales, biases (2048 × 8 BF16 each) | 1,835,008 | 32,768 + 32,768 |
| **stride** | | **1,900,544** |

All parts are 4-byte aligned. Gate/up rows are 1,024 B (2048 4-bit values) and down rows 320 B. The
load-width rule in `Sources/TurboFieldfare/Metal/AGENTS.md` still applies:
prove alignment before widening a load.

## The forward pass (one token; prefill is the same math over many)

`X` is the residual: 4 streams × 2048, kept in FP32.

Embedding: `e = dequant8(embed_tokens[tok])`, then `X_s = e` for each stream s.

Per layer `l`:

1. **PLE (layer 1 only).** `X += PLE(X, token history)`, described below.
2. **Attention hyper-connection.** `n_s = rms(X_s) * hc_norm[s]` (each stream
   normalised on its own 2048 slice). `d = W_down · n` (260 outputs from 8192
   inputs). `m = sigmoid(W_up · silu(d[0:256] / 4))` (8192). `h = mean_s(m_s *
   n_s)` (2048). `inj = 2 * sigmoid(d[256:260] / 4)` (4).
3. **Mixer.** Gated DeltaNet on linear layers, full attention on the others, from
   `h` to `o` (2048).
4. `X_s += inj_s * o` for each s. The base is **the un-normalised `X`**.
5. **MLP hyper-connection,** same as step 2 with the MLP weights, giving `h2`, `inj2`.
6. **MoE** on `h2`, giving `y` (2048): `logits = router · h2` (BF16, 256),
   `p = softmax(logits)`, top 8, `w = p_top / sum(p_top)`. Routed:
   `sum_k w_k · down_k(silu(gate_k h2) * up_k h2)`. Shared:
   `sigmoid(sg · h2) * down_s(silu(gate_s h2) * up_s h2)`. `y` is their sum.
7. `X_s += inj2_s * y`.

After layer 39: `n = rms_grouped(X) * hc_norm`, `m = sigmoid(W_up · silu(W_down · n / 4))`,
`h = mean_s(m_s * n_s)`, `logits = lm_head · h` (8-bit). **There is no other
final norm.**

### Gated DeltaNet (decode)

From `h`: `qkv = W_qkv h` (8192 = q 2048 | k 2048 | v 4096), `z = W_z h` (4096),
`b = W_b h` (32), `a = W_a h` (32).

- Causal depthwise conv over the 8192 qkv channels, kernel 4:
  `c[t] = silu(sum_{i=0..3} w[ch, i] * x[t - 3 + i])`. The state holds the
  previous 3 inputs, zero at the start. The weight is stored `[8192, 4, 1]`
  (mlx orientation: `w[ch, i]`).
- Split `c` into q (16 × 128), k (16 × 128) and v (32 × 128). L2-normalise q and k
  per head: `x * rsqrt(sum x² + 1e-6)`. Then `q *= 1/sqrt(128)`.
- `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)` (32 each, FP32).
- v head `j` uses k/q head `j / 2` (`repeat_interleave`).
- State `S[j]` (128k × 128v, FP32): `S *= exp(g_j)`; `mem = Sᵀ k` (over k);
  `delta = (v - mem) * beta_j`; `S += k ⊗ delta`; `o_j = Sᵀ q`.
- Gated norm per v head: `o_j = rms(o_j) * norm.weight * sigmoid(z_j)`
  (`output_gate_type: sigmoid`). Then `out = W_out · o` (4096 → 2048).

Prefill must equal running decode token by token. `torch_chunk_gated_delta_rule`
(chunk 64) is the reference for a parallel form.

### Full attention (decode, context ≤ 2,051)

- `q_proj` gives 8192 = 16 heads × [q 256 | gate 256], interleaved per head.
- `q = rms(q) * q_norm` per head, `k = rms(W_k h) * k_norm` per head (2 × 256),
  `v = W_v h` (2 × 256).
- RoPE on dims 0–63 of each q and k head only: NeoX pairs `(i, i + 32)`,
  `inv_freq[i] = 1e7^(-2i / 64)` for i in 0..31. Dims 64–255 pass through.
- Causal GQA attention, 8 q heads per kv head, scale `1/16`, softmax in FP32.
- `o = attn * sigmoid(gate)` (per head, 256 each, 4096 total), then `W_o` (4096 → 2048).

**Why dense is exact here:** the QSA indexer keeps the top `2048 / 4 = 512`
complete 4-token groups visible to each query, plus its unfinished tail group.
While a query sees at most 512 complete groups, which covers every position up
to 2,051 tokens, it selects every earlier token, so the attention is exactly
dense causal and the indexer's projection does not change the output. A runner
whose context stays there skips the indexer.

### Sparse attention (QSA, position 2,051 on)

Built 2026-12-17 (`qwen4_indexer.metal`, `Qwen4Indexer`, CPU reference
`Qwen4IndexerRef`), from transformers' `Qwen4MoeTextQSAIndexer` and
`select_compression_indices`. Per full layer and token at position `p`:

- `qk = W_idx h` (8-bit, 2048 → 640): 4 query heads × 128, then one raw key
  × 128. Queries: `rope(rms(q_h) * q_layernorm, p)`; the raw key is cached
  as it is (FP16, `[maxContext, 128]`).
- Block `b` (tokens `4b … 4b + 3`) gets its key once complete:
  `rope(rms(mean of the 4 raw keys) * k_layernorm, 4b)` (FP32 cache).
  RoPE is the model's: dims 0–63 of 128, NeoX, theta 1e7.
- The query sees `C = (p + 1) / 4` complete blocks. Score
  `s_b = Σ_h relu(q_h · K_b) / sqrt(128)`; keep the 512 best (ties to the
  lower index; the model leaves them unspecified), then attend over their
  tokens plus the tail `4C … p`, at most 2,051 keys. The query's own token is
  in the tail unless `p = 4C − 1`, when its block is complete and is kept only
  if it scores into the 512.
- `C ≤ 512` means every block: dense attention, which the runner then uses
  unchanged (bitwise, `Qwen4IndexerTests`).

The runner runs the projection and the block keys on every forward once its
context can reach position 2,051, and the scores, select and sparse attention
only when a chunk's last row is sparse. Prefill: one kernel for the chunk whose
dense rows walk the causal kernel's loop. Decode: the grouped vector decode
kernel reads the selected K/V rows from the caches in place (since
2026-12-17; before, they were gathered for the per-Q-head kernel, with the
same output bit for bit). Memory per token of context: KV 20 KiB, indexer
0.375 KiB (raw key 256 B, block key 128 B).

Cost on the iPhone 17 (2026-12-17, GPU profiles, then an A B B A):

- **Short chats:** the larger context adds only the indexer's per-token key
  work, 0.35 ms of a ~65 ms GPU token. Short-chat tok/s at 8,192 against
  2,048 was +3.1%, inside the noise; text identical; peak +0.168 GB.
- **Attention past 2K:** sparse attention holds it flat. On the old kernel it
  was 10.1 ms at 4K and 11.9 ms at 7.6K, where every key would cost 19.1 and
  38.4. The grouped kernel cut it to 2.7 ms at ~3K. Decode is storage-bound
  (storage busy 84–86%), so this gave only +1.8% tok/s on long-synthesis.
  Long chats are slower than short mostly because they read more: hit rate
  0.72 → 0.66, bytes/token +10.2%.
  (`results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`)

### n-gram PLE (layer 1)

Token history per position `t`: `t0 = tok[t]`, `t1 = tok[t-1]`, `t2 = tok[t-2]`.
A position before the sequence start, or one at or before an EOS (248044) inside
the history, reads as 248044 (`_shift_right_ignore_eos`). The state carries the
last two token ids across decode steps.

- Multipliers, `seed = 1234`, `ple_layer_index = 0`: with
  `half = ((2^63 - 1) // 248320) // 2`, `m_i = 2 * (splitmix64(seed + 0x9E3779B97F4A7C15 * (i + 1)) % half) + 1`
  for i in 0..2, all `mod 2^64`. `splitmix64` is the one in the reference.
- The 16 heads have sizes `size_h = the (h + 1)-th prime after 9,999,999`
  (10,000,019, 10,000,079, …). These match the shard row counts.
- Bigram heads 0–7: `id = ((t0 * m0) XOR (t1 * m1)) mod size_h`. Trigram heads
  8–15: `id = ((t0 * m0) XOR (t1 * m1) XOR (t2 * m2)) mod size_h`. Products are
  int64 and fit, because `m < 2^63 / vocab`.
- `e = concat_h dequant4(table_h[id_h])`: 16 × 128 = 2048.
- `key = rms_grouped(W_key e) * norm_key` (8192 = 4 × 2048), `value = W_value e` (2048).
- `qry = rms_grouped(X) * norm_query`.
- `gate_s = dot(key_s, qry_s) / sqrt(2048)`, then `gate_s = sign(gate_s) * sqrt(max(|gate_s|, 1e-6))`.
- `gv_s = sigmoid(gate_s) * value` (4 × 2048), `gvn = rms_grouped(gv) * norm_conv`.
- Depthwise causal conv over 8192 channels, kernel 4, **dilation 3**:
  `c[t] = silu(sum_i w[ch, i] * gvn[t - 3 * (3 - i)])`, state of 9 past inputs.
- `PLE = gv + c`.

## On-disk layout (`qwen4` `.gturbo`)

Format 2.0, the only one the runtime reads since 2026-12-19. The contract is
`Sources/TurboFieldfareFormat/Qwen4FormatV2.swift`; the migration that made it
is [`QWEN4_ISTA_MIGRATION.md`](QWEN4_ISTA_MIGRATION.md).

- `manifest.json`: format tag `qwen4`, version 2.0, the config above, ISTA's
  repository, revision and header digest, and file sizes and SHA-256s.
- `model_weights.bin` plus `resident_index.json`: every resident tensor from
  ISTA's GGUF at its own block type (projections in Q8_0, Q6_K, Q5_K, Q4_K,
  IQ4_XS or BF16, run by `Qwen4GGUFLinear`; F32 norms and `ssm_a`; BF16
  conv1d and router), copied byte for byte, each
  16 KB aligned, 1,873,690,624 B. Mmapped, never copied into the heap.
- `token_embd.bin`: the BF16 embedding, read one row per token with `pread`.
- `ngram.bin`: the 16 n-gram tables, split 2's Q8_0 tensor byte for byte
  (136 B rows), 21,760,487,424 B.
- `packed_experts_iq/layer_XX.bin` × 40 plus `iq_layout.json`: the routed
  experts, ISTA's GSQ-RCO IQ3_XXS build, relaid byte for byte from the GGUF
  (`Qwen4IQExpertInstall`), 11.36 GiB. Each layer file's SHA-256 is pinned in
  `Qwen4IQExpertTable`; the layout file is written last.
- `tokenizer/`: `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
  and the configs, from unsloth's repository.

The install (`Qwen4ISTAInstall`) is about 36.9 GB with the experts, by range
reads from the pinned GGUF. Nothing is requantized.

Format 1.x (2026-12-05 to 2026-12-19) was repacked from the unsloth MLX build:
its 8-bit resident tensors in `model_weights.bin` (2,522,972,160 B), and
`ngram.bin` with each row relaid as one 72 B 4-bit record. Before 2026-12-13
(manifest 1.0) it also held the affine experts in `packed_experts/`
(18.13 GiB), which the app removed once the i-quant experts were in. The
runtime now refuses 1.x ("Qwen4 format 1.x: update the model"), and the app
offers a 1.x folder a one-time update of about 24.7 GB that keeps its
experts.

## v1 limitations, to fix later

As of 2026-12-05, on the iPhone 17 (8 GB). Each item says why it is so and what lifting it takes.

| Limitation | Why | What lifting it takes |
| --- | --- | --- |
| **Context is 8,192 tokens by default in the app, since 2026-12-18** (2,048 before); **any size from 2K to 32K in Settings since 2026-12-20**, with one warning when slots and context together pass the tested memory (`docs/RUNTIME_CONTROLS.md`). A message is accepted only while it leaves 256 tokens free. A full chat is refused, not trimmed (`results/validation-results-2026-12-05-ios-qwen4-context-fill/`, at 2,048). The larger context costs short chats no measurable speed and +0.17 GB of peak footprint (`results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`). | Until 2026-12-17 the runtime: only the dense path was built, exact to 2,051 tokens. The sparse path is now built and the runner takes up to 32,768 since 2026-12-20 (16,384 before; `--qwen4-context N` in the harness); the indexer kernels match the reference at 16K and 32K positions (Mac). On the phone (2026-12-17) it picks 95% of the blocks the model's own code picks, and chats filled to 4,095 and 8,191 tokens without a kill, peaking at 2.14 and 2.66 GB of footprint (`results/validation-results-2026-12-17-qwen4-sparse-attention/`). One earlier 8,192 fill ended in a kernel panic of a kind also seen before this change (`results/validation-results-2026-12-17-qwen4-phone-panics/results.md`). | Decided: the user chose 8,192 on 2026-12-18, and offered up to 32K on 2026-12-20. A teacher-forced check past 8K has not been run; 32K at 25 slots panicked the iPhone 17 in its first reply, the same APFS watchdog panic as 37 slots at 8K (`results/validation-results-2026-12-20-ios-qwen4-context-32k/`); it stays offered behind the warning. |
| **Text only.** | The vision tower was not ported. | Port it. Its memory has to fit beside the resident weights. |
| **16 expert slots below 12 GB.** About −5.5% tok/s against 24. | iOS wires every page of an `MTLBuffer` the GPU uses. At 24 slots the app was killed at about 6.3 GB wired, phone-wide (`…-qwen4-slots16/`). | Less wired memory elsewhere; see the ISTA migration below. |
| **Thin memory headroom.** Wired 5.3–5.4 GB at 16 slots, against kills near 6.3 GB. One run saw another process briefly take it to 6.20 GB. | The resident weights were 2.52 GB in format 1.x, all wired, even with the embedding table read by `pread` (`…-qwen4-embedding-off-gpu/`). | Done 2026-12-19: format 2.0 takes every resident tensor from ISTA's GGUF, which the experts already come from. Resident bytes 2,522,972,160 → 1,873,690,624; phone-wide wired fell by a median 672 MB, but the app's footprint did not move, so it buys no slots (`results/benchmark-results-2026-12-19-ios-qwen4-ista-resident/`). The findings and phases are in [`QWEN4_ISTA_MIGRATION.md`](QWEN4_ISTA_MIGRATION.md). Rejected there: uniform 4-bit resident weights (`mlx-community/Qwen4-35B-A3B-4bit-text`), about −1.1 GB wired (not −1.5: the embedding is no longer wired) at unmeasured quality; the user said "not now" to measuring it (2026-12-05). |
| **Speed:** about 3.9 tok/s short and 3.7–3.8 medium; prefill 7 s short and 12–14 s medium (`…-qwen4-defaults/`). | Storage reads, as for Gemma, at fewer slots. | The Gemma levers: expert skipping, opt-in in Settings since 2026-12-14: +21.5% short and +14.1% medium tok/s at `miss:0.10` (`…-12-14-ios-qwen4-expert-skip/`), at a measured −1.50 MMLU-Pro points (p 0.03) and no significant GSM8K cost (`results/validation-results-2026-12-14-qwen4-skip-accuracy/`); kept opt-in by the user's decision on 2026-12-16, and a fitted early-read guess: +7.5% short and +8.8% medium tok/s on the iPhone 17 with identical text, the default since 2026-12-14, shipped with the app as a 39 MiB file (`results/benchmark-results-2026-12-14-ios-qwen4-fitted-guess/`). |
| **Speed, the only experts since 2026-12-13:** ISTA's GSQ-RCO IQ3_XXS routed experts (`packed_experts_iq/`) read 0.626× the bytes. At 25 slots, the same memory as 16 affine slots, A C C A: 4.02 → 6.84 tok/s short (+70%), 3.57 → 5.85 medium (+64%). Prefill 45% faster short, unchanged medium (the simple IQ prefill kernels) (`results/benchmark-results-2026-12-10-ios-qwen4-iq-experts/`). | A recorded quality spend: +0.169 mean KLD against the affine experts, BF16 top-1 agreement 92.4% → 86.0% (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/`). **The user made them the default on 2026-12-13, then the only experts, for simplicity**, for +64–70% tok/s in the same memory. Going back to the affine experts would take a code change and a reinstall. The slot setting is spent as the affine memory it buys: 16 → 25 slots, 24 → 38 on 12 GB phones (unmeasured). The i-quant experts are 11.36 GiB (`Qwen4IQExpertInstall`, by range from the pinned GGUF, each layer file checked against a pinned SHA-256); with format 2.0's weight files the install is about 36.9 GB (see the layout above). | A faster IQ prefill kernel (medium prefill unchanged). |
| **No presence penalty.** The model card recommends 1.5 with thinking off. | The sampler has none. | Add one to the sampler, for both models. |
| **No Mac support.** | The Mac's decode service does not load Qwen4 (`AppModelInstallDescriptor.offersQwen4`). | Load it in the decode service. |

## Work split

Each writer owns only new files, prefixed `qwen4`/`Qwen4`, and tests them against
a CPU reference before handing over. Shared files (`Package.swift`, the runtime's
model and runner, the harness) belong to the integrator.

| Writer | Owns |
| --- | --- |
| A | Routed experts and router: 5-bit dequant (CPU reference), the decode SwiGLU over 8 slots with 4-bit gate/up and 5-bit down, the weighted sum, and the 256-way router with softmax, top 8 and renormalisation |
| B | Gated DeltaNet: conv step, q/k L2-norm, beta and g, recurrent update, gated norm; decode and prefill |
| C | Hyper-connections (grouped norm, mix, inject, final mixer), full-attention pieces (q/gate split, per-head norm, partial RoPE, dense GQA at head_dim 256, output gate), and PLE (hashing, row gather, gate, dilated conv) |
| D | Format and installer: manifest, resident index, expert files, `ngram.bin`, repack from the MLX shards on the Mac and on the phone |
| E | Tokenizer and chat format, stop tokens, the reference-dump script for the GPU cluster |
| integrator | `Qwen4ForwardRunner`, model loading, the harness layer-check mode, app entry |
