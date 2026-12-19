# Qwen4 ISTA migration: reference data and tensor mapping

The reference side of [the migration's](../../docs/QWEN4_ISTA_MIGRATION.md)
Phase 5, built before any runtime code changes:

1. a tokenizer and config check of ISTA's GGUF against the files the runtime reads (decision 1d);
2. [`mapping.md`](mapping.md): how each resident GGUF tensor relates to today's MLX tensor;
3. reference activations for two `real-generation-v1` prompts, from llama.cpp on ISTA's file and
   from the FP32 transformers reference;
4. [`compare_dumps.py`](compare_dumps.py), which compares a runtime dump with both references.

No runtime code, phone or Mac model run is involved. Everything heavy ran on a
GPU/CPU cluster. The dumps stay there (see [Where the data is](#where-the-data-is)).

## 1. Tokenizer and config: one explained mismatch

[`check_tokenizer_config.py`](check_tokenizer_config.py) reads ISTA's split-1
header and compares it entry by entry with unsloth's pinned `tokenizer.json`,
`tokenizer_config.json`, `config.json` and `generation_config.json`
([output](raw/check_tokenizer_config-output.txt)).

- **Equal:** all 248,044 base tokens; all 33 added tokens (ids 248,044–248,076);
  all 247,587 merges, in order; the pre-tokenizer (`qwen4`, whole-piece lookup
  first, as `ignore_merges`); EOS 248,046 `<|im_end|>`, one of the runtime's
  stop ids [248,046, 248,044], which are `generation_config`'s list; pad
  248,044; no BOS or EOS added; the PLE's EOS 248,044 and image token 248,056;
  every hyperparameter (40 + 1 MTP blocks, heads, head dims, partial RoPE 64 dims
  at θ = 1e7 with sections [11, 11, 10], ε 1e-6, DeltaNet dims, HC 4 × 256,
  indexer 4 × 128 with budget 2,048 and compress ratio 4 on the full-attention
  layers, PLE layer 1, n-gram 3, 8 heads per n-gram, conv 4, row 128). The n-gram
  hash constants are the runtime's own derivation: multipliers
  [23703573157769, 20109073645365, 8052911324071], head sizes the 16 primes
  after 9,999,999, offsets their cumulative sums.
- **The mismatch:** ids 248,060–248,065 (`<|fim_prefix|>`, `<|fim_middle|>`,
  `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`) have GGUF
  token type 3 (control). `tokenizer.json` and the official `tokenizer_config`
  mark them non-special, which llama.cpp would type 4 (user-defined). Ids and
  strings agree. The type only changes how llama.cpp itself parses or prints
  those strings. The runtime tokenizes from `tokenizer.json`, and the
  references here are fed token ids, so neither is affected. **Not a blocker**
  for the weights or the model function.
- The GGUF carries 243 `[PAD…]` tokens (type 5) above 248,076, up to the
  248,320-row vocabulary. Its chat template differs from unsloth's (it calls
  itself "for compatibility only"). The runtime uses neither.

## 2. The tensor mapping

In [`mapping.md`](mapping.md). In brief:

- Nearly every family is **as is**: same row order, same `1 + w` norm folding.
  The router is bit-exact, and conv1d, dt bias and `ssm_norm` are exact.
- **One structural change:** in linear-attention layers, llama.cpp stores the
  32 DeltaNet value heads in **tiled** order. GGUF value head `n` is MLX head
  `(n % 16) * 2 + n / 16`, so it reads key head `n % 16`, where today's kernel
  uses `n / 2`. This applies to the v and z rows of `attn_qkv_gate`, both halves
  of `ssm_beta_alpha`, `ssm_a`, `ssm_dt.bias`, the v channels of `ssm_conv1d`,
  and the **columns** of `ssm_out`. The `ssm_out` columns cannot be un-permuted
  byte-exactly, so the runtime should adopt tiled order (one index in
  `qwen4_dn_recurrent`).
- `ssm_a` = `-exp(A_log)`. `ssm_beta_alpha` = [b; a] (beta first).
  `attn_qkv_gate` = [q; k; v; z]. `indexer.q_proj`/`k_proj` = rows
  `0:512`/`512:640` of `index_qk_proj`. `attn_q` keeps the per-head
  [query | gate] interleave. `hc_*_down_inject` is MLX's 260-row merge unchanged.
- The n-gram table: MLX table `h`, row `i` is GGUF row `head_offsets[h] + i`.
  The 498 trailing rows are unaddressed padding (not zero). Today's MLX tables
  are 4-bit, so ISTA's Q8_0 differs from them by 0.09.

## 3. Reference dumps

Four dumps, each with a folder per prompt (`short-explanation`, 74 tokens;
`medium-review`, 438 tokens), in the format of
[`reference_dump.py`](../benchmark-results-2026-12-04-qwen4-port/reference_dump.py):
the Qwen4 chat format with thinking off, from the ids in
[`prompts.json`](prompts.json), which match the harness's token counts and
SHA-256s.

| Dump | What | Weights | Precision |
| --- | --- | --- | --- |
| `llama-cpu-f32` | [`llama_dump.cpp`](llama_dump.cpp), CPU build, 64 threads | ISTA's GGUF, both splits | F32 KV cache, no flash attention |
| `llama-cpu-f16-fa` | the same | the same | F16 KV cache, flash attention (llama.cpp's defaults) |
| `hf` | `reference_dump.py`, transformers 5.26.0, torch CPU | unsloth MLX, dequantized: 8-bit resident, 4/5-bit experts | FP32 |
| `llama-f32`, `llama-f16-fa` | the same tool, CUDA build, all layers on one GPU | ISTA's GGUF | as the CPU pair |

`llama-cpu-f32` is the reference for Phase 5. The other three llama.cpp dumps
measure how far llama.cpp moves from itself when only the arithmetic changes.

`llama.cpp` is b13032 (`845648f8`) with four local patches, none of which acts
on this file: `--parse-special` for `llama-perplexity`; a loader for
Hadamard-folded weights, which acts only when a GGUF carries
`prism.hadamard.version` (ISTA's does not); and sparse GGUF offsets and an
activation dump, each behind an environment variable left unset. The tool
loads both splits as llama.cpp's own CLI does, runs the whole prompt as one
batch with logits at every position, then 16 greedy decode steps. It keeps:

- per layer, for prefill and decode steps 0 and 1: `ple_out` (layer 1, the PLE
  module's output, which `layerCheck` adds to `layer_out.0`), `attn_mix`,
  `attn_inject`, `mixer_out`, `mlp_mix`, `mlp_inject`, `mlp_out`, `router_idx`
  (the set; llama.cpp does not sort it), `router_w`, `layer_out` (4 HC streams ×
  2048, stream-major per token, as transformers);
- `final_hidden`, top-20 ids and logits at every prefill position, full logit
  rows at every 16th position and the last, and each decode step's top-20,
  router sets and generated ids.

The greedy continuations, first 16 tokens, from `llama-cpu-f32`:

- short: "\*\*How Coastal Wetlands Reduce Flood Damage\*\*\n\nCoastal wetlands—"
- medium: "# Review: Asynchronous File-Backed Cache\n\n## Critical Correctness Ris"

The other llama.cpp dumps give the same 16 tokens, with two exceptions. In the
medium case, CPU F16 with flash attention inserts one token (6,765) in second
place and then continues one token behind. In the short case, both GPU dumps
part from the CPU after 10 tokens. The FP32 transformers reference differs from
the first token on: "Coastal wetlands—mangroves, salt marshes, se" and
"\*\*Cache Design Review\*\*\n\n## Critical Correctness Risks\n\n\*\*1.". Two
different quantizations of one model may do that.

### What the dumps show

From [`raw/ista-ref-compare-30736087.log`](raw/ista-ref-compare-30736087.log)
(`compare_dumps.py`, all layers and both decode steps). rel is ‖a − b‖ / ‖b‖
over all prompt tokens. Each cell gives short / medium.

| | CPU: F16 KV + FA vs F32 | F32: GPU vs CPU | CPU F32 vs transformers |
| --- | --- | --- | --- |
| Layer 0 `attn_mix` | 0 / 0 | 2.4e-4 / 3.4e-4 | 1.6e-2 / 1.6e-2 |
| Layer 0 `mixer_out` | 0 / 0 | 1.6e-2 / 1.6e-2 | 3.0e-2 / 2.9e-2 |
| Layer 0 `mlp_out` | 0 / 0 | 1.7e-2 / 1.4e-2 | 5.5e-2 / 5.8e-2 |
| Layer 3 `mixer_out` (first full attention) | 2.4e-3 / 2.3e-3 | 3.1e-2 / 2.8e-2 | 0.12 / 0.13 |
| Layer 39 `layer_out` | 0.13 / 0.19 | 0.16 / 0.21 | 0.32 / 0.35 |
| Router set overlap, layers 0–2 | 1.000 / 1.000 | 0.988 / 0.990 | 0.962 / 0.963 |
| Router set overlap, layers 36–39 | 0.90 / 0.86 | 0.90 / 0.86 | 0.80 / 0.75 |
| Prefill top-1 agreement | 89.2% / 88.8% | 87.8% / 90.0% | 83.8% / 75.6% |
| KL(ref ‖ cand) at full logit rows, mean (max) | 0.031 (0.15) / 0.046 (0.16) | 0.039 (0.11) / 0.052 (0.22) | at the last position only: 0.74 / 0.83 |
| Greedy tokens in common, of 16 | 16 / 1 | 10 / 16 | 0 / 0 |

The GPU's own F16+FA-vs-F32 pair looks like the CPU's: 0 through layer 2,
2.5e-3 to 2.8e-3 at layer 3, 0.11 / 0.18 at layer 39, top-1 90.5% / 90.6%.

- **Any change of arithmetic shows by layer 0, and the model amplifies it.**
  The GPU and the CPU builds read the same bytes and differ at layer 0 by
  1.6e-2 in `mixer_out` and `mlp_out`, from different activation rounding (Q8_1
  on CUDA, Q8_K and BF16 on CPU) and summation order. The F16 KV cache enters
  only at layer 3, at 2.4e-3. Either difference grows to 0.13–0.21 by layer 39,
  through router flips more than through rounding: at depth the expert set
  changes for about one token-slot in ten, and a tenth of prefill positions
  change their top-1 token. Our runtime is a third implementation and should
  land at the same scale.
- **Against transformers the agreement is functional only.** The two read
  different weights: ISTA's largest resident projections (`attn_qkv_gate`,
  `ssm_out`, `attn_q`, `attn_output`) are 4- to 6-bit K and IQ types, 0.05 to 0.10
  from MLX's 8-bit per weight ([`mapping.md`](mapping.md)), and its experts are
  IQ3_XXS, where transformers dequantizes MLX's 8-bit resident and 4/5-bit
  experts. Layer 0 already differs by 1.6e-2 at its input (BF16 against 8-bit
  embeddings, Q8_0 against 8-bit HC weights). Top-1 still agrees at 76–84% of
  positions, against 88–90% between llama.cpp builds.
- **HC stream order matches.** `layer_out` compared stream by stream and as the
  mean of the 4 streams give the same rel at every layer, which a permuted
  stream order would not.

## Expected tolerances for Phase 5

The runtime on ISTA's tensors should be compared with `llama-cpu-f32`, which
reads the same weights. Even then it will not match closely, for two reasons:

1. **llama.cpp rounds activations before most matmuls.** On CPU it quantizes the
   input vector to Q8_K for K and IQ weights, to Q8_0 for Q8_0 weights, and to
   BF16 for BF16 weights (each type's `vec_dot_type` in
   `ggml/src/ggml-cpu/ggml-cpu.c`, checked at `845648f8`). Only the F32 tensors
   (router, norms, conv, the shared-expert gate) see F32 activations. Our
   kernels keep activations in float or half. So even a perfect port differs
   from llama.cpp from layer 0 on. llama.cpp's own GPU build, which rounds
   differently, is 1.6e-2 away at layer 0's `mixer_out` and `mlp_out`.
2. **The model amplifies any difference.** 2.4e-3 at layer 3, or 1.6e-2 at
   layer 0, becomes 0.13–0.21 by layer 39, with about 10% of router slots and
   top-1 tokens changed.

So, for the runtime against `llama-cpu-f32`, a correct port should show the
following. The thresholds are proposals, set at about twice the GPU-vs-CPU
figures, to be confirmed by the first run:

| Check | Expect | A bug looks like |
| --- | --- | --- |
| Layer 0 `attn_mix` | **≤ 2e-2** since 2026-12-19 (~~≤ 3e-3~~ superseded; GPU vs CPU: 3e-4) | ≥ 0.1: embedding or HC weights misread |
| Layers 0–2 `mixer_out` | ≤ 4e-2 (GPU vs CPU: 1.4e-2 to 1.7e-2 at layer 0) | a step to ≥ 0.3 at one key: wrong V-head order, wrong `ssm_a` sign, beta and alpha swapped |
| Layers 0–2 `mlp_out`, prefill | **≤ 8e-2** since 2026-12-19 (~~≤ 4e-2~~ superseded) | as above |
| Layer 3 `mixer_out` | ≤ 6e-2 (GPU vs CPU: 3e-2) | ≥ 0.3: full attention or the q/gate split |
| Router overlap, layers 0–2 | ≥ 0.97 (GPU vs CPU: 0.99) | ≤ 0.9 |
| Layer 39 `layer_out` | ≤ about 0.35, rising smoothly | rel near 1, or a jump between neighbouring layers |
| Prefill top-1 | ≥ 85% (between llama.cpp builds: 88–90%) | ≤ 75%, where transformers' different weights land |
| Teacher-forced decode top-1 (`layerCheck`) | ≥ 13 of 16 per prompt | ≤ 10 |

**Revised 2026-12-19, the user's decision** (on the first run of the 2.0
runtime, `../validation-results-2026-12-19-qwen4-v2-layer-checks/results.md`):
layer 0 `attn_mix` ≤ 2e-2 (was 3e-3) and prefill `mlp_out` on layers 0–2
≤ 8e-2 (was 4e-2). llama.cpp's CPU build rounds activations to 8 bits (the
Q8_0 and Q8_K vec-dot types) before these products, while our kernels keep
FP16. The old bounds came from comparing two llama.cpp builds that both round
that way, so they could not see this. The evidence that the port is right: the
drift rises smoothly with no single-layer step, the 2.0 runtime sits below 1.x
at every layer, prefill top-1 against fp32 HF is 3/4, and the per-block kernel
tests on a synthetic 2.0 folder hold at 9e-4.

The signal of a mapping bug is a **step** at the first key it touches, against
the slow growth above. The tiled-order mistake, for example, would mix the
wrong key head into every value head of layer 0, so `mixer_out` at layer 0 would
be near 1, not 1e-2. Read the rows layer by layer, not just the worst one.

The transformers dump is not a tolerance reference for the ISTA path, since its
weights differ. It stays useful for checking that today's MLX path is
unchanged, which is what it was made for on 2026-12-04.

## Which attention llama.cpp runs past 2,051 tokens

**The sparse QSA path, always: no dense fallback at length.** From
`src/models/qwen4exp.cpp` at 845648f8:

- `build_layer_attn` takes the QSA path whenever the model has an indexer
  cache and the layer's `compress_ratio` is above 0. That is all 10
  full-attention layers of this file (ratios `[0, 0, 0, 4] × 10`). It does not
  depend on context length.
- `build_qsa_sel` pools the raw indexer keys of each block of 4 cells (the
  mean), norms and RoPEs the pooled key at the block's first position, and
  scores blocks with the lightning indexer (4 heads, ReLU, unweighted sum ×
  1/√128). It keeps the top `min(n_pool, 2048 / 4 = 512)` blocks plus the
  incomplete tail (up to 3 cells), so `n_sel = 4 · 512 + 3 = 2,051` cells at most.
  Attention runs over the kept cells only (`build_attn_qsa`, with the selection
  as the mask).
- Below the budget it is **dense in effect**. While a token sees at most 512
  complete blocks (position < 2,051), every visible block is selected (its
  score is ≥ 0, invisible ones are −∞), so the mask equals the causal mask. Both
  prompts here (74 and 438 tokens) are in that range, so the dumps compare
  attention without any selection effect.
- That is the runtime's scheme too ([`docs/QWEN4_PORT.md`](../../docs/QWEN4_PORT.md),
  "Sparse attention (QSA, position 2,051 on)"), which was checked on
  2026-12-17 against the model's own code
  ([`validation-results-2026-12-17-qwen4-sparse-attention`](../validation-results-2026-12-17-qwen4-sparse-attention/results.md)).
  Whether llama.cpp's block scores and selections match that code past 2,051
  was not checked here. It would need a prompt over 2,051 tokens and the
  indexer's selected blocks in the dump, which `llama_dump.cpp` does not keep
  yet.

## Where the data is

On the cluster's shared scratch, under `/scratch/<user>/qwen4-ista-ref/dumps/`,
until scratch deletes them (14 days after writing, so about 2027-01-02):

| Dump | short-explanation | medium-review |
| --- | --- | --- |
| `llama-cpu-f32` | 205 MB | 1.2 GB |
| `llama-cpu-f16-fa` | 205 MB | 1.2 GB |
| `hf` | 292 MB | 1.7 GB |
| `llama-f32`, `llama-f16-fa` | 205 MB each | 1.2 GB each |

The bulk is the per-layer prefill arrays (`layer_out` alone is 14 MB a layer for
the medium prompt). A copy of `llama-cpu-f32/short-explanation` (204 MB) is on
the development Mac in the gitignored `scratch/qwen4-ista-ref/`. Every job
that made them is in [`jobs/`](jobs/), and `jobs/common.sh` pins the inputs:
ISTA's repository at revision `44ffdcf7`, with both splits' SHA-256 checked
before any run ([`raw/sha256.txt`](raw/sha256.txt)). To rebuild a lost dump,
rerun `fetch.job`, then `llama_dump_cpu.job` (`KV=f16 FA=1
NAME=llama-cpu-f16-fa` for the second), in about 2 minutes each, or
`llama_dump.job` for the GPU pair. `hf_dump.job` takes about 50 minutes, most of
it the two prefills through transformers' reference DeltaNet path.
`compare.job` reruns the comparison.

## How Phase 5 should run the comparison

**The llama.cpp dump feeds the existing harness check directly.** Its keys,
shapes and semantics are those `Qwen4Engine.layerCheck` reads
(`--qwen4-check <folder>`): `ple_out` as the PLE delta, `layer_out` stream-major,
`router_idx` as floats, `decode.generated_ids` for teacher forcing. Steps:

1. Pull `llama-cpu-f32/<case>/` to the Mac (the short prompt is already in
   `scratch/qwen4-ista-ref/`), then push the folder of prompt folders to the
   app's `Documents/<folder>` with `devicectl device copy to`.
2. Run the harness: `--autorun --qwen4 --qwen4-check <folder>` on the build that
   reads ISTA's tensors. It logs each layer's rel per key, the router overlap,
   the prefill top-1 and the teacher-forced decode top-1 over all 16 steps
   (teacher forcing keeps decode comparable after the continuations would have
   parted).
3. Read the log against the table above. The same check on today's build (MLX
   8-bit resident weights, ISTA's IQ3_XXS experts) against the same dump gives
   a baseline: the new build should land clearly closer to llama.cpp than that.

For statistics `layerCheck` does not print (KL at every 16th position, top-20
overlap, stream-mean rel), a harness mode that writes the runtime's `debugTap`
values in the same format would let [`compare_dumps.py`](compare_dumps.py)
compare the runtime with all the references at once:

```bash
python3 -I compare_dumps.py --dump ours=<dir> --dump llama=<llama-cpu-f32 dir> \
    --dump hf=<hf dir> --pairs ours:llama,ours:hf,llama:hf --json out.json
```

That mode does not exist yet (`--qwen4-dump <folder>` is a suggested name). The
script compares decode steps only while both dumps were fed the same tokens,
so a dump that ran its own greedy decode is cut at the first parting token.

Each prompt's folder holds about 1,099 files; both prompts together are 1.4 GB
for `llama-cpu-f32`. A check past 2,051 tokens would need the longer prompt and
selection dump described [above](#which-attention-llamacpp-runs-past-2051-tokens).
