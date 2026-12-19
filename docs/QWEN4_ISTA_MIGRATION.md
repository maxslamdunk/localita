# Qwen4 on ISTA's checkpoint: findings and a migration plan

Written 2026-12-18. Docs only: nothing here has been built or run on the phone.
The audit this follows is
[`results/research-results-2026-12-18-qwen4-inherited-assumptions/`](../results/research-results-2026-12-18-qwen4-inherited-assumptions/results.md)
(item 2). The port itself is described in [`QWEN4_PORT.md`](QWEN4_PORT.md).

Today's Qwen4 model is a hybrid. The routed experts are ISTA's GSQ-RCO IQ3_XXS
build. Everything else (attention and DeltaNet projections, hyper-connections,
shared expert, router, head, embedding, n-gram tables) is the unsloth MLX
build's 8-bit or 4-bit affine. This doc records how that came about and what
ISTA's file holds, then plans a **proper migration**:

- Every tensor ISTA's model has is taken from ISTA's GGUF, at ISTA's own type,
  relaid byte for byte. Nothing is requantized.
- Only what ISTA's files lack comes from elsewhere.
- The 8-bit resident path is removed once the new one is verified, as the
  affine experts were. Only one path is left to maintain.

## Part 1: Findings

### How the hybrid came about

- **The port was built and checked on the unsloth MLX build**
  (`unsloth/Qwen4-35B-A3B-MLX-4bit`, pinned at `f8a5065`). It ships 8-bit
  non-expert tensors, 4/5-bit routed experts and 4-bit n-gram tables. The
  layer checks, kernels and installer were all written against it
  (2026-12-04/05).
- **ISTA's experts came a week later, as a speed swap.** Only the routed
  experts are read from storage per token, and ISTA's IQ3_XXS experts are
  0.626× the bytes. That gave +64–70% tok/s at the same memory
  (`results/benchmark-results-2026-12-10-ios-qwen4-iq-experts/`). The user
  made them the only experts on 2026-12-13.
- **The pairing check settled quality only.** On 2026-12-10, ISTA's experts
  scored 0.3368 mean KLD inside a Q8_0 model. ISTA's whole file scored 0.341
  (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/`). So the
  experts don't need ISTA's other tensors. Nobody then asked what those other
  tensors would cost in memory, and the phone kept its 8-bit ones.

### What ISTA's model holds

ISTA's repo, pinned at `44ffdcf` (the revision the expert install already
uses), stores the model as two GGUF splits:

| File | Size | Tensors | Contents |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 B | 911 | Everything but the n-gram tables, including the MTP layer (`blk.40`, `nextn.*`) |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 B | 1 | `per_layer_token_embd.weight`, Q8_0, [128, 160,003,584]: the 16 n-gram tables in one tensor |

**The n-gram tables are not missing from ISTA's model. They are its second
split.** The first split's header says `split.count = 2` and
`split.tensors.count = 912`. The Q8_0 n-gram file says `split.no = 1`, and its
one tensor is the 912th. The IQ2_S and IQ3_S builds share it, so it lives in
its own folder. The same folder also has a BF16 version, 40,960,917,696 B.
The audit said the install "cannot come from one source"; that was wrong,
and the audit now carries a correction. A one-source install is possible.
What it costs is the decision in [Phase 1](#phase-1-scope-decisions-the-user-makes).

The repo also holds `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,048 B), a vision
projector. It is relevant to the port's "text only" limitation, but out of
scope here.

All figures come from the GGUF headers, read by HTTP range request
([`gguf_tensor_census.py`](../results/research-results-2026-12-18-qwen4-inherited-assumptions/gguf_tensor_census.py),
one 16 MiB request per file). Nothing was downloaded whole.

### Resident tensors: ours against ISTA's

Non-expert and non-embedding tensors, layers 0–39 (the MTP layer is excluded),
in MB. From
[`resident_compare-output.txt`](../results/research-results-2026-12-18-qwen4-inherited-assumptions/resident_compare-output.txt):

| Family | ISTA types | Ours (MLX 8-bit) | ISTA |
| --- | --- | --- | --- |
| Output head | Q6_K | 540.3 | 417.2 |
| DeltaNet `attn_qkv_gate` (qkv and z fused, 12,288 rows) | Q5_K ×14, IQ4_XS ×10, Q4_K ×6 | 802.2 | 460.8 |
| DeltaNet `ssm_out` | Q5_K ×16, Q6_K ×7, IQ4_XS ×4, Q4_K ×3 | 267.4 | 172.4 |
| Attention `q` (with gate) | IQ4_XS ×6, Q5_K ×3, Q4_K ×1 | 178.3 | 97.5 |
| Attention `o` | Q5_K ×4, Q4_K ×4, Q6_K ×2 | 89.1 | 55.7 |
| Hyper-connections, shared expert | Q8_0 | 541.3 | 541.3 |
| Router | F32 | 41.9 | 83.9 |
| K, V, indexer, PLE projections, `beta/alpha` | BF16 | 51.6 | 97.6 |
| Norms, conv1d, `ssm_a`, `dt_bias`, the rest | F32 | small | small |
| **Total** | | **2,482.9** | **1,914.0** |

- **Wired memory: −0.569 GB as ISTA ships it** (2.483 → 1.914 GB). Our total
  plus the embedding's scales and 16 KB padding reconstructs the measured
  2,522,972,160 B to within 0.08%, so the model of our side is right.
- **Q8_0 is our own 8.5 bits per weight at another layout.** The
  hyper-connections and the shared expert cost the same either way.
- **The router and K/V/indexer/PLE are larger in ISTA's file.**
  - The router is F32, but the F32 values are BF16 widened: the low 16 bits
    were zero in every sampled value of `blk.0` and `blk.39`. So it holds the
    same numbers as our BF16 router, at twice the bytes (+42 MB).
  - `ssm_conv1d` is also BF16 widened.
  - The norm weights and `ssm_a` have non-zero low bits. The converter
    computed them in F32, so they are not plain copies of the source. Norms
    store `1 + w` in F32, as MLX does, except `ssm_norm`, which is unshifted.
    `ssm_a` is −exp(A_log), measured to 2e-8 (`results/validation-results-2026-12-18-qwen4-ista-reference/mapping.md`).
  - K, V, the indexer and PLE are BF16, the unquantized originals, where ours
    are 8-bit.
- **The embedding is BF16 in ISTA's file: 1,017 MB, against our 8-bit
  540 MB.** It is read with `pread` one row per token and is not wired
  (`results/benchmark-results-2026-12-05-ios-qwen4-embedding-off-gpu/`), so it
  costs disk (+0.48 GB) and 4 KB per token read instead of 2 KB, not memory.
- **The n-gram tables:** ISTA's Q8_0 is 21.76 GB (136 B per 128-value row).
  Ours are 4-bit, about 11.52 GB in `ngram.bin` (72 B per row). They are read
  with `pread`, 16 rows per token, so the type changes disk and download size,
  not wired memory or the number of reads.

### Quality, as measured

KLD against BF16 logits, llama.cpp, 2,048 context, 16 chunks
(`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/`):

| Combination | Mean KLD | Covers |
| --- | --- | --- |
| ISTA's whole file, n-gram at Q8_0 | **0.341** | Exactly what a migration with ISTA's n-gram split would ship |
| ISTA's experts, every other tensor Q8_0 | **0.3368** | Today's phone, approximately: Q8_0 stands in for our MLX 8-bit |

- ISTA's non-expert tensors cost about **+0.004 mean KLD** over 8-bit ones,
  about 2% of what the experts themselves add over the Q8_0 base (0.215).
- **0.341 does not cover ISTA's tensors with our 4-bit n-gram tables.** That
  combination has never been measured. If `ngram.bin` stays unsloth 4-bit,
  it needs its own run ([Phase 2](#phase-2-quality-gate-before-any-kernel-work)).
- Mean KLD is not task accuracy. No MMLU-Pro or GSM8K run covers either
  combination.

### The rejected alternatives

- **The cherry-picked hybrid, −0.674 GB.** It takes ISTA's types only for the
  five families where ISTA is smaller (head, `attn_qkv_gate`, `ssm_out`,
  attention q and o: 1,877.3 → 1,203.6 MB). It keeps our BF16 router and our
  8-bit K/V/indexer/PLE/HC/shared expert. That is 105 MB more saving than ISTA
  as shipped, but it is a new hybrid: two sources for resident tensors, two
  sets of kernels, and a quality figure nobody has measured. Rejected for
  "proper".
- **Uniform 4-bit (`mlx-community/Qwen4-35B-A3B-4bit-text`), about −1.1 GB.**
  It takes the 2,437 MB of quantized tensors from 8.5 to 4.5 bits per weight.
  It is not −1.5 GB, because that figure counted the embedding, which is no
  longer wired. Its kernels are cheap (4-bit affine is Gemma's format), but
  its quality is unmeasured, and it would still be a hybrid with ISTA's
  experts. The user said "not now" to measuring it on 2026-12-05.

### Why the memory matters beyond speed

- iOS wires every page of an `MTLBuffer` the GPU uses. Qwen4 runs at 5.3–5.4 GB
  wired at 16 slots, and kills come near 6.3 GB
  ([`QWEN4_PORT.md`](QWEN4_PORT.md#v1-limitations-to-fix-later)).
- All four kernel panics since the port came during system-wide memory
  starvation:
  - Three followed a storm of `proc-thrashing` kills in the same boot.
  - One came during a Qwen4 run with 60–90 MB free.
  - Gemma, at 3.3 GB, never set off such a storm.
  - The panic itself is a storage-stack watchdog after a sleep/wake. It is a
    correlation (n = 4), not a proof
    (`results/validation-results-2026-12-17-qwen4-phone-panics/`).

  0.57 GB less wired is headroom against that, whether or not it is spent on
  slots.

## Part 2: The migration plan

Effort is at Claude's pace: writing code takes hours, and calendar time goes
to cluster jobs, phone runs, cooldowns and the user's decisions.

### Phase 1: scope decisions the user makes

**1a. Where the n-gram tables come from.**

| Option | Disk and download | Install code | Quality |
| --- | --- | --- | --- |
| **ISTA Q8_0 (split 2)**, the proper option | `ngram` 21.76 GB, **+10.2 GB** on today's 11.52 | **One source.** One GGUF range installer for every file, and the unsloth repack code goes (about 1,230 lines in `Qwen4Repacker`, `Qwen4InstallPlan`, `Qwen4SourceReader` and `Qwen4SourceSnapshot`) | Already measured: 0.341 is exactly this file |
| Keep unsloth 4-bit | Unchanged | Two sources stay. The safetensors repack code stays for `ngram.bin` alone | Unmeasured. Needs a KLD run of ISTA's file with the 4-bit tables put in |
| ISTA BF16 | 40.96 GB, +29.4 GB | One source | Best, unmeasured. Not proposed |

How to measure the difference, if wanted: one cluster job running llama.cpp
KLD on ISTA's first split plus a GGUF built from our 4-bit tables. Each table
is dequantized to BF16, which is exact to BF16 rounding of the affine values.
That is about half a day including the queue, with predictions first.

The phone has 256 GB. A fresh install would go from about 26.8 GB to about
36.9 GB with ISTA's Q8_0. Lookup cost doesn't change: 16 reads per token
either way, each within one 16 KB page.

**1b. The embedding.** ISTA's is BF16, 1.017 GB. The default for "proper" is
to take it as shipped: +0.48 GB of disk, no wired cost, and a 4 KB row read per
token. Anything else would mean requantizing or a second source.

**1c. Lossless narrowing of the F32 router (optional).** The router's F32 values
are exactly BF16 widened, so storing them as BF16 loses nothing. It is a
relayout, not a requantization, and it saves 42 MB of wired memory (0.611 GB
in all, instead of 0.569). `ssm_conv1d` is the same, at 2 MB. The strict
reading of "as shipped" keeps F32. The default here is BF16, after a check
over all 40 layers that every low half is zero. The user may overrule it.

**1d. The tokenizer and the other small files.** ISTA's GGUF carries a
tokenizer (`gpt2` model, `qwen4` pre-tokenizer, EOS 248046, BOS and EOS not
added). Our runtime stops on [248046, 248044], so the stop tokens already
agree. The GGUF's chat template introduces itself as a compatibility template
with "deliberate omissions". So:

- `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
  `config.json` and `generation_config.json` stay from a pinned Hugging Face
  source. Today that is the unsloth revision. They are small.
- Verification, about 30 minutes, no phone: range-read the GGUF's
  `tokenizer.ggml.tokens`, `merges` and `token_type` arrays. Compare them
  entry by entry with `tokenizer.json`'s vocab, merges and added tokens.
  Also check `config.json`'s hyperparameters against the GGUF's `qwen4exp.*`
  keys. Any mismatch stops the migration until it is understood.
- **Verified 2026-12-18:** all 248,044 base tokens, 33 added tokens and
  247,587 merges agree in order, as do the pre-tokenizer, EOS 248,046, pad
  248,044 and the hyperparameters, PLE and n-gram hash constants included.
  One difference, harmless to us: ids 248,060–248,065 (FIM and repo tokens)
  are type 3 (control) in the GGUF where `tokenizer.json` implies 4. It only
  changes how llama.cpp parses its own text; our runtime tokenizes from
  `tokenizer.json`, and the references are fed ids
  (`results/validation-results-2026-12-18-qwen4-ista-reference/results.md`).

These files are "what ISTA lacks" in the format our runtime reads. They are
not a second source of weights.

**Decided by the user, 2026-12-18:**

- **1a: the n-gram tables come from ISTA's Q8_0 split.** One source; the
  unsloth repack code goes.
- **1b: the embedding as shipped,** BF16.
- **1c: the router is stored as BF16.** The check over all 40 layers came
  back clean: 0 of 110 F32 router, shared-expert-gate and conv1d tensors
  have a value with non-zero low bits
  (`results/validation-results-2026-12-18-qwen4-ista-f32-narrowing/`), so all
  three are stored as BF16, losslessly.
- **Rollback: the old files are deleted right after a verified upgrade,** as
  `Qwen4AffineExpertRemoval` did.
- **Quality: the user accepts ISTA's measured quality** (ISTA's model card and
  our 0.341 from 2026-12-10). No new KLD study. Phase 2 shrinks to proving
  that our engine computes the same function as ISTA's file, by layer and
  logit checks against references (Phase 5).
- **Kernels must be fast on the first try.** Every new kernel gets a written
  roofline target at Qwen4's shapes before it is written, a micro-benchmark on
  the Mac and the phone against it, and tests that assert Qwen4's shapes take
  the fast pipeline. A missing fast path fails loudly instead of degrading.

### Phase 2: quality gate, before any kernel work

- **If 1a is ISTA Q8_0:** the shipping combination is ISTA's model file
  itself, and its 0.341 is measured. The gate is a confirmation:
  - Re-run that KLD at the pinned revision `44ffdcf` with llama.cpp at a
    pinned commit, so the number and the reference both match what we ship.
  - If cheap, add MMLU-Pro and GSM8K through llama.cpp on the same file,
    against today's hybrid stood in by Q8_0 non-experts. That puts a task
    accuracy beside the 0.004 KLD.

  This costs one or two cluster jobs, under a day with the queue.
- **If 1a is unsloth 4-bit:** the shipping combination is new. Run its KLD
  (Phase 1a's method) before anything else, with predictions committed
  first. A result above about 0.35 would reopen 1a.
- **A reference that comes free with "proper":** once our runtime reads
  ISTA's bytes as they are, llama.cpp on the same GGUF computes the same
  model. It does not compute it to float reordering, as this plan first said:
  llama.cpp rounds the activation vector before most matmuls (Q8_K for K and
  IQ weights, Q8_0 for Q8_0, BF16 for BF16), and its own CPU and GPU builds
  differ by 1.6e-2 at layer 0 and 0.13–0.21 at layer 39. So it is a
  tolerance-level reference, with the tolerances in
  `results/validation-results-2026-12-18-qwen4-ista-reference/results.md` (Phase 5). It still checks the whole runtime:
  - per-layer dumps through llama.cpp's eval callback;
  - logits on the `real-generation-v1` prompts;
  - greedy text over a few hundred tokens.

  This is stronger than the fp32 Hugging Face dumps the port was checked
  against, which differ from any quantized build by the quantization itself.
  It needs the patched llama.cpp that understands `qwen4exp` (the 2026-12-10
  runs used commit `845648f8` plus patches).

Runs alongside Phases 3 and 4.

### Phase 3: format

- **`resident_index.json` gains a block type per tensor.** Today a tensor is
  a dtype plus MLX `bits`/`groupSize`. It becomes a GGUF type name: Q4_K,
  Q5_K, Q6_K, IQ4_XS, Q8_0, BF16 or F32. Its size is checked as rows × blocks
  per row × block bytes (144, 176, 210, 136, 34 B per 256/256/256/256/32
  values). Shapes stay [out, in]: GGUF's [ne0, ne1] is [in, out], and rows
  are stored row-major in both.
- **Fused tensors stay fused.** `attn_qkv_gate` (qkv and z) and
  `ssm_beta_alpha` (b and a) are copied as single tensors. The runner takes
  sub-ranges of rows.
- **The row order is a risk to check, not to assume.** A llama.cpp converter
  may reorder fused DeltaNet rows. The method is the one the 2026-12-10 expert
  layout check used: range-read one tensor of each family, dequantize it in
  Python, and compare row by row with our MLX tensor by relative RMS. About
  0.05–0.12 means aligned; about 1.4 means unrelated rows. It takes tens of
  MB of range reads, on the Mac or the cluster.
- **Semantic transforms:** `ssm_a` is stored as −exp(A_log), and some norms
  were computed in F32. The runner reads them as GGUF means them; the layer
  check (Phase 5) confirms it.
- **Implemented 2026-12-18, behind `qwen4InstallsFormatV2` (off).** The
  contract is `Sources/TurboFieldfareFormat/Qwen4FormatV2.swift`; the
  results are in `results/validation-results-2026-12-18-qwen4-ista-install/`. Facts that differ from
  this plan's estimates:
  - `model_weights.bin` is 1,873,690,624 B (760 tensors), not about 1.92 GB.
    `token_embd` is a separate BF16 `token_embd.bin` (1,017,118,720 B).
  - The router, the shared-expert gate and `ssm_conv1d` (110 tensors) are
    narrowed from F32 to BF16; non-zero low bits fail the install.
  - The n-gram tables in split 2 (data offset 192) are packed from row 0:
    table h starts at the sum of the primes before it, not on 64-row
    boundaries. The tensor has 498 rows past the last table, rounded up to a
    multiple of 512; they are not zero, and nothing addresses them. The
    manifest records each table's `rowOffset`; the runtime takes it from
    there rather than working it out.
  - The layout check is done: almost every family maps as is, but the 32
    DeltaNet value heads are stored in llama.cpp's tiled order (see Phase 5),
    in `results/validation-results-2026-12-18-qwen4-ista-reference/mapping.md`.
- **The version goes from 1.1 to 2.0.** The Gemma magic stays, so old tools
  refuse the directory cleanly. `ngram.bin` either becomes a byte-for-byte
  copy of the Q8_0 tensor (1a ISTA) or keeps its 72 B records (1a unsloth).
- **Upstream merge cost is low.** The Qwen4 format lives in files of our own
  (`Sources/TurboFieldfareFormat/Qwen4*.swift`) that upstream never touches.
  Gemma's `.gturbo` v1 is unchanged.

Effort: half a day with format tests (`TurboFieldfareFormatTests`). It doesn't
depend on Phase 2, except on the 1a choice.

### Phase 4: kernels

**Implemented 2026-12-19.** Both stages merged into main:

- **4a, audit item 1** (`7cddf57`): the i-quant routed prefill runs on the
  matrix units (`qwen4_moe_iq_mpp_*`), and the simple kernels are gone. Long
  prefill on the iPhone 17 went **62.74 / 69.92 → 46.76 / 46.44 s (−25.5%)**.
  Prefill bytes moved −0.15%, because FP16 routed outputs shift later
  routing, so prefill bytes are not an exact control for a numerics change
  (`results/benchmark-results-2026-12-18-ios-qwen4-iq-prefill-mpp/`).
- **4b** (`a80794b`): decoders for Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 and BF16 in
  `qwen4_gguf_loader.metal`, bit-exact against ggml golden blocks. Each has a
  GEMV (32 or 16 lanes per row) and a matrix-unit kernel
  (`qwen4_gguf_linear.metal`), behind `Qwen4GGUFLinear`, which throws rather
  than falling back. On the M1:
  - matrix units at 0.98–1.04× the 8-bit floor's TFLOP/s;
  - the GEMVs at 0.6× the floor's GB/s or better, 13 of 18 shapes at 0.8× or better;
  - all resident decode GEMVs, summed: 40.8 against 51.4 ms per token.

  The API is in `results/benchmark-results-2026-12-19-qwen4-gguf-resident/api.md`.
  It is not wired into the runner until Phase 5. The device suites for 4b
  run with Phase 5's, and there is no separate phone micro-bench (the
  user's decision of 2026-12-19).
- **Audit item 4** (`d6f211e`, `d8529f0`): dense prefill attention runs the
  TensorOps kernel at head dim 256. Long prefill **−4.3 s (−9.3%)**,
  `fa-attn` GPU 12.17 → 8.10 s. The sparse third chunk now holds most of the
  remaining attention time
  (`results/benchmark-results-2026-12-19-ios-qwen4-prefill-attention-tensorops/`).

The plan as written before the work follows.

What exists, in `Sources/TurboFieldfare/Metal/MoE/qwen4_moe_iq.metal` and the
CPU reference
`Sources/TurboFieldfareValidation/Support/Reference/MoE/GGUFIQReference.swift`:

- Six i-quant block types (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S),
  each with a `half_dot` decoder.
- Decode GEMV-shaped expert kernels: one simdgroup per row, 2-byte loads by
  the load-width rule.
- "Simple" prefill kernels, which decode each row again for every token.
- A golden-block test against ggml's own dequantization (`GGUFIQReferenceTests`,
  blocks produced by a cluster job).

No K-quant, IQ4_XS or GGUF Q8_0 decoder exists in Metal or in the CPU
reference. The Q4_K tensors in ISTA's expert totals belong to the MTP layer.
The existing BF16 code is the vision tower's (`VisionLinearBF16`).

To build, for each new type (Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0) plus BF16 and
F32:

- **A CPU reference decoder,** tested bit for bit against ggml golden blocks
  from one cluster job, as for the i-quants.
- **A decode GEMV** in the existing `half_dot` style. It covers the DeltaNet
  projections, attention q/k/v/o, the indexer, the hyper-connection mixes, the
  shared expert, PLE, the head (Q6_K, 248,320 rows) and the router.
  - The head needs care: it is 9.8 ms of 76 GPU-ms per token today.
    Q6_K's 6-bit unpack is more ALU per byte than 8-bit affine.
- **Prefill on the matrix units:** dequantize a tile of blocks into
  threadgroup memory as half, then `matmul2d`. All Qwen4 projections already
  meet the MPP path's shape rule (t ≥ 16, n % 128 == 0).
- **Kernel tests** against the CPU reference with a seeded `SplitMix64` and a
  named tolerance, visible to the device test bundle. The device kernel
  suites pass on the phone (Apple10). The Mac keeps building, and
  `Scripts/test.sh` passes.

**Share the machinery with audit item 1, and sequence the two together.**
Audit item 1 moves the i-quant routed prefill onto the matrix units. Today it
takes 34.5 of 56.4 GPU-seconds on the long prompt, and the estimate is about
64 → 30–35 s of long prefill. That needs the same piece this migration needs:
a "GGUF blocks → half tile" loader feeding `matmul2d`, parameterised by block
type. Proposed order:

1. Build the tile loader and matrix-unit prefill for the six i-quant types
   first. That is audit item 1. It needs no format change, has its own
   measurable gain, and gets its own predictions and phone A/B.
2. Add the five new block types to the same loader and the same GEMV
   skeleton. Most of the migration's kernel work is then "a new decoder",
   not a new kernel.

Effort: about 1–1.5 days for item 1, then 2–3 days for the new types and
their tests, plus a device-suite run per stage. The golden-block cluster job
can start on day one.

### Phase 5: runtime

- **Wire the runner by tensor type** instead of `Qwen4Linear`'s 8-bit-only
  path. The fused `attn_qkv_gate` ([q; k; v; z]) and `ssm_beta_alpha` ([b; a],
  beta first) take row sub-ranges, and `ssm_a` and the norms are read as GGUF
  stores them:
  - **Tiled value-head order.** GGUF value head n is MLX head
    `(n % 16) * 2 + n / 16`, so it reads key head `n % 16`. This covers the v
    and z rows of `attn_qkv_gate`, both halves of `ssm_beta_alpha`, `ssm_a`,
    `ssm_dt.bias`, the v channels of `ssm_conv1d`, and the columns of
    `ssm_out`. Those columns cannot be un-permuted byte for byte (128-column
    chunks fall inside 256-value super-blocks), so the runtime runs in tiled
    order: `kh = j / 2` in `qwen4_dn_recurrent` becomes `j % 16`.
  - **F32 `ssm_a`** in place of BF16 `a_log`: `g = ssm_a[j] * softplus(a + dt_bias)`.
  - **n-gram rows:** row i of table h is GGUF row `rowOffset[h] + i`, from
    the manifest.
- **Layer by layer against references:**
  - the harness's layer-check mode against the existing fp32 dumps, where
    drift should stay of the quantization's order;
  - against llama.cpp's per-layer dumps of the same GGUF (Phase 2), at the
    tolerances in `results/validation-results-2026-12-18-qwen4-ista-reference/results.md`: layer 0
    `attn_mix` ≤ 2e-2 (was 3e-3), layers 0–2 `mixer_out` ≤ 4e-2 and prefill
    `mlp_out` ≤ 8e-2 (was 4e-2), router overlap ≥ 0.97 on layers 0–2, layer 39 ≤ ~0.35 rising smoothly, prefill top-1 ≥ 85%,
    teacher-forced decode top-1 ≥ 13/16. A bug looks like a step at one key,
    not a high worst layer. The reference is `llama-cpu-f32` (CPU, F32 KV, no
    flash attention); its dumps feed the harness's `--qwen4-check` as they
    are. They sit in the cluster's scratch until about 2027-01-02, and one
    case (short) is copied to the Mac's gitignored `scratch/`. Run the same
    check on today's build as the baseline. Past 2,051 tokens llama.cpp runs
    its own block selection, which was not checked against the model's
    code; both reference prompts are below it.

  A disagreement with llama.cpp but not with fp32 points at our mapping. A
  disagreement with both points at a kernel.
- **Re-check the fitted next-layer guess.** The router values do not change
  (F32 = our BF16, bit for bit). But every hidden state does, so the guess
  fitted on today's hidden states may lose precision (0.538 on the iPhone 17,
  `results/benchmark-results-2026-12-14-ios-qwen4-fitted-guess/`).
  - Measure precision on the new weights.
  - Re-fit on the cluster if it drops by more than about 0.02. The app ships
    the 39 MiB file, so a re-fit is an app update.

Effort: 1–2 days, mostly comparison runs on the Mac and the cluster.

**Status (2026-12-19): implemented, checked on the phone.** The runtime loads
both formats in one binary; 1.x runs the code it ran before.

- **Load.** `Qwen4Model` reads a 2.0 folder (V2 manifest and resident index,
  cross-validated) and `Qwen4ForwardRunner+FormatV2.swift` maps every resident
  tensor by its GGUF name. It throws if any tensor in the index goes unused, and
  asks `Qwen4GGUFLinear.selection` for every projection at each token count
  the runner will use. There are no fallbacks.
- **Kernels.** Typed instantiations
  ([targets and M1 results](../results/benchmark-results-2026-12-19-qwen4-runtime-v2/results.md)):
  - F32 norm vectors;
  - `qwen4_deltanet_recurrent_v2`: tiled order, F32 `ssm_a`;
  - Q8_0 n-gram rows;
  - BF16 embedding rows.

  The BF16 instantiations keep their names and bodies, and every target was
  met.
- **Mac tests.** `Qwen4FormatV2RunnerTests` runs on a synthetic 2.0 folder
  built from random GGUF blocks:
  - each ISTA shape's pipeline at t=1 and t>1;
  - full tensor coverage;
  - a forward against an FP32 CPU forward, block by block (≤ 9e-4; reading
    DeltaNet in grouped order gives > 0.2);
  - n-gram rows at the manifest's offsets.
- **Phone, against llama-cpu-f32**
  ([results](../results/validation-results-2026-12-19-qwen4-v2-layer-checks/results.md)).
  No step at any layer, and closer than 1.x at every layer:
  - layer 39: 0.203 / 0.141;
  - router overlap, layers 0–2: 0.978–0.992;
  - decode top-1: 31/32.

  Layer 0 `attn_mix` is 1.4e-2 and prefill `mlp_out` on layers 1–2 reaches
  6.7e-2, over the first proposals (3e-3, 4e-2). Against fp32 HF layer 0 is
  8e-3, which is the weight difference. That puts the gap with identical
  weights in llama.cpp's activation rounding.

  **Decided by the user, 2026-12-19: the tolerances against llama-cpu-f32
  are layer 0 `attn_mix` ≤ 2e-2 (was 3e-3) and prefill `mlp_out` on layers
  0–2 ≤ 8e-2 (was 4e-2).** llama.cpp's CPU build rounds activations to 8 bits
  (the Q8_0 and Q8_K vec-dot types) before these products, while our kernels
  keep FP16. The old bounds came from comparing two llama.cpp builds that both
  round, so they could not see it. The evidence:
  - drift rises smoothly, with no single-layer step;
  - 2.0 sits below 1.x at every layer;
  - fp32 prefill top-1 is 3/4;
  - the per-block kernel tests hold at 9e-4.

  Under these limits every 2.0 check is met.
- **Fitted guess.** Precision is 0.615 against 1.x's 0.618–0.622, so it needs
  no re-fit. `NextLayerGuess/index.json` maps the 2.0 source hash to the same
  file.

### Phase 6: install

**Implemented, and the default since 2026-12-19.** `qwen4InstallsFormatV2`
is on: new installs are 2.0. A complete 1.x install stays installed and
loadable, and Settings offers it the update (about 24.7 GB) with bytes and an
ETA. Step 5's "part-downloaded until the swap" became "Update available" or
"Update part-downloaded" on a model that still runs, because 1.x must stay
usable until the swap. The update starts with the model unloaded, and nothing
loads while it runs, because the swap replaces the folder the runtime maps.
Stopped or failed, 1.x loads as before and the next start resumes without
fetching finished jobs again. A finished folder now carries no scratch: the
empty `.ista-staging`, stray `.part` files and the expert install's lock are
removed before the swap, and a rerun over a finished folder clears them. A
rerun after a stop between the experts' link and the manifest no longer links
a second copy of the experts. Tests cover a stop at each step, including
between receipt and manifest and while the old files are deleted. The 1.x
install path and the switch stay until Phase 8. The real upgrade on the phone
is still to run.

**Implemented 2026-12-18, behind `qwen4InstallsFormatV2` (then off):**
`Qwen4ISTAInstall` in `Sources/TurboFieldfareRepack/Core/Qwen4/`, the app's
upgrade card, and the repack CLI's `--qwen4-ista <dir> [--ista-files a,b]`.
The pinned hashes come from an independent Python relayout; the Swift
installer reproduced `model_weights.bin` and `token_embd.bin` byte for byte,
and `ngram.bin`'s pin rests on the Python run alone (the Mac lacked the disk).
The real upgrade on the phone waits for Phase 5; the steps are in
`results/validation-results-2026-12-18-qwen4-ista-install/results.md`. The
phone had 59.6 GB free on 2026-12-18.

**Fresh install.** One range installer, generalised from `Qwen4IQExpertInstall`,
which already range-reads the pinned GGUF and checks each output file against a
pinned SHA-256 in `Qwen4IQExpertTable`.

| File | Source | Size |
| --- | --- | --- |
| `model_weights.bin` (resident, layers 0–39, 16 KB aligned) | split 1, ranges | about 1.92 GB |
| embedding (`pread`, not wired) | split 1, `token_embd` | 1.02 GB |
| `packed_experts_iq/` × 40 | split 1, as today | 12.19 GB (11.36 GiB) |
| `ngram.bin` | split 2 (Q8_0), or unsloth 4-bit | 21.76 GB, or 11.52 |
| tokenizer, config, chat template | pinned Hugging Face files | under 20 MB |
| **Total** | | **about 36.9 GB, or 26.7 with unsloth n-gram** (26.8 today) |

- Every output file gets a pinned SHA-256, computed once on the cluster from
  the pinned revision.
- Files are written sequentially, one at a time. Nothing may scatter the
  installed layer files.
- The MTP layer and the vision projector are skipped.

**Upgrading installs already on phones.** Model it on
`Qwen4AffineExpertRemoval`:

1. **Check disk first.** The new resident weights plus embedding need about
   2.94 GB free, plus 21.76 GB if the n-gram tables change. With too little
   space, say so in the install UI and change nothing.
2. Download the new files beside the old ones, by range, and verify each
   against its pinned SHA-256.
3. Swap crash-safely:
   - Write the new manifest and the receipt bound to it, receipt first, as
     the affine removal does.
   - A stop between the two leaves a state the next launch finishes.
   - Until the swap, the old model stays usable.
4. Delete the old `model_weights.bin` (about 3.06 GB with its 8-bit
   embedding) and, if 1a is ISTA, the old `ngram.bin` (11.52 GB).
5. Show progress in the existing install card, with bytes and an ETA, as the
   i-quant expert download does. The model reads as part-downloaded until
   the swap.

On the phone the download is about 2.9 GB, or about 24.7 GB with the n-gram
change, against about 26.8 GB for a reinstall.

Effort: 1–2 days with tests, plus one real upgrade on the phone from a current
install. That run takes hours of download.

### Phase 7: phone measurement, predictions first

`results/benchmark-results-<date>-ios-qwen4-ista-resident/predictions.md` is
committed before the first scored run. The protocol is `real-generation-v1`
in A B B A order, with 5-minute cooldowns, thermal recorded, and the old build
against the new at equal slots. Rough sizes now, for planning only:

| Metric | Expected | Why |
| --- | --- | --- |
| Wired, resident | −0.57 to −0.60 GB (0.04 GB more with 1c) | The census: 0.569 GB like for like, plus about 32 MB of the 8-bit embedding's scales and biases that sit inside today's measured 2.523 GB and have no BF16 counterpart. It is exact arithmetic, so a miss means a mapping error |
| Peak footprint | down by about the same | |
| Decode tok/s at 25 slots | +2 to +4% | Decode GPU time −10 to −13 ms/token, because 0.57 GB less is read per token, if the new GEMVs read at the 8-bit kernels' bandwidth. Decode is storage-bound (storage busy 84–86%), so only part shows. A slower Q6_K head would cancel it. |
| Bytes/token, hit rate | unchanged | Same experts, same slots |
| Prefill | ±5% | Prefill bytes unchanged. The projections are on the matrix units either way |
| Generated text | changes | The weights change. The control becomes agreement with llama.cpp on the same GGUF (Phase 2) |

**Then a decision point:** spend the memory on slots or on headroom.

- 0.569 GB is about 12 slots at 47,628,288 B per slot over 40 layers, so
  25 → 37. On the 16 → 25 step's curve that is an estimated **+7 to +13%
  tok/s**, to be measured.
- Or keep 25 slots and run 0.57 GB further from the ~6.3 GB kill line.

Effort: a day of runs and cooldowns per comparison.

**Done 2026-12-19**
(`results/benchmark-results-2026-12-19-ios-qwen4-ista-resident/`). One build,
the model folder as the only variable, long and short A B B A, the phone
charging:

- **Resident bytes −649,281,536 B (−25.7%), exact:** 2,522,972,160 →
  1,873,690,624. Phone-wide wired memory fell by a median 0.67 GB.
- **The peak-footprint row above was wrong.** Footprint, peak and the jetsam
  headroom did not move (within ±15 MB). The resident weights are a read-only
  `mmap`, and clean file-backed pages are not in the footprint. So the saving
  makes the rest of the phone roomier but buys **no** room against the app's
  own kill line, and the slots option above does not follow from it: 12 more
  slots would still cost ~0.57 GB of footprint against the same limit as
  today. Whether to spend footprint on slots is a separate question, to be
  measured on its own.
- **Decode +5.2% short and +2.6% long,** with `cb1-wait` −9 to −10 ms per
  token and bytes/token and hit rate unchanged. Part of the GPU saving
  reappears as exposed storage time, because a shorter `cb1` hides less of
  the early read.
- **Prefill −4% long.** Short prefill was −37% (7.7 → 4.8 s, about 3 s sooner
  to the first token). A profiling pair found the GPU work the same on both
  models, and a profiled 1.x run that began with more free memory did not
  show the cost. The likely cause is 1.x's larger mmapped resident set being
  partly evicted, then faulted back in, on a loaded phone. It is not a 1.x
  kernel defect.
- **Controls held.** Arm A's text was byte-identical to the 1.x text from
  before the Phase 5 merge.

### Phase 8: cleanup

**Implemented 2026-12-19.** The runtime reads only format 2.0: the 8-bit
resident path, its kernels and tests, the BF16-norm and grouped-head DeltaNet
variants, the 4-bit n-gram decode and the embedding's GPU path are gone, with
the harness's `--qwen4-install`, `--qwen4-embed-gpu`, `--qwen4-no-gemv` and
`--qwen4-no-mpp`. A 1.x folder is refused at load ("Qwen4 format 1.x: update
the model"), and the app reads it, complete or not, as part-downloaded with
the update as its reason, so it never loads; the update (`Qwen4ISTAInstall`)
stays, and its conversations stay listed. The unsloth repack, its install
client, the `qwen4InstallsFormatV2` switch and the affine-expert removal are
gone, and Qwen4's descriptor names ISTA's repository, revision and header
digest. The device suites are still to run on the phone.

The plan, as written before it:

Once Phase 7 holds, remove:

- the 8-bit resident path: `Qwen4Linear`'s 8-bit kernels and their tests;
- the 8-bit decoding inside the hyper-connection, shared-expert and PLE
  kernels;
- the 8-bit embedding row decode;
- with 1a ISTA, the whole unsloth repack and install path and its tests.

Then run the full `Scripts/test.sh` and the device suites, and update
`QWEN4_PORT.md`, `RUNTIME_CONTROLS.md` and the README numbers.

**Rollback** is the previous app build, with one caveat. Once the upgrade has
deleted the old files, that build sees a part-downloaded model and would have
to install the old resident files again (about 14.6 GB from unsloth). To keep
rollback cheap, delete the old files one release later, at 3.06 GB (or
14.6 GB) of disk until then. The default proposed here is to delete them
right away, as the affine removal did.

Effort: half a day.

### Phase 9: TestFlight

Upgrade and fresh-install tests on the iPhone 17 come first, then the normal
TestFlight process. The release notes say the model's other tensors changed,
and give the size of the one-time download.

### Order, parallelism and risks

| Phase | Effort | Needs | Runs alongside |
| --- | --- | --- | --- |
| 1 Decisions | user; checks 30 min | | |
| 2 Quality gate | under a day; half a day more for 1a unsloth | 1a | 3, 4 |
| 3 Format | half a day | 1a | 2, 4 |
| 4a IQ prefill on matrix units (audit item 1) | 1–1.5 days plus phone A/B | nothing | everything; can start now |
| 4b New block types | 2–3 days | 4a's loader | 2, 3 |
| 5 Runtime | 1–2 days | 3, 4b, 2's llama.cpp dumps | |
| 6 Install | 1–2 days plus a phone upgrade | 3 | 5 |
| 7 Phone measurement | about a day | 5, 6 | |
| 8 Cleanup | half a day | 7 | |
| 9 TestFlight | hours | 8 | |

In all, about 7–11 working days. Runs, cluster queues and phone downloads
are about a third of that.

Risks, roughly most likely first:

1. **Row order and transforms in the converted tensors** (fused DeltaNet rows,
   `ssm_a`, norms). Caught early by Phase 3's layout check and Phase 5's layer
   check, and cheap to fix once found.
2. **New GEMVs slower per byte than the 8-bit ones,** above all the Q6_K
   head. Decode could then lose a few percent at equal slots while still
   gaining 0.57 GB. Measured in Phase 7. A slower head would get its own
   kernel work.
3. **The fitted guess loses precision** on the new hidden states. A re-fit
   is a cluster job and an app update.
4. **The upgrade download on users' phones** (2.9 or 24.7 GB) and its disk
   check. A failed or stopped upgrade must leave the old model working.
5. **Reference drift:** 0.341 was measured with a patched llama.cpp. Phase 2
   re-measures at pinned revisions so the number matches what we ship.
6. **More disk** with ISTA's n-gram tables (+10.2 GB) on 128 GB phones, if
   those are ever supported.

## In plain words

Today's Qwen4 model mixes two downloads. The parts read from storage on every
word (the experts) come from ISTA, because they are smaller and faster. The
parts that stay in memory come from the first download, which stores them
larger than ISTA does.

Moving everything to ISTA's file would free about 0.57 GB of the phone's
memory. That can buy roughly 7–13% more speed, or a safer margin against the
crashes seen when the phone runs short. ISTA's own measurements put its whole
file within a hair of today's quality.

The work is about one to two weeks, and much of it is shared with a separate
job that should make reading long prompts about twice as fast. Existing users
would download about 3 GB once.

Three choices are yours:

- **The n-gram tables.** Take ISTA's version too, for one clean source and
  already-measured quality, at about 10 GB more storage. Or keep today's
  smaller ones, which needs one quality check.
- **Spending the memory.** Once it is freed, spend it on speed or on safety.
- **Rollback.** Delete the old files at once, or keep them for one release
  so going back costs nothing.
