# Qwen4: choices inherited from Gemma or the first build, audited

2026-12-18, at `94de9da`. A read of Qwen4's runtime path for shape guards,
settings and weight choices that came from Gemma or from the first Qwen4
build (2026-12-05, affine experts) and were never re-checked for Qwen4 as it
runs today: ISTA IQ3_XXS experts, 25 slots, the fitted early-read guess,
grouped decode attention, 8,192 context.

**No performance claim is made here.** Nothing in the runtime changed. Every
"expected gain" below is arithmetic for deciding what to measure next; each
fix still needs predictions committed before its run (AGENTS.md).

What was run:

- [`gguf_tensor_census.py`](gguf_tensor_census.py): reads the header of
  ISTA's pinned GGUF by HTTP range request (one 16 MiB request; nothing else
  downloaded) and lists all 911 tensors with type and size, in
  [`gguf_tensors.json`](gguf_tensors.json). Output:
  [`census-output.txt`](census-output.txt).
- [`resident_compare.py`](resident_compare.py): our GPU-resident tensors
  against the same tensors in ISTA's file. Output:
  [`resident_compare-output.txt`](resident_compare-output.txt).
- No phone run. The iPhone showed `unavailable` to `devicectl` all session,
  so the medium-review prefill profile the brief welcomed was not taken, and
  `resident_index.json` was not pulled from the phone. Instead:
  - prefill is read from the existing **profiled** long-synthesis run
    (`results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/logs/prof-long-B.log`,
    a profiling run, not a speed figure); medium is scaled from it and from
    the affine medium profile of 2026-12-05;
  - our resident sizes are derived from tensor shapes. They add up to
    2,520.9 MB against the 2,522,972,160 B the phone's warm-up reads (−0.08%),
    so the derivation holds.

## Qwen4's profile, the ground this stands on

Decode is storage-bound: storage busy 84–86% of every decode
(`…-12-17-ios-qwen4-grouped-attention/results.md`). Taking 5.9 ms/token of
GPU work out of `cb1-wait` gave +1.8% tok/s there. So GPU-only decode wins
are worth roughly **+0.3% tok/s per ms/token**, and the decode levers are
bytes: hit rate, slots, early-read waste, skipping.

GPU time per block, iPhone 17, profiled long-synthesis (2,951 prompt tokens,
3 prefill chunks), from `prof-long-B.log`:

| Prefill block | GPU s | Share | | Decode block | GPU ms/token |
| --- | --- | --- | --- | --- | --- |
| routed experts | **34.54** | 61% | | deltanet (4 projections, core, out_proj) | 24.6 |
| full attention (`fa-attn`) | **13.53** | 24% | | routed experts | 15.5 |
| deltanet | 3.10 | 5% | | head | 9.8 |
| router | 2.38 | 4% | | hyper-connections | 9.2 |
| hyper-connections | 1.50 | 3% | | fa-qkv | 4.4 |
| everything else | 1.38 | 2% | | shared expert | 3.2 |
| **total** | **56.42** | | | fa-attn + gate/o_proj | 4.7 |
| | | | | **total** | **76.0** |

Long prefill took 63.8–64.8 s of wall time in the four unprofiled runs, of
which the CPU waited 38.1–38.8 s on the GPU and 21.3–21.8 s on reads
(25,857 expert reads, 29,243.8 MiB, all misses). Prefill is GPU-bound first
and storage-bound second. Medium-review (438 tokens) prefill is 9.4–12.1 s
(`…-12-10-ios-qwen4-iq-experts/`, `…-12-17-…`); scaled from the long profile
its GPU time is about 6.6 s, of which routed experts about 5.1 s. That is an
estimate, not a measurement.

## The ranked table

Ranked by expected gain against cost. "Measured for Qwen4" means measured in
the configuration that runs today (IQ experts), unless the column says what
else.

| # | Where | What is inherited | Measured for Qwen4? | Expected gain, as arithmetic | Cost | Next step |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `Metal/MoE/qwen4_moe_iq.metal:1431–1500` (`qwen4_iq_prefill_phase1/2`), dispatched at `Kernels/MoE/Qwen4RoutedExpertsIQ.swift:330–361` | The first build's "simple" routed prefill: every weight row is decoded again for every token, FP32 activations, no matrix units. Gemma's routed prefill moved to the matrix units in PF-19; Qwen4's IQ experts never did. | **Partly.** Long: routed 34.5 s of 56.4 GPU-s (profile above). Medium prefill did not get faster with IQ experts (`…-12-10-ios-qwen4-iq-experts/`). The kernel itself was never A/B'd. | **Prefill.** Routed work is 5.9 TFLOP for the long prompt (944K expert-token pairs × 3 × 512 × 2048 × 2), run at 172 GFLOP/s. Gemma's matrix-unit kernel ran 8.6 TFLOP in 4.3 s, ~2 TFLOP/s (PF-19). At ~1.5–2 TFLOP/s: long routed 34.5 → 3–4 s, medium ~5.1 → ~0.5 s. Prefill then waits on reads (overlap is on): **medium 9.4–12.1 → ~6–7 s (−30 to −45%)**, **long ~64 → ~30–35 s (−45 to −55%)**. Decode: none. | 1–2 kernels: dequant each IQ block type (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, Q4_K; the decode dequant already exists) into FP16 tiles, then `matmul2d`; CPU-reference tests per type; device suites; a reply-side quality gate as PF-19's; long + medium A B B A. No format change. | Predictions, then the kernel behind a runtime switch, then the A/B. Take a medium profile first if the phone is reachable. |
| 2 | `Sources/TurboFieldfare/Kernels/Quant/Qwen4Linear.swift:14–44` (8-bit only); the repack (`Qwen4Repacker`) | Resident weights are the unsloth MLX build's 8-bit affine (8.5 bpw): 2.52 GB, all wired. Chosen at the first build, when the experts came from the same source. Since 2026-12-13 the experts come from ISTA, whose file stores the same non-expert tensors smaller. | **Partly.** Quality only: ISTA's whole file scored 0.341 mean KLD against 0.3368 for ISTA's experts with Q8_0 elsewhere (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/`), so ISTA's non-expert tensors cost about +0.004. Memory and speed never measured. | **Wired memory −0.67 GB** (2.52 → 1.85 GB): ISTA's types for five tensor families save 674 MB, ISTA's file as it is saves 569 MB ([below](#2-resident-weights-from-istas-gguf)). That buys **14 slots** (47,628,288 B per slot over 40 layers): 25 → 39, or the same 25 with 0.67 GB more headroom against the ~6.3 GB wired kill line. On slots: 16 → 25 IQ slots (+56%) took the hit rate 62.0 → 71.9% and gave +19% tok/s (one run each, probe in `…-12-10-…`); 25 → 39 is the same step, so **+8 to +15% tok/s** if spent on slots, less if diminishing. Decode GPU also falls ~12–15 ms/token (673 MB less read per token), worth +2 to +4% alone. | Kernels: GEMV and matrix-unit prefill for Q5_K, Q6_K and IQ4_XS (Q4_K dequant exists in the expert kernels); fold the merged `attn_qkv_gate` (12,288 rows) into the runner. A layout check of each tensor against the MLX one (llama.cpp's converter may reorder DeltaNet rows). Install: range-read ~1.2 GB more from the pinned GGUF; `resident_index.json` gains a type per tensor, a `.gturbo` format change. Phone: wired-memory run, then slot sweep. | A KLD run on the cluster of exactly the hybrid (our router, norms, K/V, indexer, PLE, HC and shared expert; ISTA's head, DeltaNet projections, q and o). If it holds, build it. |
| 3 | `Runtime/Qwen4/Qwen4ForwardRunner.swift:474–482` (`prefill`: chunks outside layers) | Chunk-major prefill. Gemma's PF-20 (layer at a time across chunks) was never ported: Qwen4 was built with the chunk loop outside the layers. | **No.** | **Prefill, prompts over 1,024 tokens.** Long reads 25,857 → at most 10,240 (40 layers × 256 experts): **−60% prefill bytes**, prefill reads 21 s → ~8.5 s at the measured 1.44 GB/s. Gemma gained −17.8 to −24.6% long wall. After item 1 the long prefill is read-bound, so this takes it from ~30–35 s to ~15–20 s. Medium (one chunk): none. Matters more since the 8,192 context allows longer pasted prompts. | Runner restructure: each layer's attention or DeltaNet chunk by chunk (DeltaNet state is already per layer), then its routed experts once over the prompt. Prompt-wide rows ~32 KB/token for X (≈ 100 MB at 3K), so a cap as Gemma's (4,096). Test: text identical to chunk-major. Long A B B A. | Predictions, then build behind a switch as Gemma's `--no-layer-major-prefill`. Order after item 1, whose gain decides how read-bound prefill is. |
| 4 | `Kernels/Attention/PrefillAttention.swift:114–121`; Qwen4 asks for `.causalTiled` outright at `Kernels/Attention/Qwen4FullAttention.swift:168` | The TensorOps prefill attention accepts only Gemma's full-layer shape: head_dim 512, 16/2 heads, scale 1.0. Qwen4 (256, 16/2, 1/16) runs the scalar tiled kernel, one threadgroup per query and head. Same class of fallback as the decode guard fixed in `5c1a6c6`. | **Partly.** Long `fa-attn` 13.5 s profiled; never compared with a TensorOps path. | **Prefill, long prompts and deep chats.** Long attention is ~650 GFLOP (3.95M query-key pairs per head × 16 heads × 10 layers × 1,024), run at 48 GFLOP/s. TensorOps ran 9–11× the tiled kernel for Gemma (PF-17): 13.5 → ~1.5–3 s, **−10 to −12 s of long prefill GPU**. Medium: ~0.3 s → ~0.05. A 300-token follow-up at 4K context: ~2 s → ~0.2 s. | A head_dim-256 variant of the TensorOps kernel with a scale parameter; kernel test against the CPU reference; device suites (Apple10). The sparse prefill kernel (`qwen4_attn_prefill_sparse`, `Metal/Attention/qwen4_indexer.metal:324`) is a separate, harder variant. Long A B B A. | Predictions, then the dense variant only. Worth more once items 1 and 3 have made long prefill GPU-bound again. |
| 5 | `Runtime/Qwen4/Qwen4Engine.swift:315` (`defaultEarlyReadsPerLayer = 2`) | Two early reads per layer, decided 2026-12-05 on affine experts (1.9 MB reads, 1.2–1.3 ms) because two fit a 2.8 ms idle window (`cb1-wait` 110 ms / 40 layers) (`…-12-05-ios-qwen4-early-read/`). | **No**, not on IQ experts. | **Decode, ±5–8% tok/s, sign unknown.** The window has halved: `cb1-wait` is 55–57 ms/token (≈1.4 ms/layer), and IQ reads take 1.24–1.38 ms. One read now fits; the second overruns, and the 12-17 run saw early reads still in flight when `io` began. Against that, the fitted guess raised precision to 0.538 for two reads (`…-12-14-ios-qwen4-fitted-guess/`). | No code (the harness's `--qwen4-early-read N` exists). Short + medium A B B A of 1 vs 2: 8 runs, ~1.5 h of phone. | Predictions, then the A/B. Cheapest item on the list. |
| 6 | `Runtime/Qwen4/Qwen4ForwardRunner.swift:575–579` (`encodeShared` in cb1, before the CPU's wait) | Gemma runs the resident shared expert on the GPU while `io` reads ("the resident shared-expert branch runs on the GPU meanwhile", AGENTS.md). Qwen4's first build encoded it into cb1, so the CPU waits for it before it starts the layer's reads. | **No.** | **Decode +0.5 to +2% tok/s.** 3.2 ms/token of shared-expert GPU time leaves the critical path; on a storage-bound phone only the storage-idle part converts, by the +0.3%/ms rate above. | Move it into its own command buffer committed after cb1 and before cb2 (queue order keeps cb2's reads of its output safe). Output bitwise identical. One A B B A. | Bundle with item 7 as one small runner change, each with its own prediction. |
| 7 | `Runtime/Qwen4/Qwen4ForwardRunner.swift:555–561` (router encoded once per token) | The first build's router loop: in prefill, one 256 × 2048 BF16 GEMV dispatch per token per layer (118K dispatches for the long prompt). | **Partly.** Long router 2.38 s profiled. | **Prefill −2.3 s long (~4%), ~−0.3 s medium.** One batched T-token product plus top-8 per row would take ~0.1 s. Decode: none. | A batched router kernel (or the BF16 path through a matmul) and a batched top-k; test against the CPU reference, bitwise per row if the reduction order is kept. | Small; do with item 6. |
| 8 | `Runtime/Qwen4/Qwen4Engine.swift:252–265`; thresholds from Gemma | Expert skipping's thresholds: only Gemma's 0.08 and 0.10 were tried. Off by default for Qwen4, the user's decision (2026-12-16). | **Partly.** 0.10 on the phone: +21.5% / +14.1% tok/s (`…-12-14-ios-qwen4-expert-skip/`); quality: 0.10 −1.50 MMLU-Pro (p 0.03), **0.08 −0.45 (p 0.52), no measurable cost** (`results/validation-results-2026-12-14-qwen4-skip-accuracy/`). 0.08's speed on the phone: not measured. | **Decode +4 to +7% tok/s at 0.08**, if offered: 0.08 drops 0.23–0.28 experts per layer against 0.10's 0.85–0.89, so about a third of 0.10's effect. Most of Qwen4's droppable experts weigh 0.08–0.10, so a threshold between them buys little over 0.08. | One A B B A, short + medium. No code. | Only if the user wants an opt-in 0.08 for Qwen4; the default is theirs. |
| 9 | `Infrastructure/Streaming/PreadExpertStreamer.swift:565` (`useCountDecay = 0.97`); uniform slots per layer | LFU decay fitted in Gemma replay (CACHE-11; 128 experts, top-8). Qwen4 has 256 experts per layer, top-8: an expert is routed 3.1% of tokens against Gemma's 6.25%, so the 0.97 window (~33 plans) holds about one use per expert and counts are noisy. Slots are uniform per layer, a Gemma property; IQ layer strides differ 0.74–1.36 MB. | **No.** | **Decode +0 to +4% tok/s.** Gemma's replay found decayed LFU +0.5 hit points, a learned policy +1.3, Belady +8.4 over LFU on one prompt. A slower decay for Qwen4, or a per-layer slot split, might give 0.5–1.5 points: −2 to −5% bytes/token. Also separates the short → long hit-rate drop (0.72 → 0.66) into content and length. | A `--qwen4-trace-routing` harness flag (top-8 ids, weights and 256 logits per layer per token, ~20 KB/token); 3 phone runs, no cooldowns needed; port `results/research-results-2026-10-03-cache-policy/sim/` to 40 layers × 256 experts. Replay runs on the Mac in seconds per policy. About a day, mostly the port. | The trace flag and replay, then a phone A/B only for a policy that gains ≥ 1 point. |
| 10 | `Runtime/Qwen4/Qwen4Engine.swift:85` (`defaultMaxChunk = 1024`); scratch sized from it in `Qwen4ForwardRunner.swift:385–460` | Chunk 1024, kept 2026-12-05 on affine experts for −40.5% medium prefill reads, at +215 MB of scratch held for the whole session. A decode cost of ~5.6% at 1024 was seen once and never settled (`…-12-05-ios-qwen4-early-read-n3/results.md`, "An aside"). | **Partly.** Prefill reads, yes (affine; IQ reads the same experts). The decode cost, no. | **Memory −0.2 GB** after a prefill if the T-sized scratch is released or made purgeable (≈ 4 IQ slots of memory). **Decode 0 to +5%** if the suspected pressure effect is real. With item 3, attention chunks could also shrink. | A full-length decode A B B A of chunk 256 vs 1024; then scratch that decode does not use released after prefill. | The A/B, after items 1–3 change what prefill needs. |
| 11 | `Kernels/Attention/Attention.swift:414–448` (`partialPipeline`, `combinePipeline`) and the split-KV chunk counts | Specialized partial and combine pipelines exist only for Gemma's 512/16/2 and 256/16/8. Qwen4's partial pass is specialized since `5c1a6c6`; its combine pass falls back to the generic `attention_decode_combine`, and its chunk counts are Gemma's. | **No.** | **≤ +0.3% tok/s.** All of decode attention is 2.7 ms/token at ~3K context, and the combine pass is a fraction of it. | Function constants for 256/16/2, a bitwise test. | Leave unless someone is in that file anyway. |
| 12 | `Sources/TurboFieldfareApp/Core/Configuration/AppModelGenerationSettings.swift:72–84` | 12 GB phones are offered 24 affine-memory slots (38 IQ slots), "unmeasured" in the code's own comment. | **No.** | Unknown; a 12 GB phone would show it. | A sweep on a 12 GB phone. | When a 12 GB phone is at hand. |

### Checked and found fine for Qwen4

| Where | Choice | Why it stands |
| --- | --- | --- |
| `Kernels/Attention/Attention.swift:157–158` | Grouped vector decode guard | Admits 256/16/2 since `5c1a6c6`; scored (`…-12-17-…`). |
| `Kernels/Primitives/RoPE.swift` | Specialized RoPE pipelines for Gemma's shapes | Qwen4 does not use them: RoPE on dims 0–63 is inside `qwen4_attention.metal`'s q/k prep. |
| DeltaNet, shared expert, router, head, hyper-connections, n-gram PLE | Shape-specific kernels | All are Qwen4's own (`qwen4_*.metal`), written for Qwen4's shapes; no Gemma guard on their path. `Qwen4Linear.usesMPP` needs `n % 128 == 0`, which every Qwen4 projection meets, so no prefill projection falls back. |
| `Qwen4Engine.swift:140` | Warm-up `read` | Measured on Qwen4 (`…-12-05-ios-qwen4-warm/`); the resident file did not change with the IQ experts. |
| `Qwen4Engine.swift:324` | GPU keep-alive on | Measured on IQ experts (`…-12-13-ios-qwen4-keepalive-iq/`, `…-12-14-…-keepalive-drain/`, `…-thermal/`), before grouped attention. |
| `Qwen4Linear.swift:21–22` | One-token GEMV | Measured on Qwen4 (`…-12-05-ios-qwen4-gemv/`); resident weights only. |
| Embedding by `pread` | Embedding table off the GPU | Measured on Qwen4: −0.52 GB wired (`…-12-05-ios-qwen4-embedding-off-gpu/`). |
| Prefill read overlap, matrix-unit projections | Prefill controls | Measured on Qwen4 (`…-12-05-ios-qwen4-prefill-overlap/`, `…-prefill-mpp/`). The routed experts' kernel is item 1. |
| `F_NOCACHE` on expert reads | Gemma's 2026-10-03 choice | Not measured for Qwen4, but the reason holds harder: sys-filebacked is 0.9 GB during a Qwen4 decode, so the file cache has nothing to give. |

## Item notes

### 1. The IQ routed prefill kernel

The comment above the kernel says it plainly: "each row is decoded again for
every token (from cache), so they cost about one decode GEMV per token and
expert". Phase 2 also runs one simdgroup per slot over `max_count`
tokens, so a tile with one hot expert keeps seven simdgroups idle.

The affine Qwen4 routed prefill took 3.4–3.7 GPU-s on medium
(`…-12-05-ios-qwen4-prefill-mpp/`); the IQ one, scaled from the long profile,
takes about 5.1 s. The IQ experts read 0.626× the bytes, but in prefill the
kernel spends more than the reads save, which is why medium prefill did not
improve when they came in.

### 2. Resident weights from ISTA's GGUF

The header confirms the brief's figures. Per tensor family, without the MTP
layer (from [`resident_compare-output.txt`](resident_compare-output.txt)):

| Family | ISTA's types | Ours, MB | ISTA, MB |
| --- | --- | --- | --- |
| DeltaNet `in_proj_qkv` + `in_proj_z` (merged `attn_qkv_gate`, 30 layers) | Q5_K ×14, IQ4_XS ×10, Q4_K ×6 | 802.2 | 460.8 |
| Output head | Q6_K | 540.3 | 417.2 |
| DeltaNet `out_proj` (`ssm_out`) | Q5_K ×16, Q6_K ×7, IQ4_XS ×4, Q4_K ×3 | 267.4 | 172.4 |
| Attention `q_proj` (10 layers) | IQ4_XS ×6, Q5_K ×3, Q4_K ×1 | 178.3 | 97.5 |
| Attention `o_proj` | Q5_K ×4, Q4_K ×4, Q6_K ×2 | 89.1 | 55.7 |
| Hyper-connections, shared expert | Q8_0 | 541.3 | 541.3 |
| Router | F32 | 41.9 | 83.9 |
| K, V, indexer, PLE projections, `beta/alpha` | BF16 | 51.6 | 97.6 |
| **All non-expert, non-embedding** | | **2,482.9** | **1,914.0** |

- **ISTA's file as it is would save 0.569 GB.** Taking only the five
  families where ISTA is smaller, and keeping ours elsewhere, saves
  **0.674 GB**, with only three new block types (Q5_K, Q6_K, IQ4_XS).
  Q8_0 is our 8.5 bpw at another layout, so there is nothing to gain there.
- The brief's ~1.95 GB for ISTA's GPU-resident equivalent is 1.914 GB here,
  and the saving 0.57 GB as estimated.
- **The install cannot come from one source.** The n-gram tables are not in
  the GGUF. ISTA ships them apart, in the repo's `ngram/` folder, as Q8_0
  (21.76 GB) or BF16 (40.96 GB), against the 4-bit tables we install
  (~11.5 GB in `ngram.bin`). So `ngram.bin` would still come from unsloth,
  and the tokenizer too.
  *Corrected 2026-12-18:* the Q8_0 n-gram file is the GGUF's second split
  (`split.count = 2`, its one tensor the 912th), so ISTA's model is one
  source; only the tokenizer and config files come from elsewhere. See
  [`docs/QWEN4_ISTA_MIGRATION.md`](../../docs/QWEN4_ISTA_MIGRATION.md).
- The uniform 4-bit alternative the user deferred on 2026-12-05
  (`mlx-community/Qwen4-35B-A3B-4bit-text`) would take the 2,437 MB of
  quantized tensors from 8.5 to 4.5 bpw: about **−1.1 GB wired**, not −1.5
  (that figure counted the embedding, which is no longer wired). Its kernels
  are cheaper (4-bit affine is Gemma's format), but its quality is
  unmeasured, while ISTA's types have a measured +0.004 KLD.
- The memory also matters beyond speed: the four kernel panics since the
  port all happened under system-wide memory starvation
  (`results/validation-results-2026-12-17-qwen4-phone-panics/`).

### 5. Two early reads, re-examined

The 2026-12-05 decision rested on window arithmetic: two 1.2–1.3 ms reads in
a 2.8 ms window. Both terms changed. Reads are 1.24–1.38 ms; the window, set
by GPU work, is about half (`cb1-wait` 113.8 → 55–57 ms/token since the IQ
experts and grouped attention). By the same arithmetic one read fits and two
do not, which is the condition under which Gemma's second read cost 15–26%.
The fitted guess pulls the other way. Only the A/B can say which wins.

## Open item: footprint grows ~0.1 GB per 1,000 tokens

Over the 8,191-token fill the footprint grew 0.103 GB per 1,000 tokens
(1.877 → 2.655 GB), and 0.106 in the 4,096 fill
(`results/validation-results-2026-12-17-qwen4-sparse-attention/results.md`).
The KV cache and indexer keys are 20.4 KiB per token, a fifth of it. Also
visible in `prof-long-B.log`: +32 MB over 256 decode tokens.

**A hypothesis, not checked:** there is no `autoreleasepool` anywhere in the
runtime, the app or the harness. Each Qwen4 decode token creates at least 41
command buffers (one per layer and one more, plus the keep-alive's) and
roughly a thousand compute encoders. If those objects are autoreleased and the
generating thread's pool drains only when generation ends, ~2.5 KB per command
buffer, or ~100 B per encoder, would give the observed ~0.1 MB per token. The check is cheap: wrap `forward` in `autoreleasepool { }` and repeat
the 4,096 fill. If confirmed, Gemma's runner may have the same growth.

## Records fixed in this session

- `results/validation-results-2026-12-13-qwen4-iq-install/results.md`: the
  install size sentence subtracted the affine experts twice. Correct
  figures: the repack without the affine experts is 14.57 GB (13.57 GiB; with
  them it was 34.06 GB, of which they were 19.49 GB, the free space their
  removal returned), plus 12.19 GB (11.36 GiB) of IQ experts, about 26.8 GB.
  `docs/QWEN4_PORT.md` already had it right.
- `MEASUREMENTS.md`: a correction row for the 2026-12-04 slots-32 and
  2026-12-05 slots-40 rows, which matched UTC stamps against local-time
  Jetsam reports (both were killed within a minute, and the phone panicked
  after the first). Existing rows untouched.
- `results/benchmark-results-2026-12-05-ios-qwen4-slots/results.md`: a
  correction note to the same effect.

## Recommended order

1. **Early reads, 1 against 2** (item 5). No code, ~1.5 h of phone.
2. **The autorelease check** (open item). A one-line change and one fill
   run; it bears on long-chat memory, and so on kills and panics.
3. **IQ routed prefill on the matrix units** (item 1). The largest single
   gain: medium prefill −30 to −45%, long about −50%.
4. **ISTA's resident tensors** (item 2): a KLD run of the exact hybrid
   first, then kernels and the install change. −0.67 GB wired, to spend on
   headroom or on ~14 slots (+8 to +15% tok/s).
5. **Layer-major prefill** (item 3), then **TensorOps attention at
   head_dim 256** (item 4): long prompts from ~30 s toward ~15 s after item 3.
6. **Shared expert off the critical path and the batched prefill router**
   (items 6, 7): small, a few percent each.
7. Then the routing replay (item 9), the chunk scratch (item 10), and
   skipping at 0.08 if the user wants it offered (item 8).

## Summary for the user

Qwen4 still carries several shortcuts from its first week. The big ones are
in **prefill**, the wait before the first word. The part that runs the
experts over the prompt was written as a simple first version and never
upgraded the way Gemma's was. It takes 61% of the long prompt's GPU time, and
it is why the medium prompt did not get faster with the new experts. Doing it
properly should cut the medium wait from 9–12 s to about 6–7 s and roughly
halve the long one. Two more Gemma techniques that Qwen4 never got (reading
each expert once per layer, and the fast attention kernel, which Qwen4 is
locked out of by a Gemma-only size check) would bring a 3,000-token prompt
from about 64 s toward 15 s.

For **memory**, ISTA's file, where our experts already come from, stores the
other weights about 0.67 GB smaller, at a quality cost already measured as
tiny. That memory can buy more breathing room against the crashes, or
about 14 more expert slots for an estimated +8–15% speed. It needs three new
weight formats and an install change. (Corrected the same day: ISTA's file
does hold the n-gram tables, as its second part, so it could replace the
second download; see `docs/QWEN4_ISTA_MIGRATION.md`.)

For **speed while generating**, the phone is limited by storage, so most
fixes give a few percent. The one cheap test worth running first: the
"two early reads per layer" setting was chosen when expert reads were larger
and the GPU slower, and its reason no longer holds. One A/B, no code.

One surprise: the app's memory grows about 0.1 GB per 1,000 tokens of chat,
five times what the conversation itself needs. A likely cause is a missing
one-line cleanup in the generation loop; it is cheap to check.
