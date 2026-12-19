# Qwen4 format 2.0: side install and layer-check baselines (Phase 5)

Validation, not a speed measurement. iPhone 17, 8 GB, iOS 26.6, Release.

## The 2.0 model beside the 1.x model

`--autorun --qwen4 --qwen4-ista-install --qwen4-folder qwen4-v2` at
`59d2b79`, 2026-12-19, unplugged. The harness mirrored the 1.x model into
`Documents/qwen4-v2/qwen4.gturbo` by hard links (50 files, no bytes copied),
then ran the real installer (`Qwen4ISTAInstall.run`) on the mirror, so the run
was the 1.x → 2.0 upgrade path.

- 2,489 s; 24,651,296,768 B downloaded at about 9.9 MB/s: `model_weights.bin`,
  `token_embd.bin` and `ngram.bin`, each matched its pinned SHA-256. The
  i-quant experts were hard-linked, not fetched. `upgraded=true`.
- Free space 61.35 → 36.71 GB. The 1.x model in `Library/Application Support`
  is untouched (2.82 GB `model_weights.bin`, 10.73 GB `ngram.bin`).
- Wart for Phase 6: an empty `.ista-staging` folder is left inside the
  finished model folder.
- Log: `logs/ista-side-install.log` (container path redacted).

## Reference dumps on the phone

- `Documents/qwen4-dumps-v1`: fp32 Hugging Face dumps, 4 prompts.
- `Documents/qwen4-ista-llama`: llama.cpp `llama-cpu-f32` on ISTA's GGUF,
  short-explanation (74 tokens) and medium-review (438 tokens), 1,099 files
  each, pushed 2026-12-19.

## Baselines on today's 1.x runtime

**fp32 HF** (`--qwen4-check qwen4-dumps-v1`, `d4b6283`, arm B of
`results/benchmark-results-2026-12-19-ios-qwen4-prefill-attention-tensorops/logs/check-B.log`):
prefill top-1 2/4, decode top-1 85/96, router 0.8751, worst layer 0.779 @ 23.

**llama-cpu-f32** (`--qwen4-check qwen4-ista-llama`, `59d2b79`,
`logs/check-1x-llama.log`):

| | medium-review | short-explanation | 2.0 tolerance |
| --- | --- | --- | --- |
| Layer 0 `attn_mix` | 1.62e-2 | 1.60e-2 | ≤ 3e-3 |
| Layers 0–2, worst | 9.30e-2 (`mlp_out` 2) | 9.62e-2 (`mlp_out` 2) | ≤ 4e-2 |
| Router overlap, layers 0–2 | 0.977–0.983 | 0.966–0.981 | ≥ 0.97 |
| Layer 39 `layer_out` | 0.230 | 0.194 | ≤ ~0.35 |
| Last-token prefill top-1 | match | miss (550 vs 332) | — |
| Teacher-forced decode top-1 | 16/16 | 16/16 | ≥ 13/16 |

Summary line: worst layer 0.230 @ 39, router 0.9166, prefill top-1 1/2,
decode top-1 32/32. 1.x's resident tensors are not ISTA's (8-bit unsloth
weights, 8-bit embedding), so its early layers sit an order of magnitude
above the 2.0 tolerances, as expected; the 2.0 runtime should land inside
them. The harness counts prefill top-1 on the last prompt token only; the
reference's ≥ 85% is over all prompt tokens.

## The 2.0 runtime (Phase 5)

`2e5d68f` on branch `worktree-agent-a8395dc7f86023866` (built as `1c22361`, the same code before a rebase onto `15e407b`),
Release, installed over the app, 2026-12-19. Each run with
`--qwen4-folder qwen4-v2`; the log's `model-format=2.0
source=sha256:c6cae00e…0a645 folder=qwen4-v2` line confirms which model
loaded. Check mode never turns on expert skipping: `layerCheck` runs the
runner as loaded, and only the generate path calls `setExpertSkip`. Check mode
logs no battery; the generation run right after the checks logged 70%,
unplugged, thermal nominal.

### Against llama-cpu-f32 (`logs/check-2.0-llama.log`)

| | 1.x medium / short | 2.0 medium / short | Tolerance (since 2026-12-19) | 2.0 |
| --- | --- | --- | --- | --- |
| Layer 0 `attn_mix` | 1.62e-2 / 1.60e-2 | **1.41e-2 / 1.41e-2** | ≤ 2e-2 (first proposal 3e-3) | met |
| Layers 0–2 `mixer_out`, worst | – | 2.55e-2 / 2.63e-2 | ≤ 4e-2 | met |
| Layers 0–2 `mlp_out`, worst | 9.30e-2 / 9.62e-2 | 6.73e-2 / 6.72e-2 (prefill, layer 2); decode ≤ 3.4e-2 | prefill ≤ 8e-2 (first proposal 4e-2) | met |
| Layer 3 `mixer_out` (first full attention) | – | 3.02e-2 / 3.13e-2 | ≤ 6e-2 | met |
| Router overlap, layers 0–2 (prefill) | 0.977–0.983 / 0.966–0.981 | 0.986–0.988 / 0.978–0.992 | ≥ 0.97 | met |
| Layer 39 `layer_out` | 0.230 / 0.194 | 0.203 / 0.141 | ≤ ~0.35, smooth | met; no step at any layer |
| Last-token prefill top-1 | 1/2 | 2/2 | – | – |
| Teacher-forced decode top-1 | 16/16, 16/16 | 15/16, 16/16 | ≥ 13/16 | met |

Summary line: worst layer 0.203 @ 39 (1.x 0.230), router 0.9295 (1.x 0.9166),
prefill top-1 2/2 (1/2), decode top-1 31/32 (32/32). `layer_out` rises smoothly
over the 40 layers on both prompts, and is below 1.x's at every layer of both.

### Against fp32 HF (`logs/check-2.0-fp32.log`)

| | 1.x | 2.0 |
| --- | --- | --- |
| Layer 0 `attn_mix` (the two prompts with layer taps) | 2.1e-4 to 2.3e-4 | 7.5e-3 to 8.3e-3 |
| Prefill top-1 (last token) | 2/4 | 3/4 |
| Teacher-forced decode top-1 | 85/96 | 85/96 |
| Router overlap | 0.8751 | 0.8741 |
| Worst layer | 0.779 @ 23 | 0.701 @ 23 |

The HF dumps read MLX's weights, which 1.x reads too, so 2.0's 8e-3 at layer 0
is the weight difference (BF16 against 8-bit embedding, 0.0072; Q8_0 against
8-bit HC weights, about 0.01; `mapping.md`).

### Why layer 0 `attn_mix` was over the first proposal, 3e-3

The three-way reading at layer 0 `attn_mix`:

- 2.0 against HF, different weights, both unrounded arithmetic: 8e-3.
- 2.0 against llama.cpp, the **same** weights: 1.4e-2.
- HF against llama.cpp (the reference's own table): 1.6e-2, and
  √(0.8² + 1.4²) = 1.6.

So the 1.4e-2 is llama.cpp's arithmetic, not a weight or mapping difference:
with identical bytes, the only thing left is that llama.cpp's CPU build rounds
the HC input to Q8_0 before both Q8_0 HC products (`hc_attn_down_inject`, then
`hc_attn_up` on the 256 activations), and `attn_mix` gates each of the 8,192
values with its own `sigmoid(up)`. The 3e-3 proposal was set at twice
llama.cpp's GPU-against-CPU figure, 2.4e-4, but those two builds round
activations the same way (Q8_1 and Q8_0 blocks of 32 with the same scale), so
that figure could not see this. A misread embedding or HC tensor shows as
≥ 0.1, and the synthetic-folder test pins the kernels and the mapping at
≤ 9e-4 per block. The `mlp_out` excess at layers 1–2 in prefill is the same
kind: the routed experts are IQ3_XXS, whose activations llama.cpp rounds to
Q8_K, and 1.x sits higher still (9.3e-2).

**Revised tolerances, the user's decision of 2026-12-19:** against
llama-cpu-f32, layer 0 `attn_mix` ≤ 2e-2 (was 3e-3) and prefill `mlp_out` on
layers 0–2 ≤ 8e-2 (was 4e-2). The reason: llama.cpp's CPU build rounds
activations to 8 bits (the Q8_0 and Q8_K vec-dot types) before these
products, while our kernels keep FP16. The old bounds came from comparing two
llama.cpp builds that both round, so they could not see this. The evidence:
the drift rises smoothly with no single-layer step, 2.0 sits below 1.x at
every layer, prefill top-1 against fp32 HF is 3/4, and the per-block kernel
tests on a synthetic 2.0 folder hold at 9e-4. Under these limits every row of
the table above is met. The revised table is in
`../validation-results-2026-12-18-qwen4-ista-reference/results.md`.

### Fitted next-layer guess (`logs/guess-2.0-long.log`)

`--case long-synthesis --qwen4-context 8192 --slots 25 --max-new 1024
--qwen4-folder qwen4-v2`, defaults otherwise (`expert-skip=off`, early read 2
per layer, the bundled `qwen4-35b-a3b.bin`). Prompt SHA-256 `b12e4a71…537b8`
as logged. Battery 70%, unplugged, thermal nominal throughout.

- **precision=0.615**, against 0.618–0.622 on 1.x
  (`results/benchmark-results-2026-12-18-ios-qwen4-iq-prefill-mpp/logs/long-synthesis-*.log`).
  A drop of at most 0.007, under the 0.02 that would call for a re-fit.
- Generated 616 tokens (EOS), hit rate 0.6651, decode bytes/token 153.29 MiB,
  prefill 29,267.5 MiB, peak footprint 1.908 GB. One run, not an A/B: the
  wall-clock comparison is Phase 7's.
