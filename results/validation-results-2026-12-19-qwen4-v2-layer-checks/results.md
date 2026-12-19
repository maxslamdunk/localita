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
