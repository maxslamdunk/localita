# Qwen4 sparse attention (QSA): predictions

Written 2026-12-17, before any real-model run of the sparse path.

## What changed

Qwen4's full-attention layers (3, 7, …, 39) now run the model's own sparse
attention when a query sees more than 512 complete 4-token blocks (position
2,051 on). Each layer's indexer scores the blocks, the query attends to the
512 best plus the 0–3 tokens of the incomplete block, and the runner's
context is no longer capped at 2,048 tokens (`maxContextCap` 16,384; the app
stays at 2,048 until this is measured). Kernels: `qwen4_indexer.metal`,
tested against `Qwen4IndexerRef` on the Mac (7 tests, `Qwen4IndexerTests`).
The reference semantics were read off the cluster's transformers build
(`Qwen4MoeTextQSAIndexer`, `select_compression_indices`).

## The check

One text, about 5,000 tokens: GSM8K test problems with solutions, then
problem 1 again, whose solution can be copied from ~4,500 tokens back
(`jobs/long_reference.py`). Teacher-forced on two sides:

- **Reference:** transformers on one H100, the BF16 checkpoint with the
  app's IQ3_XXS experts dequantized (the 2026-12-14 skip-accuracy model),
  in two arms: sparse (the model's attention) and dense (every block selected).
- **Phone:** the iPhone 17 harness `--qwen4-teacher`, `--qwen4-context 8192`,
  sparse and `--qwen4-dense`.

Scored positions: 1,500–1,999 (dense on every side: the phone-vs-reference
baseline) and the last 600 predictions (sparse). At four positions in the
sparse region, every full layer's selected blocks are compared.

## Predictions

1. **Selected blocks, phone vs reference (sparse):** mean overlap
   |A ∩ B| / 512 **≥ 0.90** over 10 layers × 4 positions, no layer-position
   below 0.75. A selection unrelated to the reference's would overlap about
   512 / C ≈ 0.41–0.47 here.
2. **Top-1 agreement in the sparse region**, phone-sparse vs
   reference-sparse: within **2 points** of the dense-region baseline
   (phone vs reference at 1,500–1,999), and **not below** phone-dense vs
   reference-sparse.
3. **Mean NLL of the text in the sparse region:** |phone-sparse −
   reference-sparse| ≤ |phone − reference in the dense region| + 0.03 nats.
4. **The copied solution:** the next-token top-1 matches the text on
   ≥ 90% of the repeated solution's tokens, phone-sparse and
   reference-sparse alike.
5. **Controls:**
   - Positions below 2,051 run the existing dense kernels (bitwise equal in
     `Qwen4IndexerTests` for dense rows), so a short-prompt generation gives
     **byte-identical text (SHA-256)** at `--qwen4-context 2048` and `8192`.
   - The dense-region scores of the phone's two arms are identical (same
     kernels below 2,051).
   - The device kernel suites pass on the phone (Apple10), with
     `Qwen4IndexerTests` included.
6. **Memory at `--qwen4-context 8192` against 2048:** peak footprint
   **+0.17 to +0.19 GB**. KV +125.8 MB (10 layers × 6,144 tokens × 2 KiB),
   indexer keys and block keys +31.5 MB, scratch about +18 MB.

## What would falsify it

- Mean overlap below 0.80, or any layer-position below 0.6: the selection
  is not the model's (RoPE, norm fold, block mean, or tail handling wrong).
- Phone-sparse agreeing with reference-sparse no better than phone-dense
  does, while the reference's own sparse and dense arms differ.
- Different text at contexts 2048 and 8192 on a short prompt.
- A footprint step much larger than item 6.

Speed at long context is not predicted here. It gets its own prediction
before a speed run.
