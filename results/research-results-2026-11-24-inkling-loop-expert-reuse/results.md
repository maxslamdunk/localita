# Inkling 2 Mini: cross-pass expert reuse, scored

Predictions: [`predictions.md`](predictions.md), committed first (`a666946`).
Runs: 2026-11-30, one H100 94 GB (driver 620.70.06), HF transformers
5.25.0.dev0 at `b03852d`, the vLLM 0.32.0 image's Python 3.12 / torch 2.13.0,
`thinkingmachines/Inkling-2-Mini` with its NVFP4 / MXFP8 experts dequantized
to BF16 on load (49.2 GiB on the GPU), hub kernels off, greedy, the published
chat template. The replay ran on CPU in the same image. Scripts are in
[`jobs/`](jobs/), as run. `replay.py` imports the skip study's
[`skipsim.py`](../validation-results-2026-11-11-skip-accuracy/jobs/skipsim.py),
which was copied beside it for the run.

**Verdict: drop the phone port** (decision rule: > 1.75×). At the same slot
memory as Gemma's 24 slots, the best layout (variant C) reads **2.61 / 2.24 /
2.37×** Gemma's phone bytes per decode token (short / medium / long). Even at
the 12 GB phones' 32-slot memory it is 1.61–1.87× Gemma's 24-slot value.
The cross-pass reuse the idea rested on is real (r₂ 0.60, about 10× chance),
but it only buys back Gemma's hit rate. It cannot offset a per-token read
ceiling 2.28× Gemma's.

The fidelity gate passed: **98 of 100 GSM8K questions** (bar ≥ 80%) through
the same BF16 path, at effort `low`. No reply hit the token cap. So the traces
come from a working model, and everything below is scored.

## Scored

| # | Prediction | Measured | Outcome |
| --- | --- | --- | --- |
| 1 | r₂, mean over the 12 loop layers, decode tokens: 0.35–0.70 | **0.600** (the three protocol prompts); 0.602 on the 18 wide prompts; 0.597 at effort 0 | **hit** |
| 1 | …highest at layer 6 (0.6–0.9), falling with depth | layer 6 **0.525**, then a flat 0.60–0.67 through layer 16, and 0.375 at layer 17 | **miss**: neither the layer-6 range nor the shape |
| 2 | r₃ against passes 1 ∪ 2: 0.45–0.80, above r₂ | **0.570**, *below* r₂ (0.604 with the repeat counted). Wide set 0.604, level with r₂ | range **hit**, ordering **miss** |
| 3 | Variant A hit rate 78–88% | **79.1 / 78.9 / 75.4%** | short, medium **hit**; long **miss** (below) |
| 4 | Variant C bytes/token ÷ Gemma's phone value: 1.2–1.8× | **2.61 / 2.24 / 2.37×** (419.3 / 418.1 / 484.2 MiB) | **miss**, above the range in all three |
| 4 | B above C by 5–15% | +11.1 / +10.6 / +10.5% | **hit** |
| 4 | E above C by ≥ 30% | +103 / +100 / +90% | **hit** |
| 5 | Repeated `short`: identical trace SHA-256 | identical trace (`18b9a2ec…`) and reply text | **hit** |
| 5 | GSM8K ≥ 80% | **98%** (98 / 100) | **hit** |
| — | Falsifier: r₂ < 0.20 at layer 6 | 0.525 | not falsified |

## Why prediction 4 missed

The prediction priced the reuse and under-priced the base. Per decode token,
Inkling's zero-hit ceiling is 48 applications × 8 experts, 44 of those
applications at 4,478,976 B (NVFP4, layers 0–19) and 4 at 8,211,456 B
(MXFP8, layers 20–23): **1,839.4 MB, 2.28× Gemma's 806.1 MB** (30 × 8 ×
3,358,720 B). That is 1.6× from the applications and 1.43× from the bytes per
expert. Variant C's hit rate (76.6 / 76.4 / 72.9%) sits within a point of
Gemma's phone rates (79.1 / 75.7 / 73.4%), so the ratio lands near the
ceiling ratio. For C to reach 1.8×, it would have needed a hit rate around
82–85%.

Sharing does help. A separate cache per pass at the same memory (E) is 2×
worse than one shared cache (C), and the greedy allocation gives the loop
layers 20–29 slots against 16 for the others. But each loop layer's cache now
serves 24 accesses per token instead of 8, at a slot count near Gemma's, so
its hit rate ends up about where Gemma's is.

Two smaller findings:

- **B4 (the MXFP8 tail re-quantized to 4-bit, 22 slots everywhere) beats C**
  (375.8 / 379.2 / 439.8 MiB, 2.03–2.34×). The 8-bit tail layers cost more
  than the loop layers' extra slots save. B4 also changes the output.
- **Reasoning effort 0 changes nothing that matters:** C at 405 / 416 /
  482 MiB, r₂ 0.597.

## Variants, protocol prompts

Decode miss bytes per token (MiB), the ratio to Gemma's phone value, and the
hit rate. The projected `io` is the misses at 1.65 GB/s. It is arithmetic,
not a tok/s claim; Gemma's phone `io` is 104 / 127 / 137–140 ms.

| Variant | Slot memory, GB | short | medium | long | projected `io`, ms |
| --- | --- | --- | --- | --- | --- |
| A, 24 per layer | 2.938 | 365.1 (2.27×), 79.1% | 368.0 (1.97×), 78.9% | 431.9 (2.11×), 75.4% | 232 / 234 / 274 |
| B, 19 per layer | 2.326 | 465.7 (2.90×), 73.5% | 462.4 (2.47×), 73.5% | 535.2 (2.62×), 69.4% | 296 / 294 / 340 |
| B4, 22 per layer, 4-bit tail | 2.365 | 375.8 (2.34×), 77.1% | 379.2 (2.03×), 76.9% | 439.8 (2.15×), 73.2% | 239 / 241 / 279 |
| **C, greedy at Gemma's 24-slot memory** | 2.416 | **419.3 (2.61×), 76.6%** | **418.1 (2.24×), 76.4%** | **484.2 (2.37×), 72.9%** | 266 / 266 / 308 |
| D-B, 26 per layer | 3.183 | 333.0 (2.07×), 81.0% | 336.4 (1.80×), 80.7% | 398.0 (1.95×), 77.3% | 212 / 214 / 253 |
| D-C, greedy at the 32-slot memory | 3.222 | 301.0 (1.87×), 83.5% | 300.8 (1.61×), 83.3% | 356.1 (1.74×), 80.4% | 191 / 191 / 226 |
| E, 10 per application | 2.299 | 850.6 (5.29×), 51.5% | 837.1 (4.47×), 51.9% | 919.7 (4.50×), 47.3% | 541 / 532 / 584 |

Gemma's 24-slot memory is 2.418 GB and its 32-slot memory 3.224 GB. The C and
D-C allocations were fitted on the 18 wide prompts and scored on the protocol
prompts. C's allocation, per stored layer 0–23:
`16 ×6, 28 24 22 20 23 23 25 24 25 24 27 29, 16 ×6`.

Prefill reads (variant C, whole prompt layer at a time in tiles of 8):
17,265 / 23,213 / 27,228 MiB. Gemma's long prefill on the phone reads
11,140 MiB with layer-major prefill
(`results/benchmark-results-2026-11-06-ios-prefill-layer-major/`). The
prompts tokenize to 64 / 466 / 3,252 tokens under Inkling's tokenizer.

The 18 wide prompts, mean over prompts: A 398 MiB (77.4%), C 450 (75.0%),
D-C 337 (81.8%), E 863 (50.8%). Their allocation came from the protocol
prompts.

## Reuse by layer (protocol prompts)

| Layer | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r₂ | 0.525 | 0.596 | 0.633 | 0.662 | 0.643 | 0.673 | 0.620 | 0.614 | 0.639 | 0.626 | 0.645 | 0.375 |
| r₃ | 0.559 | 0.655 | 0.697 | 0.718 | 0.658 | 0.628 | 0.560 | 0.588 | 0.553 | 0.487 | 0.501 | 0.231 |

These means include `p-short-repeat`, which is identical to `p-short`. The
router-weighted r₂ is 0.653 and r₃ 0.610, so the reused experts carry
slightly more than their share of the weight. Per prompt, r₂ runs 0.573
(long) to 0.617 (short); on the wide set, 0.538 (multi-turn chat) to 0.656
(a math word problem). Adjacent-token overlap within a layer is 0.21–0.54 in
most applications. It reaches 0.78 and 0.68 at layer 17's first two passes,
which are also where r₂ and r₃ collapse.

## Runs

- **Traces** (job 29883725, 1 h 18 min): 25 prompts at up to 1,024 new
  tokens. Each prompt's SHA-256 matched the protocol. Lengths and hashes are
  in [`logs/traces-29883725.out`](logs/traces-29883725.out), and the replies
  are in [`replies/`](replies/). The replies read as coherent. Each opens in
  the model's thinking channel. 14 of 25 reach the answer (`<|content_text|>`),
  and 11 are still thinking at the 1,024-token cap. So the decode window here
  is mostly thinking tokens. Effort 0, which thinks less, moved C by under 4%
  and r₂ by 0.003, so the mix is unlikely to matter. The decode rate was about 5 tok/s at
  batch 1 on the torch fallback path, which is not a speed figure for the model.
- **Smoke** (job 29883401): one prompt at 64 tokens, not scored.
- **Scoring** (job 29889414, CPU, 5 min 43 s): the replay's four tests passed,
  including an exact match against the skip study's `ReferenceSim`. Output:
  [`scores/score.json`](scores/score.json),
  [`logs/score-29889414.out`](logs/score-29889414.out).
- **Gate** (job 29891455, 14 min): the first 100 GSM8K test questions in
  batches of 20, effort `low`, up to 3,072 new tokens, greedy. 98 right;
  median reply 190 tokens, longest 821. Both misses are the model's own
  readings: "two times older" taken as 1 + 2 × 1 (answered 12, gold 8), and a
  10% speed-up priced as time ÷ 1.1 (answered 400/11, gold 36). Output:
  [`scores/gate.json`](scores/gate.json),
  [`logs/gate-29891455.out`](logs/gate-29891455.out). An earlier submission
  (job 29883726) stopped at import, because the container has no `datasets`.

The `.npz` traces (27 MB) are not committed. The trace SHA-256s are in the
trace log, and the traces can be regenerated with `jobs/trace.py` at the
pinned transformers commit.

## Deviations from the plan

- **No Gemma traces.** The BF16 Gemma build from the skip study was removed by
  a scratch purge on 2026-11-27, and rebuilding it would have meant about
  67 GB of downloads. The scored ratios are against Gemma's phone values, as
  prediction 4 specified, so no scored number depends on these traces. What's
  missing is a same-prompt Gemma replay on the wide set.
- **E ran without the prefill rule that avoids the previous tile's slots,**
  because at 10 slots a tile of 8 plus the previous tile's slots does not fit.
  Its decode figures are unaffected; its prefill is slightly optimistic.
- **The gate read GSM8K from a JSON export** (`jobs/gsm8k-test-100.json`, the
  first 100 test rows of `openai/gsm8k` at revision `740312a`). The container
  has no `datasets`, and the cached copy had been purged. The parquet was
  downloaded again (419,088 B, SHA-256 `ee7b8da9…`).

## What would change the verdict

The gap is structural, not a cache-policy problem. Closing it would need
**all** of: the 4-bit tail (B4), Inkling's own early-read guess, and expert
skipping, plus the 12 GB phones' memory. That is a speculative stack on a
port the size of a second runtime (a loop scheduler, three KV sets for the
loop layers, NVFP4 kernels). A smaller looped MoE, or one with fewer bytes per
expert, would change the arithmetic.
