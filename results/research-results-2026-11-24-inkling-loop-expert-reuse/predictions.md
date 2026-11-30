# Inkling 2 Mini: do the three loop passes reuse their experts? Plan and predictions

Written 2026-11-24, before any trace is recorded. Nothing here has run.

## Why

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(Apache-2.0, 2026-11-20) has the same shape as Gemma 4 26B-A4B: 26.4 B total
parameters and 8 of 128 routed experts per layer. Its routed experts were
trained natively in 4-bit (NVFP4), so serving them in 4-bit costs no
quantization loss. Our default 4-bit Gemma build costs −3.75 MMLU-Pro points
against BF16 ([QAT study](../validation-results-2026-11-08-qat-bf16-quality/results.md)).

It differs from Gemma in one way that matters for expert streaming. Its 24
stored layers run as 48: layers 6–17 run three times with the same weights,
router included. Each token therefore makes 384 expert accesses, against
Gemma's 240. Whether that is 1.6× the reads or close to 1× depends on one thing
nobody has published: whether a token picks the same experts on passes 2 and 3
that it picked on pass 1. If it does, those accesses hit the slots that pass 1
just filled.

This run measures that, and projects the phone's expert reads from it, before
anyone spends days on a port.

## Facts from the published config (2026-11-24)

- 24 layers, hidden 2304, 128 routed experts, top-8, no shared expert, expert
  FFN width 1152. Loop: `core_start 6`, `core_end 18`, `num_passes 3`. Passes
  restart from the prelude's output plus a gated message from the previous
  pass (transformers `modeling_inkling2_loop.py`). Each pass keeps its own KV.
- Experts in layers 0–19 are NVFP4, and in layers 20–23 MXFP8. The parameter
  counts match 24 × 128 × (3 × 2304 × 1152) exactly.
- Bytes per expert (arithmetic): NVFP4 is 7,962,624 × 0.5 + 7,962,624 / 16 =
  **4,478,976 B**, 1.33× Gemma's 3,358,720 B slot. MXFP8 is 7,962,624 +
  7,962,624 / 32 = **8,211,456 B**, 2.45×.
- Zero-hit ceiling (arithmetic): (6 + 36 + 2) × 8 × 4,478,976 + 4 × 8 ×
  8,211,456 = **1,839.4 MB/token**, against Gemma's 806.1 MB.

## What gets measured

**Stage 1, the trace (one H100 94 GB, GPU).** HF transformers at a pinned
`main` commit, which has `inkling2_loop`. The NVFP4/MXFP8 experts are
dequantized to BF16 (~53 GB, fits). The fallback, if transformers will not
load the modelopt checkpoint on Hopper, is our own dequant script, checked
tensor by tensor against the format's definition. A forward hook on each
`mlp.gate` (`Inkling2LoopTopKRouter`) records output index 2 (the top-8 IDs)
and index 1 (the weights). A per-module call counter tells passes 0/1/2 apart
on layers 6–17. Greedy decoding with the published chat template.

- The three `real-generation-v1` prompts, `--max-new 1024`, at the template's
  default reasoning effort and at its minimum, if the template exposes it.
  SHA-256 of each prompt checked against the protocol.
- A wider set of about 20 prompts: multi-turn chat, code, Russian, Chinese, a
  few MMLU-Pro and GSM8K items. This gives the spread, not the headline.
- Prefill routing for every prompt token, and decode routing for every
  generated token. Each trace is saved as `uint8` IDs plus `fp16` weights per
  token per layer application, tens of MB in all.
- Fidelity gate: 100 GSM8K questions, batched, through the same BF16 path.
  SGLang's cookbook reports 88.5% at 3 passes with its own harness, so the
  gate is loose: **≥ 80%**, plus readable text. Below that, the path is wrong
  and nothing downstream is scored.
- Determinism control: the `short` prompt run twice. The trace SHA-256 must be
  identical.

**Stage 2, the replay (Mac, CPU, no model).** The traces replay through
`ReferenceSim` from
[`skipsim.py`](../validation-results-2026-11-11-skip-accuracy/jobs/skipsim.py)
(LFU with ×0.97 aging, empty slots first, layer-at-a-time prefill in tiles
of 8). That simulator matched the phone's footers to 0.13 hit-rate points for
Gemma. There is no early read, because no fitted guess exists for Inkling, and
no skipping. That makes the comparison against the phone table in `AGENTS.md`
fair, since those rows were taken without either. Accesses replay in execution
order: 0–5, 6–17 three times, then 18–23. Each stored layer has one cache that
all three passes share.

Variants, all scored as miss bytes per decode token, with per-layer expert
sizes:

| Variant | Slots |
| --- | --- |
| A, naive port | 24 per layer |
| B, Gemma's 24-slot memory (2,418,278,400 B) | 19 per layer (MXFP8 tail as shipped) |
| B4, same memory, tail re-quantized to 4-bit | 22 per layer |
| C, same memory, slots allocated by marginal hits | Looped layers get more; greedy allocation from per-layer curves |
| D, Gemma's 32-slot memory (12 GB phones) | B and C scaled |
| E, a separate cache per pass | Same memory as C; prices the value of sharing |

Reported alongside:

- **Cross-pass reuse.** Per loop layer and token, r₂ = |S₂ ∩ S₁| / 8 and
  r₃ = |S₃ ∩ (S₁ ∪ S₂)| / 8, plain and router-weighted. The random baseline is
  r₂ = 0.0625 and r₃ ≤ 0.125.
- **Adjacent-token overlap** within each layer, |Sₜ ∩ Sₜ₋₁| / 8, as the
  locality the LFU cache already lives on.
- **Prefill reads per prompt.**
- **A projected `io` per token:** misses × the time per read at 1.65 GB/s.
  This is arithmetic, labelled as such, and not a tok/s claim.

## Predictions

1. **r₂, the mean over the 12 loop layers and all decode tokens: 0.35–0.70.**
   It is highest at layer 6 (0.6–0.9) and falls with depth. Mechanism: same
   router weights, and every pass starts from the same prelude output. Only
   the gated message and the attention-residual mix differ at layer 6, and the
   paths diverge with depth.
2. **r₃ against the union of passes 1 and 2: 0.45–0.80,** above r₂, because
   the union is larger and pass 3 should resemble pass 2.
3. **Variant A hit rate,** over all 48 accesses per token, on the three
   protocol prompts: **78–88%**. On the phone, Gemma's is 79.1 / 75.7 / 73.4%.
4. **Variant C miss bytes per token, as a ratio to Gemma's phone values**
   (160.71 / 187.08 / 204.59 MiB, short / medium / long): **1.2–1.8×**.
   Variant B is above C by 5–15%, and E is above C by 30% or more.
5. **Controls:** an identical trace SHA-256 on the repeated `short` run, and
   GSM8K at ≥ 80%.

What would falsify the mechanism: r₂ below 0.20, about 3× chance, at layer 6.
That would mean the passes route almost independently, despite the shared
weights and the shared starting state.

## Decision rule (fixed now)

On variant C, the best same-memory layout, against Gemma's phone value:

- **≤ 1.25×:** go on to sizing a port (kernels, format, Mac reference first),
  with its own prediction.
- **1.25–1.75×:** park it. Note what would close the gap (B4's re-quantized
  tail, skipping, an Inkling early-read guess) and stop.
- **> 1.75×:** drop the phone port. Record it in
  `docs/experiments/summaries/03-expert-cache-prediction-and-layout.md` and
  `docs/EXTERNAL_PRIOR_ART.md`.

## Out of scope

- **KV sharing across passes.** SGLang's `--inkling2-loop-share-cache` and
  llama.cpp's "share the loop slots" (#32704) change the output. The trace
  uses the released default, which keeps each pass's KV separate.
- **Quality of Inkling against Gemma** on our tasks.
- **GPU time per token on the A19.** 48 applications instead of 30 matter, but
  this run cannot see them.
- **Mac 8 GB feasibility.** The same byte ratio carries over; RAM is a
  separate question.

## Cost

- **Downloads, on the cluster only:** the checkpoint (20.2 GB, Hugging Face,
  `thinkingmachines/Inkling-2-Mini`) and transformers from source.
- **GPU:** an estimated 2–4 h on one H100. HF's MoE path is slow, so
  generation is batched.
- **My work:** about 1–2 h for the recorder, replay, allocation search and
  tests.
- **Elapsed:** half a day to a day.
