# Predictions: what expert skipping costs Qwen4 in accuracy

Written on 2026-12-15, before any run of the simulation on the model. The
only runs so far are the local tests in
[`jobs/test_skipsim.py`](jobs/test_skipsim.py), with no model, and the
conversion of the model's experts (below).

## The question

Qwen4 expert skipping is in iOS Settings, off by default. On the iPhone 17,
`miss:0.10` gave **+21.5% tok/s short and +14.1% medium**
(`results/benchmark-results-2026-12-14-ios-qwen4-expert-skip/`). It changes
the output, and nothing has graded what that costs. This run grades it as
Gemma's was graded (`results/validation-results-2026-11-11-skip-accuracy/`),
so the default can be decided with both sides known.

## The method

Gemma's simulation, adapted to Qwen4. [`jobs/skipsim.py`](jobs/skipsim.py)
reproduces, per question, what the app at `c3d24df` does in decode:

- **The expert cache:** 25 slots per layer, as the app gives the iPhone 17
  (16 affine-sized slots hold 25 IQ ones). LFU with count aging (×0.97 per
  plan, +1 per planned expert), evicting empty slots first, then the lowest
  count, then the oldest last use. Every question starts from an empty cache.
- **Prefill:** each layer's distinct experts in ID order, in tiles of 8, each
  tile avoiding the previous tile's slots. Nothing is skipped in prefill.
- **The early read:** two per layer. At layer L, the bundled fitted guess
  (`qwen4-35b-a3b.bin`, SHA-256 `86b5de62…`) scores layer L+1's experts from
  L's gate input. The two best that L+1's cache lacks are pending, and a
  pending expert is not a foreground miss.
- **The skip rule** of `ExpertSkipPolicy`, kind `miss`, as
  `Qwen4ForwardRunner.applySkip` applies it: an expert of rank 2 or later with
  p < t that is neither resident nor pending is dropped; its place goes to a
  resident expert at weight 0; the kept weights are renormalized.

**The model.** The app runs ISTA-DASLab's GSQ-RCO IQ3_XXS routed experts
(2- and 3-bit types, mixed per layer) and 8-bit resident weights.
[`jobs/convert_app_experts.py`](jobs/convert_app_experts.py) writes the
official BF16 checkpoint (`Qwen/Qwen4-35B-A3B@849378c8`, text model only) with
every layer's experts replaced by the app's, dequantized with gguf-py's
reference code. Each layer is checked against the BF16 original: layer 0's
cosine similarity was 0.910 / 0.911 / 0.987 for gate / up / down, where a
wrong layout gives about 0. The resident weights stay BF16, so routing here
differs from the phone's by the 8-bit rounding of the router and the rest, not
only by arithmetic as it did for Gemma.

**The benchmark,** as Gemma's: MMLU-Pro 5-shot chain of thought, the first 143
of each of the 14 subjects (2,002 questions); GSM8K `gsm8k_cot_llama`, 8-shot,
all 1,319, up to 1,024 new tokens; lm-evaluation-harness 0.4.13, chat template
on, thinking off as in the app, greedy; HF transformers with Qwen4 support, one
H100 94 GB per arm. Every arm runs the same batches in the same order (sorted
by Gemma's reply length per question, the only one known in advance), and
every question is logged with its own simulated counters.

## The arms

| Arm | Threshold | Slots |
| --- | --- | --- |
| `off` | none | 25 |
| `0.08` | `miss:0.08` | 25 |
| `0.10` | `miss:0.10` (the setting the phone A/B measured) | 25 |

## Before the arms: the simulation against the phone

[`jobs/teacher.py`](jobs/teacher.py) teacher-forces the iPhone 17's four
distinct replies from the skip A/B (short and medium, off and 0.10) and
compares the counters with the phone's footers.

| Quantity | Predicted |
| --- | --- |
| Prompt tokens | equal to the phone's 74 / 438 |
| Prefill reads | within ±3% of the phone's 4,602 / 6,924 |
| Decode hit rate | within ±2 points of the phone's 71.9 / 80.6 (short off / 0.10), 70.0 / 77.8 (medium) |
| Early reads used per token | within ±3 of the phone's 42.1 / 41.6, 45.6 / 45.5 |
| Early reads issued per token | exactly 78 |
| Dropped per layer, at 0.10 | within ±15% of the phone's 0.688 / 0.705 |
| Teacher-forced top-1 agreement with the phone's tokens | 85–97%. The phone's resident weights are 8-bit and its arithmetic FP16. |

The tolerances are wider than Gemma's (±1.5 points, ±2%) because the
resident weights differ from the phone's here.

**Gate:** if hit rate is off by more than 4 points in any case, or dropped per
layer by more than 30%, the simulation is not the app. Then I fix it before
any arm runs, and record the miss here. A self-check must also pass: with
skipping off, the simulated generate gives plain HF generate's tokens on 4 of
4 rows.

## The accuracy predictions

The anchor is Gemma's measurement of the same rule: at 0.10, −0.25 MMLU-Pro
points and −0.45 GSM8K, neither significant; at 0.08, −0.55 and −1.06. On the
phone, Qwen4 at 0.10 drops 0.69–0.71 experts per layer, 5.7–5.8% of the
router's weight, against Gemma's 0.88–0.97 and 6.2–6.9% in the simulation. So
by weight dropped, Qwen4 at 0.10 sits near Gemma at 0.10. Two things could make
it cost more: Qwen4's experts are already at 2–3 bits, and each expert is a
smaller share of the layer (8 of 256, intermediate 512). I have no measurement
that sizes either, so they widen the ranges rather than move the centres.

| Quantity | Predicted |
| --- | --- |
| `off`, MMLU-Pro | 66–80% |
| `off`, GSM8K | 88–96% |
| `0.08` − `off`, MMLU-Pro | **−0.4 points (−2.0 to +1.2)** |
| `0.10` − `off`, MMLU-Pro | **−0.6 points (−2.2 to +1.0)** |
| `0.08` − `off`, GSM8K | **−0.4 points (−1.6 to +0.8)** |
| `0.10` − `off`, GSM8K | **−0.6 points (−1.8 to +0.6)** |
| Replies with no extracted answer | within 1.3× of `off`, per task and arm |

## Controls

| Quantity | Predicted |
| --- | --- |
| Prompts per question across arms | byte-identical |
| Early reads issued per decode forward | exactly 78 |
| `off`'s dropped experts | exactly 0 |
| `off`, decode hit rate | 66–76% |
| Dropped per layer, `0.08` | 0.45–0.70 |
| Dropped per layer, `0.10` | 0.60–0.90 |

## What would falsify it

- **The gate fails:** the simulation is not the app, and no arm runs until it
  is fixed.
- **Either threshold costs more than 2.2 MMLU-Pro points or 1.8 GSM8K points,
  with p < 0.05:** skipping costs Qwen4 more than Gemma, which my
  weight-dropped argument says it should not.
- **0.10 costs less than 0.08 by more than the noise,** or either gains
  significantly: something other than the dropped experts is moving the
  scores.

## The decision this feeds

Skipping stays off for Qwen4 until the user decides. If both costs are within
noise, the case for 0.10 is the phone's +14 to +22% tok/s.
