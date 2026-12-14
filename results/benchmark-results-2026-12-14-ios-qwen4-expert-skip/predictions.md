# Predictions: Qwen4 expert skipping at `miss:0.10`, speed on the iPhone 17

Written 2026-12-14, before any full-length run of skipping on Qwen4. The only
earlier run is a 32-token check (`…-12-14-ios-qwen4-fitted-guess/check/check-skip010.log`),
which is too short to be a speed figure. The quality side is measured
separately, on the cluster; this A/B prices the speed only.

## What changes

Decode's `ExpertSkipPolicy` at `miss:0.10`, the threshold Gemma ships on iOS
(`Qwen4ForwardRunner.applySkip`). In each decode layer it drops a routed expert
of rank 2 or later that weighs under 0.10 and would be a foreground read (a miss
the early read did not cover). A resident expert takes its place at weight 0, so
the GPU still runs eight experts. Prefill is unaffected. **The output changes.**

Everything else is today's default in both arms (`c3d24df`): ISTA IQ3_XXS
experts, 25 slots, 2 early reads per layer with the shipped fitted guess,
keep-alive on.

## Runs

Same binary for both arms. [`run-ab.sh`](run-ab.sh): short then medium, O S S O
each, 5-minute cooldowns, `--slots 25`. O is off, S is
`--qwen4-expert-skip miss:0.10`. Battery and charging state recorded; thermal
state at every sample.

## The baseline

The F arm of `…-12-14-ios-qwen4-fitted-guess/` is today's default, and the O
runs here re-measure it:

| | short | medium |
| --- | --- | --- |
| tok/s | 8.282 (F1, F3) | 7.979 |
| `io`, ms/token | 43.8 | 46.9 |
| `cb1-wait`, ms/token | 55.1 | 56.2 |
| MiB/token | 139.98 | 143.06 |
| hit rate | 71.91% | 70.01% |
| storage busy | 0.852 | 0.854 |

Per token, short: about 118 decode reads of 1.19 MiB, 78 of them early, so
about 40 foreground reads, 1.0 per layer.

## Predictions

1. **Dropped per layer 0.65–0.95**, dropped mass per layer 0.05–0.085. The check
   run dropped 1.08 per layer, but with the plain guess, which left about 1.3
   foreground reads per layer against the fitted guess's 1.0. Qwen4 spreads its
   weight over 8 of 256 experts (mean 0.125), so most foreground misses weigh
   under 0.10.
2. **Bytes/token −20 to −32%**, point −26%. Early reads stay at 78 per token,
   so all of the cut comes from the ~40 foreground reads, of which 65–85% go.
3. **`io` −15 to −28 ms/token**: `io` waits for foreground reads, and most of
   them go.
4. **tok/s +15 to +32%**, point +23%, both cases. Storage was 85% busy, so time
   follows the reads saved; the GPU's own time (`cb1-wait` about 55 ms) sets a
   floor that keeps the gain below the bytes' share.
5. **`cb1-wait` unchanged, ±3 ms**: the GPU still runs eight experts a layer.
6. **Hit rate rises to 76–83%**: a dropped miss is replaced by a resident
   expert, which counts as a hit. The check run read 76.6% against 69.1%.
7. **Storage busy falls to 0.70–0.84**: fewer reads, and the early reads alone
   do not fill the idle time.

**Controls, which must not move:** prefill bytes identical (5,200.8 and
7,852.8 MiB), because skipping is decode-only; early reads issued per token 78
± 0.5; text identical between runs of the same arm and case. The text differs
between arms, as intended, and so may the number of tokens generated.

## Mechanism

Storage is the busiest resource in decode, and a foreground read is one the
token waits for. Skipping removes the foreground reads of experts the router
weighs lightly. On Gemma, `miss:0.08` gave +18 to +33% tok/s on this phone
(`…-11-08-ios-expert-skip/`). Qwen4 has a better guess now, which leaves fewer
foreground reads to remove, but a flatter routing, which makes more of them
light enough to drop.

## What would falsify it

- tok/s rises by less than 8% in either case: skipping does not pay on Qwen4,
  and the quality spend is not worth measuring further.
- Bytes/token falls by less than 12%: the policy is not seeing Qwen4's
  foreground reads.
- Prefill bytes change, or early reads per token change by more than 1: a bug.
