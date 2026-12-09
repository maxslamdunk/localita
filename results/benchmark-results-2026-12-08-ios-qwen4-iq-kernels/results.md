# Results: GGUF codebook expert kernels for Qwen4 decode, iPhone 17

Scores [`predictions.md`](predictions.md), written and committed (`96f5e46`)
before this run.

## The run

- **Commit:** `96f5e46`. Debug test bundle, random weights.
- **Device:** iPhone 17 (A19, Apple10), 8 GB, iOS 26.6.
- **Command:**
  ```bash
  TEST_RUNNER_QWEN4_KERNEL_BENCH=1 xcodebuild test -project iOS/TurboFieldfareiOS.xcodeproj \
    -scheme TurboFieldfareiOS -destination 'id=<udid>' \
    -only-testing:TurboFieldfareiOSTests/Qwen4IQKernelBench
  ```
- **Output:** [`phone1.txt`](phone1.txt), taken 2026-12-09.
- **Conditions:** one run. Thermal state and battery were not recorded,
  because the test bundle does not log them. The affine pass agreed within
  1.7% from first to last, so the run did not drift.

## Numbers

Median µs per layer, 8 experts. GB/s is for both phases.

| kernel | phase 1 | phase 2 | both | GB/s |
| --- | --- | --- | --- | --- |
| affine 4/4/5 (today), first / last | 157 / 154 | 93 / 93 | **247 / 251** | 61.7 / 60.6 |
| IQ3_S `const-p1-r8` | 119 | 75 | 194 | 55.8 |
| IQ3_S `tg-p1-r8-isign` | 125 | 73 | 198 | 54.7 |
| IQ3_S `v2-const-isign` | 122 | 75 | 196 | 55.0 |
| IQ3_S `v2-tg-isign` | 119 | 72 | **192** | 56.4 |
| IQ3_S `v2-fake-isign` (no lookup) | 120 | 63 | 183 | 59.2 |
| IQ2_XXS `const-p1-r8` | 88 | 60 | **148** | 43.7 |
| IQ2_XXS `tg-p1-r8-isign` | 105 | 62 | 168 | 38.7 |
| IQ2_XXS `v2-const-isign` | 99 | 62 | 162 | 40.0 |
| IQ2_XXS `v2-tg-isign` | 100 | 62 | 162 | 40.0 |
| IQ2_XXS `v2-fake-isign` (no lookup) | 95 | 57 | 152 | 42.7 |

`checkAgainstCPU` passed on the phone for every real variant. The worst
relative error was 2e-7, as on the M1.

## Scoring

| # | Prediction | Measured | Verdict |
| --- | --- | --- | --- |
| 1 | Affine `both` 230–260 µs; first and last within 10% | 247 / 251 µs, 1.7% apart | **Hit.** |
| 2 | IQ3_S best `both` 200–330 µs; under 50 GB/s, bound by arithmetic | 192 µs at 56.4 GB/s; phase 1 at 60.7 GB/s | **Miss.** Faster than the range, and at the roofline. |
| 3 | IQ2_XXS best `both` 170–280 µs; not faster in proportion to its bytes | 148 µs at 43.7 GB/s; 0.77× IQ3_S's time for 0.60× its bytes | **Miss** on the range; **hit** on proportion. |
| 4 | IQ3_S phase 1: `v2-tg-isign` ≤ `tg-p1-r8-isign` < `const-p1-r8` | 118.9 / 124.7 / 118.6 µs | **Miss.** The first version ties the best. |
| 5 | CPU check passes; affine drift under 10% | both held | **Hit.** |
| gate | IQ3_S `both` at most 2× affine (~490 µs) | 192 µs, **0.77×** affine | **Passed.** |
| falsifier | IQ3_S under 180 µs or above 55 GB/s falsifies prediction 2's mechanism | 56.4 GB/s | **Triggered.** |

**What was wrong:** the M1 was a poor proxy. On the A19 the IQ3_S kernels
are bound by bandwidth, as the affine kernels are:

- IQ3_S phase 1 reads at 59–61 GB/s in every variant. The variants differ
  by only 5%, against 1.6× apart on the M1. The phone has arithmetic to
  spare at this ratio of ops to bytes; the M1 does not.
- IQ2_XXS, at 60% of IQ3_S's bytes, is the case that shows arithmetic on the
  phone: 38–44 GB/s. Even so, it is 0.6× today's routed time.
- The lookups are cheap on the phone. Against the matching `v2` variant,
  the no-lookup bound saves 9–10 µs per layer, most of it in phase 2.

## What it means for the plan

- **Step 1 passes.** Routed GPU time for an all-IQ3_S layer goes down, not
  up: 192 against 247–251 µs, so −55 to −59 µs per layer.
  - Over 40 layers that is about **−2.2 ms per token**. That is a small
    gain beside the read saving, and it is no longer a cost.
  - The speed estimate (+35–55% tok/s for IQ3_XXS) does not need a GPU term
    against it.
- **Kernel design for step 4:**
  - Integer signs, which cost nothing on the phone and won 31% on the M1.
  - The lane-per-sub-block phase 1 (`v2`), which matches the best phone
    time and has the smaller register set.
  - Codebooks in `constant` memory. Staging in threadgroup memory gained
    3 µs on the phone in IQ3_S phase 2 and nothing in phase 1.
  - IQ2_XXS's fastest variant was the first version (`const-p1-r8`, 148 µs).
    For the 2-bit family it is worth keeping either phase 1 mapping as a
    function-constant choice and picking per type on the phone.
- **Not measured here:** IQ3_XXS, IQ2_XS, IQ2_S and IQ1_M. The IQ3_XXS build
  also uses them, in its smaller layers. They share IQ2_XXS's structure
  (a grid lookup plus packed signs and scales) except IQ1_M, which adds a
  delta per group. Each one gets a kernel test against the CPU reference in
  step 4, and its own phone timing beside these.
- **Not run:** the M1 numbers and these are kernel timings on random
  weights. They are not tok/s, and the phone A/B in step 6 decides the
  change.
