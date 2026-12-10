# Results: quality of ISTA's IQ3_XXS experts next to the phone's (2026-12-10)

Scores `predictions.md`, which was committed first (`d7e362b`). One run, job 30481271, one H100, 2026-12-10. Logs and the result rows are in `raw/`, with host and path names redacted.

## The numbers

KL divergence against BF16 logits, 2048 context, 16 chunks, llama.cpp `845648f8` plus the earlier study's patches. Every non-expert tensor is Q8_0 in every row; only the routed experts of layers 0–39 change.

| Row | Mean KLD | Median KLD | Same top-1 | PPL (BF16 4.454) | Expert bytes |
| --- | --- | --- | --- | --- | --- |
| `base-Q8_0` | 0.1221 ± 0.0048 | 0.00226 | 92.43 ± 0.21% | 4.598 | n/a |
| `q8ctx-phone-mlx-exp` (today's experts) | **0.1674 ± 0.0061** | 0.00385 | 90.84 ± 0.23% | 4.709 | 21.47 GB in the GGUF, 18.13 GiB installed |
| `q8ctx-ista-IQ3_XXS-exp` | **0.3368 ± 0.0088** | 0.01308 | 86.01 ± 0.27% | 4.748 | 12.11 GB in the GGUF, 11.36 GiB installed |

- **The swap's cost: +0.169 mean KLD** (ISTA minus phone), top-1 agreement −4.8 points, PPL +0.8%.
- Over the Q8_0 base, today's experts add 0.045 mean KLD and ISTA's add 0.215, **4.7×** as much.
- ISTA's experts take **0.626×** the bytes of today's, for every read and every slot.

## Scoring

| Prediction | Predicted | Measured | |
| --- | --- | --- | --- |
| Base mean KLD | 0.122 ± 0.003 | 0.1221 | hit |
| Base median | 0.0023 ± 0.0002 | 0.00226 | hit |
| Base top-1 | 92.4 ± 0.3% | 92.43% | hit |
| Phone mean KLD | 0.15–0.20 (0.175) | 0.1674 | hit, 0.008 under the point |
| Phone median | 0.003–0.006 | 0.00385 | hit |
| Phone top-1 | 89.5–91.5% | 90.84% | hit |
| ISTA mean KLD | 0.32–0.345 (0.330) | 0.3368 | hit, 0.007 over the point |
| ISTA median | 0.012–0.016 | 0.01308 | hit |
| ISTA top-1 | 85–87.5% | 86.01% | hit |
| Gap, ISTA minus phone | +0.12 to +0.19 (+0.155) | +0.169 | hit |
| ISTA's added KLD over the base | 3–5× the phone's | 4.7× | hit |
| Pairing: ISTA's experts in Q8_0 context ≤ their all-theirs file (0.341) | ≤ 0.341 | 0.3368 | hit, as IQ3_S and IQ2_S did |
| Round trip: 0 differing values outside FP16-inexact groups; those under 0.01% | | 0 differing in all 54 sampled experts; 0 of 503,316,480 groups inexact | hit |
| Layout check: relative RMS 0.05–0.12 against BF16 | 0.05–0.12 | gate/up 0.086–0.100, **down 0.040–0.045** | **miss for down** |

The one miss is in a control. The range was sized for 4-bit rounding; the down projections are 5-bit, and one more bit about halves the error, which is what 0.04 against 0.09 shows. A layout error would put the figure near 1.4 (unrelated tensors), so the check still shows the tensors line up. It does not void the run: the falsifiers named the base row and the round trip, and both held.

No falsifier fired. The phone's experts are not much worse than the K-quants they were compared with (0.167, beside UD-Q4_K_XL's 0.166 for a file that quantizes everything). The pairing does not lose quality: ISTA's experts do not need ISTA's non-expert tensors, so the phone keeps its own resident weights.

## What this means for the plan

The trade is priced: **IQ3_XXS experts cost about 0.17 mean KLD (4.7× the added error of today's experts) and save 37.4% of expert bytes.** The speed side is still to be measured on the phone (`results/benchmark-results-2026-12-08-ios-qwen4-iq-kernels/predictions.md` estimated +35–55% tok/s). IQ3_XXS stays opt-in; the user picks the default once both sides are known. Mean KLD against BF16 is not task accuracy.

## Also produced by these jobs

- `iq-golden-blocks.json`: ggml's own dequantization of 288 real blocks, 48 per type. The Swift CPU reference matches all of them bit for bit (`GGUFIQReferenceTests`).
- The installed-form expert files for the phone, written by `gguf_experts_relayout.py` (job `jobs/relayout.job`): 40 layers, 11.36 GiB, layout in `raw/iq_layout.json`. Per layer, gate/up and down types:

| Gate/up | Down | Layers |
| --- | --- | --- |
| IQ3_S | IQ3_S | 17 |
| IQ2_S | IQ3_S | 5 |
| IQ2_XXS | IQ3_S | 4 |
| IQ2_S | IQ3_XXS | 2 |
| IQ3_XXS | IQ3_S | 2 |
| IQ2_XS | IQ3_S | 2 |
| IQ2_S | IQ2_S | 2 |
| IQ1_M, IQ2_XS, IQ2_XXS, IQ2_XS, IQ3_S, IQ3_XXS | IQ2_XXS, IQ2_S, IQ2_XS, IQ3_XXS, IQ2_S, IQ3_XXS | 1 each |

Strides run from 737,280 to 1,359,872 B; the sum over layers of one expert's stride is 47,628,288 B, against 76,021,760 B for today's.
