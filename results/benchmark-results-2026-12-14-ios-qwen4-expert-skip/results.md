# Qwen4 expert skipping at `miss:0.10` — speed on the iPhone 17

iPhone 17 (8 GB), iOS 26.6, Release build of `c3d24df` (the installed build;
`445e031` added only these predictions). Every other setting is Qwen4's
default: ISTA IQ3_XXS experts, 25 slots, 2 early reads per layer with the
shipped fitted guess, keep-alive on. Greedy. [`run-ab.sh`](run-ab.sh), O S S O
per case, 5-minute cooldowns, 2026-12-14 20:56–21:44 UTC. Battery 100%, on the
charger (`full`) throughout; thermal `nominal` at every sample of every run.
Logs in `ab/`. [`predictions.md`](predictions.md) was committed first
(`445e031`).

- **O:** skipping off, today's default.
- **S:** `--qwen4-expert-skip miss:0.10`.

This prices the speed only. **Skipping changes the output**; its quality cost
is measured separately.

## Runs

`io` and `cb1-wait` are run totals over tokens generated.

| Run | Tokens | tok/s | `io`, ms | `cb1-wait`, ms | MiB/token | Hit rate | Precision | Storage reads | Busy | Mean read, ms | Dropped/layer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short O1 | 559 | 8.000 | 46.0 | 55.0 | 139.98 | 71.91% | 0.538 | 70,376 | 0.851 | 1.264 | — |
| short S1 | 582 | 10.067 | 22.2 | 54.2 | 111.15 | 80.62% | 0.532 | 57,323 | 0.826 | 0.977 | 0.688 |
| short S2 | 582 | 9.456 | 25.1 | 54.4 | 111.15 | 80.62% | 0.532 | 57,323 | 0.826 | 1.053 | 0.688 |
| short O2 | 559 | 8.067 | 46.1 | 54.9 | 139.98 | 71.91% | 0.538 | 70,376 | 0.851 | 1.279 | — |
| medium O1 | 678 | 8.312 | 44.1 | 56.1 | 143.06 | 70.01% | 0.584 | 87,051 | 0.853 | 1.181 | — |
| medium S1 | 706 | 9.797 | 25.9 | 55.3 | 117.17 | 77.82% | 0.582 | 73,123 | 0.834 | 1.010 | 0.705 |
| medium S2 | 706 | 8.990 | 30.1 | 55.7 | 117.17 | 77.82% | 0.582 | 73,123 | 0.833 | 1.117 | 0.705 |
| medium O2 | 678 | 8.159 | 45.4 | 55.9 | 143.06 | 70.01% | 0.584 | 87,051 | 0.853 | 1.212 | — |

Dropped mass per layer: 0.0566 short, 0.0578 medium. No stand-in was ever
missing (`substituted/layer 0.000`).

**Controls, all held:** prefill bytes identical between arms (5,200.8 and
7,852.8 MiB); early reads 78.0 per token in every run; text identical between
runs of the same arm and case (O: `8acf334e…` short, `b71e733e…` medium, the
same as the fitted-guess A/B; S: `2987d8a6…`, `c59a6ffc…`). The S replies differ
from O's, as intended, and are 4% longer. Both read as coherent, complete
answers to the prompt; that is a reading, not a quality measurement.

Means per arm:

| Case | O tok/s | S tok/s | S against O | `io` O → S | `cb1-wait` O → S | MiB/token | Hit rate | Mean read, ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | 8.034 | 9.761 | **+21.5%** | 46.1 → 23.7 | 54.9 → 54.3 | **−20.6%** | 71.9 → 80.6% | 1.272 → 1.015 |
| medium | 8.236 | 9.393 | **+14.1%** | 44.7 → 28.0 | 56.0 → 55.5 | **−18.1%** | 70.0 → 77.8% | 1.196 → 1.063 |

S2 was slower than S1 in both cases (−6.1% short, −8.2% medium), with longer
mean reads (1.053 against 0.977 ms, 1.117 against 1.010) at identical reads
and thermal state. The O pairs were within 0.8% and 1.9% of each other.

## Scoring

| # | Prediction | Measured | Verdict |
| --- | --- | --- | --- |
| 1 | Dropped/layer 0.65–0.95; mass/layer 0.05–0.085 | 0.688, 0.705; 0.0566, 0.0578 | **Hit**, low in both ranges |
| 2 | Bytes/token −20 to −32%, point −26% | −20.6%, −18.1% | short **hit** at the edge; medium **missed**, by 1.9 points too little |
| 3 | `io` −15 to −28 ms/token | −22.4, −16.7 | **Hit** |
| 4 | tok/s +15 to +32%, point +23% | +21.5%, +14.1% | short **hit**; medium **missed**, by 0.9 points too little |
| 5 | `cb1-wait` ±3 ms | −0.6, −0.5 | **Hit** |
| 6 | Hit rate 76–83% | 80.6%, 77.8% | **Hit** |
| 7 | Storage busy 0.70–0.84 | 0.826, 0.833 | **Hit**, at the top of the range |
| controls | prefill bytes, early reads per token, text within an arm | all held | **Held** |

No falsifier fired: tok/s rose by more than 8% and bytes/token fell by more
than 12% in both cases.

## What it means

- **Skipping pays on Qwen4, a little less than on Gemma.** +21.5% short and
  +14.1% medium, against Gemma's +18 to +33% at `miss:0.08`
  (`…-11-08-ios-expert-skip/`).
- **The predictions overestimated the bytes.** They counted about 40
  foreground reads per token; the footers say about 48 (1.2 per layer), and
  skipping dropped 0.69–0.71 of them per layer, so 57–59% of foreground reads
  went, against the 65–85% assumed. Qwen4's fitted guess already covers the
  experts the router weighs most, so fewer of the remaining misses weigh
  under 0.10 than the check run suggested.
- **Reads also got faster.** Mean read time fell 11–20%: fewer reads queue
  behind each other. That is why `io` fell by 37–49% when the bytes fell by
  only 18–21%.
- **Storage stays the bottleneck.** It was busy 83% of decode in the S runs.
  The GPU side did not move.

## Decision

Not yet: the quality cost is measured next, on the cluster, by simulating the
app's cache around the HF model and grading MMLU-Pro and GSM8K, as Gemma's
was (`…-11-11-skip-accuracy/`). Skipping stays off for Qwen4 until the user
decides with both sides known.
