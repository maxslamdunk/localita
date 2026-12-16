# Results: what expert skipping costs Qwen4 in accuracy

Scored against [predictions.md](predictions.md), which was written and committed
(`d8b3a77`) before any run on the model. Each arm ran on one H100 94 GB
(driver 620.70.06) on 2026-12-15. The jobs were:

- 30631458: `off`, 2 h 11 min;
- 30631459: `0.08`, 2 h 16 min;
- 30631460: `0.10`, 2 h 14 min.

The scripts are in [`jobs/`](jobs/). The scorer is [`jobs/score.py`](jobs/score.py),
Gemma's scorer unchanged, and its full output is in
[score-output.txt](score-output.txt). Each question's grade and simulated
counters, per arm, are in [per-question.tsv](per-question.tsv). The rest:

- lm-eval's score files and the cache totals: [`scores/`](scores/);
- the job logs, including every smoke and profiling job: [`logs/`](logs/);
- the gate's output: [`smoke/`](smoke/).

The per-reply sample files (16–17 MB each) are not in the repository.

## In short

- **`0.08`: no cost this run can see.**
  - MMLU-Pro −0.45 points (−1.67 to +0.77, p 0.52).
  - GSM8K +0.23 (−0.70 to +1.16, p 0.75).
- **`0.10`: −1.50 MMLU-Pro points (−2.81 to −0.19), p 0.030.** This is the
  one significant difference in the run, and the setting the phone A/B
  measured.
  - It sits inside the predicted range (−2.2 to +1.0). The falsifier, more
    than 2.2 points with p < 0.05, did not trigger.
  - GSM8K −0.45 (−1.55 to +0.64, p 0.50) by strict match. By value it is
    +0.45: the strict-match losses are partly answers like "16.00". Answers
    written with a decimal point went from 29 at `off` to 47.
- **Against Gemma's run of the same rule** (`…-11-11-skip-accuracy/`):
  - `0.10` on MMLU-Pro costs Qwen4 more, −1.50 against Gemma's −0.25. The
    intervals overlap.
  - `0.08` costs about the same: −0.45 against −0.55.
- **`0.08` and `0.10` differ more for Qwen4 than for Gemma.**
  - `0.08` drops 0.23–0.28 experts per layer and `0.10` drops 0.85–0.89,
    about 3.2 times as many. Gemma's ratio was 1.7.
  - The experts `0.10` drops average a weight of 0.083–0.085, so most of
    Qwen4's droppable experts weigh between 0.08 and 0.10.
  - So `0.08` removes 11–15% of foreground reads, where `0.10` removes
    41–46%. That 41–46% bought the phone's +14 to +22% tok/s.
- **The simulation is the app.** On the phone's four replies it matched
  hit rate to 0.14 points and dropped per layer to 0.5%.

Two predictions missed outright:

- `0.08`'s dropped per layer, 0.23–0.28, below 0.45–0.70;
- `0.10`'s MMLU-Pro no-answer count, 17 against `off`'s 12. That is
  1.42×, over the 1.3× allowed.

`off`'s GSM8K hit rate, 64.4%, also fell below its range of 66–76% (a control).

## The gate: the simulation against the phone

Before any arm ran, [`jobs/teacher.py`](jobs/teacher.py) teacher-forced the
iPhone 17's four replies from the 2026-12-14 skip A/B through the simulation.
That was job 30629597, with its output in [smoke/teacher.json](smoke/teacher.json).

| Case | Arm | Hit rate, phone / sim | Dropped per layer, phone / sim | Early reads used per token, phone / sim | Prefill reads, phone / sim | Top-1 agreement |
| --- | --- | --- | --- | --- | --- | --- |
| short | off | 71.9 / 72.0 | — | 42.06 / 41.91 | 4,602 / 4,594 | 91.6% |
| short | 0.10 | 80.6 / 80.7 | 0.688 / 0.686 | 41.58 / 41.41 | 4,602 / 4,594 | 91.9% |
| medium | off | 70.0 / 70.1 | — | 45.65 / 45.37 | 6,924 / 6,950 | 96.3% |
| medium | 0.10 | 77.8 / 77.8 | 0.705 / 0.702 | 45.47 / 45.43 | 6,924 / 6,950 | 96.0% |

| Prediction | Measured | |
| --- | --- | --- |
| Prompt tokens equal to 74 / 438 | equal | held |
| Prefill reads within ±3% | −0.17% / +0.38% | held |
| Hit rate within ±2 points | within 0.14 | held |
| Early reads used within ±3 per token | within 0.28 | held |
| Early reads issued exactly 78 per token | the teacher does not print it; 78.000 in every arm | held |
| Dropped per layer at 0.10 within ±15% | −0.3% / −0.4% | held |
| Top-1 agreement 85–97% | 91.6–96.3% | held |
| Self-check: simulated generate equals plain HF generate, skipping off | 4 of 4 rows identical | held |

The gate, 4 points of hit rate or 30% of drops, was nowhere near.

## Scores

The questions were the same in every arm, and all 2,002 MMLU-Pro and 1,319
GSM8K prompts were byte-identical across the arms (lm-eval's `prompt_hash`).
MMLU-Pro is scored by `custom-extract`, GSM8K by `strict-match`. "No answer"
counts replies the harness could not extract an answer from.

| | MMLU-Pro (2,002) | no answer | mean reply, tokens | GSM8K (1,319) | no answer | mean reply, tokens |
| --- | --- | --- | --- | --- | --- | --- |
| `off` | **78.37%** | 12 | 161 | **93.40%** | 0 | 107 |
| `0.08` | **77.92%** | 7 | 160 | **93.63%** | 2 | 110 |
| `0.10` | **76.87%** | 17 | 171 | **92.95%** | 1 | 112 |

Gemma's `off` scored 77.47% and 94.31% on the same questions, with replies
about four times as long (653 and 256 tokens).

## Paired differences

Differences are in points of accuracy, with 95% intervals from the
per-question differences and exact McNemar tests. "Gained / lost" counts
questions right in one arm only.

| Task | Comparison | Difference | 95% interval | Gained / lost | p |
| --- | --- | --- | --- | --- | --- |
| MMLU-Pro | `0.08` − `off` | **−0.45** | −1.67 to +0.77 | 73 / 82 | 0.521 |
| MMLU-Pro | `0.10` − `off` | **−1.50** | −2.81 to −0.19 | 75 / 105 | 0.030 |
| MMLU-Pro | `0.10` − `0.08` | −1.05 | −2.41 to +0.31 | 86 / 107 | 0.150 |
| GSM8K | `0.08` − `off` | **+0.23** | −0.70 to +1.16 | 21 / 18 | 0.749 |
| GSM8K | `0.10` − `off` | **−0.45** | −1.55 to +0.64 | 24 / 30 | 0.497 |
| GSM8K | `0.10` − `0.08` | −0.68 | −1.78 to +0.42 | 23 / 32 | 0.281 |

7.7–9.6% of MMLU-Pro questions were discordant between two arms, against
Gemma's 6.5–7.2%. So the intervals are a little wider than Gemma's, ±1.2 to
±1.4 points.

## The predictions, scored

| Quantity | Predicted | Measured | |
| --- | --- | --- | --- |
| `off`, MMLU-Pro | 66–80% | 78.37% | held |
| `off`, GSM8K | 88–96% | 93.40% | held |
| `0.08` − `off`, MMLU-Pro | −0.4 (−2.0 to +1.2) | −0.45 | held |
| `0.10` − `off`, MMLU-Pro | −0.6 (−2.2 to +1.0) | −1.50 (p 0.030) | range held; 2.5× the point estimate, and significant |
| `0.08` − `off`, GSM8K | −0.4 (−1.6 to +0.8) | +0.23 | held |
| `0.10` − `off`, GSM8K | −0.6 (−1.8 to +0.6) | −0.45 | held |
| No extracted answer, within 1.3× of `off` | | MMLU-Pro 0.58× / 1.42×; GSM8K 2 and 1 against 0 | **miss** at `0.10` on MMLU-Pro (17 against 12). GSM8K has no ratio: `off` had none |

**`0.10` on MMLU-Pro.** I centred both thresholds near Gemma's costs, because
at 0.10 on the phone Qwen4 dropped about the router weight Gemma did. On these
questions, though, `0.10` dropped 0.89 experts per layer, not the phone
prompts' 0.69–0.71. That is 7.4% of the router's weight. The cost came out
2.5 times the point estimate. I named two reasons it might cost more than
Gemma's: Qwen4's experts are already at 2–3 bits, and each one is a smaller
share of its layer. This run cannot tell them apart, or tell either from
chance at p 0.03 and one comparison of six.

### Controls

| Quantity | Predicted | Measured | |
| --- | --- | --- | --- |
| Prompts per question across arms | byte-identical | 0 differences | held |
| Early reads issued per decode forward | exactly 78 | 78.000 in every run | held |
| `off`'s dropped experts | exactly 0 | 0 | held |
| `off`, decode hit rate | 66–76% | 66.9% (MMLU-Pro) / 64.4% (GSM8K) | **miss** on GSM8K, by 1.6 points |
| Dropped per layer, `0.08` | 0.45–0.70 | 0.277 / 0.228 | **miss** |
| Dropped per layer, `0.10` | 0.60–0.90 | 0.891 / 0.845 | held, near the top |

**The `0.08` miss.** I set 0.08's range from Gemma's ratio, where 0.08
dropped 0.6 times what 0.10 did. For Qwen4 the ratio is 0.31 and 0.27.
Dropped weight divided by dropped count gives the mean weight of a dropped
expert: 0.068 at `0.08` and 0.083–0.085 at `0.10`. Most experts Qwen4's rule
can drop weigh between 0.08 and 0.10. A top-8 softmax averages 0.125 per
expert, so this band is just below the mean.

**The `off` hit-rate miss.** GSM8K's prompts are 8-shot and long, and its
replies short (107 tokens). The cache spends more of each question warming
up than in the phone's replies, which run 560–700 tokens.

The simulated cache per decode forward:

| Task | Arm | Hit rate | Foreground reads / token | Early reads used / token | Dropped / layer | Dropped weight / layer |
| --- | --- | --- | --- | --- | --- | --- |
| MMLU-Pro | `off` | 66.9% | 64.93 | 40.97 | 0 | 0 |
| MMLU-Pro | `0.08` | 69.9% | 55.15 (−15.1%) | 41.31 | 0.277 | 0.0187 |
| MMLU-Pro | `0.10` | 75.9% | 35.13 (−45.9%) | 41.93 | 0.891 | 0.0742 |
| GSM8K | `off` | 64.4% | 69.83 | 44.04 | 0 | 0 |
| GSM8K | `0.08` | 66.7% | 62.23 (−10.9%) | 44.26 | 0.228 | 0.0156 |
| GSM8K | `0.10` | 73.1% | 41.56 (−40.5%) | 44.64 | 0.845 | 0.0715 |

Foreground reads are the misses the early read did not cover, which are what
`io` waits on. `0.08` removes about 30% of the foreground reads `0.10` removes.
Its speed on the phone is unmeasured. Scaled from `0.10`'s +14 to +22%, it
would be a few percent. That is arithmetic, not a measurement.

## Looked at after the scores

None of this was predicted, and it does not replace the scores.

**GSM8K by value.** `score.py` regrades the strict-match answer by numeric
value, as for Gemma:

| | `off` | `0.08` | `0.10` |
| --- | --- | --- | --- |
| GSM8K, by value | 94.92% | 95.38% | 95.38% |
| Answers written with a decimal point | 29 | 35 | 47 |

Both thresholds are then +0.45 against `off` (p 0.38 and 0.43). As with Gemma,
the strict-match differences on GSM8K are mostly in how the answer is
written.

**Where `0.10`'s MMLU-Pro loss falls.** By subject, against `off`:

- law −11, other −7, physics −7, computer science −4, biology −3;
- economics +3, philosophy +2, psychology +1, five subjects ±0.

Each subject has 143 questions, so no one of these is significant alone.
`0.08` also lost most in law (−6).

**How the replies changed:**

- Identical to `off`'s reply: MMLU-Pro 301 at `0.08` and 178 at `0.10`, of
  2,002; GSM8K 383 and 217, of 1,319.
- Replies hitting the 1,024-token cap: 21 at `off`, 16 at `0.08` and 26 at
  `0.10` (MMLU-Pro). They account for 5 of `0.10`'s 105 losses.
- `0.10`'s MMLU-Pro replies were 5.8% longer than `off`'s.
- Only 38 questions were lost at both thresholds, against 82 at `0.08` and
  105 at `0.10`. Which questions flip looks largely like a draw, as it did
  for Gemma.

## What would have falsified it

- **The gate:** not triggered (see above).
- **The size:** either threshold costing more than 2.2 MMLU-Pro points or
  1.8 GSM8K points with p < 0.05.
  - Not triggered. The worst was `0.10` on MMLU-Pro, −1.50 with p 0.030,
    which is significant but under 2.2.
  - Its interval reaches −2.81, so a cost past 2.2 is not ruled out.
- **The order:** `0.10` costing less than `0.08` by more than the noise, or
  either gaining significantly. Not triggered: `0.10` measured below `0.08`
  on both tasks, neither significantly.

## Changes from the method in the predictions

None was known when the predictions were written. Each is the same for
every arm.

- **No container.** The cluster could not start it, because user namespaces
  are not available there (smoke jobs 30601373 and 30601676). The jobs ran in a
  Python venv instead:
  - torch 2.11.0+cu128;
  - transformers 5.27.0.dev0 from source, for Qwen4;
  - lm-eval 0.4.13;
  - linear attention through the `kernels-community` hub kernels.
- **The n-gram embedding table stays in CPU RAM.** It is 38 GiB of BF16 and
  lives in layer 1. The model looks up its rows on the CPU and moves only
  those, so the arithmetic is unchanged. Everything else is on the GPU, and
  the load asserts it.
- **cuDNN attention is off.** It built a new plan at every context length,
  about 1.2 s per decode step. With it off, a step at batch 56 took 110 ms
  without the simulation and 185 ms with it (profile job 30629331). Attention
  goes through PyTorch's other SDPA kernels.
- **Prefill runs in groups of 8 rows,** whose caches are merged before
  decode. BF16 is not batch-invariant, so a row's logits differ by up to
  about 3 between a batch of 2 and a batch of 4. A near-tie can then flip a
  greedy token: in the self-check, prefilling in groups of 2 matched plain
  generate on 1 row of 4, and a single group on 4 of 4.

  Every arm runs the same batches in the same order, so the pairs stay
  fair. But part of what differs between two arms' replies would differ
  between two batchings of the same arm.

Eleven smoke jobs (30601373 to 30622847) failed or were cancelled before
30629597 passed. They found:

- the container failure;
- the n-gram table stored as 128 shards;
- decoder layers placed on the CPU by `device_map="auto"`;
- an out-of-memory error from accelerate moving the table to the GPU;
- a load that stalled copying the model from RAM to the GPU;
- cache merging that missed the linear-attention layers' dict-held states;
- a self-check that mistook batch-size noise for a merge error;
- GSM8K missing from the offline dataset cache;
- the cuDNN slowdown.

The logs are in [`logs/`](logs/).

## What it decides

**The user's decision, 2026-12-16: Qwen4 skipping stays off by default, and
both `0.08` and `0.10` stay in Settings as options.** `0.10` buys the speed at
a measured cost, so it is the user's choice rather than the default. `0.08`
costs nothing measurable and is kept, though by arithmetic it gains only about
+3 to +6% tok/s (unmeasured on the phone). No code changed. The run adds:

- **`0.08`: no accuracy cost the run can see,** and an MMLU-Pro interval
  that rules out more than 1.67 points. Its foreground reads drop only
  11–15%, and its phone speed is unmeasured.
- **`0.10`: a measured cost of 1.50 MMLU-Pro points (0.19 to 2.81), against
  +21.5% short and +14.1% medium tok/s on the iPhone 17.** GSM8K shows no
  cost beyond answer formatting.
- **Qwen4 and Gemma differ at `0.10`,** −1.50 against −0.25 MMLU-Pro points,
  though the intervals overlap. Gemma's numbers do not carry over to Qwen4.

## Limits

- **Simulated, not run on the phone.** The phone runs 8-bit resident weights
  in FP16. Here the resident weights are BF16, so routing differs from the
  phone's slightly, as top-1 agreement of 92–96% shows.
- **Greedy decoding.** With thinking off, the app samples at temperature 0.7
  (`Qwen4SamplingParameters.nonThinking`).
- **A fresh cache for every question.** The app's cache ages across a chat.
- **Thinking off,** as in the app's default.
- **One run per arm.** Batch-size noise (above) is part of every
  difference.
