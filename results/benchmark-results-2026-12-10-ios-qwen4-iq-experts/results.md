# Results: Qwen4 decode with ISTA's IQ3_XXS routed experts, iPhone 17 (2026-12-11/13)

Scores `predictions.md`: first the probe (one run per arm), then the full protocol its addendum predicts.

## The protocol figure

A (affine, 16 slots) against C (ISTA's experts, 25 slots, the same slot memory), A C C A per case, 2026-12-12/13:

| Case | A, tok/s | C, tok/s | C against A's mean | Against each A |
| --- | --- | --- | --- | --- |
| short | 4.115, 3.933 (mean 4.024) | 6.830, 6.858 (mean 6.844) | **+70%** | +66%, +74% |
| medium | 3.814, 3.316 (mean 3.565) | 5.756, 5.947 (mean 5.852) | **+64%** | +53%, +76% |

Details and scoring are in [The full protocol](#the-full-protocol) below.

# The probe

**One run per arm.** Noise is about 8% run to run, so these figures alone are not a claim; the full protocol follows (C gained far more than the 15% that triggers it).

## Conditions

- iPhone 17, 8 GB, iOS 26.6, Release, every Qwen4 default (early read 2 per layer, keep-alive off, embedding by `pread`, chunk 1024).
- `short-explanation` (prompt SHA-256 `c57da267…`), greedy, max-new 1024.
- Arm A ran 2026-12-11 at `bbadfc5`, battery 100%/full. The check, B, C and A2 ran 2026-12-12 at `ec3ff3d`, battery 35% → 30%, charging, 5-minute cooldowns. Thermal `nominal` at every sample.
- The runtime difference between the two builds is the early-read fix below, which leaves the affine path unchanged: A2 repeats A's text, bytes and hit rate exactly.
- Logs: `probe/`. Script: `run-probe.sh`. Layer files: built from Hugging Face by `hf_experts_to_phone.py`, each checked against `iq_layout.json`'s SHA-256.

## A defect found first

The first two layer checks died at the first decode step: `EXC_BREAKPOINT` in `PreadExpertStreamer.adoptStagedExpert`, from `NextLayerExpertPrefetcher.adopt`. The early read's staging buffers were cut to layer 0's slot size, and the i-quant layers differ in stride (0.74–1.36 MB), so adopting into a layer of another size tripped the size precondition. Fixed in `ec3ff3d`: staging is sized for the largest stride. A layer whose slots match still takes it by swap; a smaller one has the finished read copied in from `waitForAdopted`, before the plan admits. Test: `largerStagingIsCopiedInNotSwapped`. Gemma and the affine experts always match and are unchanged.

## Correctness gate

`--qwen4-check qwen4-dumps-v1 --slots 16 --qwen4-iq-experts packed_experts_iq`, stamp 2026-12-12T203107Z:

| | Predicted | Measured | |
| --- | --- | --- | --- |
| Decode top-1 | 84–91/96 | **85/96** | ✓ |
| Prefill top-1 | 3–4 of 4 | 2 of 4 | ✗ |
| Router agreement | n/a | 0.876 | |
| Worst layer relative error | n/a | 0.78 (layer 23) | |

The decode figure, the gate that separates a defect from a quality price, lands in range. The prefill miss is one prompt below the range on four prompts; the top-1 of a single position flips easily at a 0.17 KLD gap and is not read as a defect. B's and C's text is fluent and answers the prompt (read by hand).

## Speed

Per token over each run's decode. `cb1-wait` and `io` are run totals divided by tokens generated.

| | A (affine, 16) | B (IQ, 16) | C (IQ, 25) | A2 (affine, 16) |
| --- | --- | --- | --- | --- |
| tok/s | 3.810 | **5.531** | **6.592** | 3.968 |
| Tokens, text | 524, `ad431fad…` | 559, `8acf334e…` | 559, `8acf334e…` | 524, `ad431fad…` |
| Bytes/token, MiB | 293.70 | 179.84 | 153.25 | 293.70 |
| Hit rate | 62.04% | 62.02% | 71.91% | 62.04% |
| `io`, ms/token | 122.4 | 71.1 | 50.9 | 115.0 |
| `cb1-wait`, ms/token | 114.7 | 91.7 | 82.2 | 112.4 |
| Early-read precision | n/a | 0.481 | 0.379 | 0.480 |
| Peak footprint, GB | 1.728 | 1.278 | 1.712 | 1.728 |
| Prefill, s / MiB | 10.63 / 8366.5 | 7.44 / 5200.8 | 5.17 / 5200.8 | 7.34 / 8366.5 |

A and A2 differ by 4.1%. Against their mean (3.889 tok/s), **B is +42% and C is +70%.**

## Scoring

| Prediction | Measured | |
| --- | --- | --- |
| A: 3.7–4.1 tok/s, 293.7 MiB, 62.04% | 3.810 and 3.968; exact bytes and hit rate | ✓ |
| B tok/s +12 to +25% | **+42%** (mean of A, A2) | ✗ high |
| C tok/s +18 to +35% | **+70%** | ✗ high |
| B bytes/token 170–195 | 179.84 (0.612×) | ✓ |
| C bytes/token 130–160 | 153.25 | ✓ |
| B hit rate 59–65% | 62.02% | ✓ |
| C hit rate 67–73% | 71.91% | ✓ |
| B `io` 75–95 ms | 71.1 | ✗ low (just) |
| C `io` 60–80 ms | 50.9 | ✗ low |
| `cb1-wait` within ±12 ms of A | B −21.9, C −31.3 against the A mean (113.6) | ✗ |
| B peak A − 0.40 to −0.50 GB | −0.450 | ✓ |
| C peak A ± 0.08 GB | −0.016 | ✓ |
| Prefill bytes 0.58–0.68× A | 0.622× | ✓ |
| Prefill time within −20% to +60% of A | B 7.44 s, C 5.17 s against 10.63 and 7.34 | ✓ (faster, not slower) |

**Every byte, hit-rate and memory control landed; the time predictions were all too timid.** Two places the model of the phone was wrong:

1. **`io` fell further than the bytes.** At 16 slots, bytes fell to 0.612× and `io` to 0.60× (against the A mean, 118.7 ms). The prediction assumed a fixed per-read cost of about 0.3 ms that would not shrink. It looks smaller than that: `io` tracks bytes nearly one for one.
2. **`cb1-wait` fell 22–31 ms, not 0 ± 12.** A and A2 agree (114.7, 112.4), so the drop is not one slow A run. The kernel bench predicted only about −2 ms of routed GPU time. The rest fits the keep-alive study's finding that a GPU left idle through a long `io` clocks down and costs 50–58 ms/token on return (`results/benchmark-results-2026-12-06-ios-gpu-idle/`). A shorter `io` leaves it less time to clock down. Not separated here; a `[gpu-time …]` run would separate it.

Prefill was also faster, not slower. The simple IQ kernels decode each row per token, but a 74-token prompt's prefill is bound by reading 0.62× the bytes.

## What this does not decide

- **The default.** The speed side is +42% at the same slots, +70% at the same memory (probe). The quality side is +0.169 mean KLD against today's experts: top-1 agreement with BF16 92.4% → 86.0% in the KL run, decode top-1 92 → 85 of 96 in the layer check (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/results.md`). That is the user's call.
- **Installation.** The files were copied by a development script. An app install path from Hugging Face does not exist.

# The full protocol

## Conditions

- iPhone 17, 8 GB, iOS 26.6, Release built at `ec3ff3d` (the addendum names `cb8d0fb`, which differs only in records), every Qwen4 default, greedy, max-new 1024.
- `run-protocol.sh`, logs in `protocol/`. 5-minute cooldowns, A1 C1 C2 A2 per case, short then medium.
- Thermal `nominal` at every sample. Battery 30% → 15%, charging, falling all evening: the phone drew more than the charger gave.
- Two disturbances, both in medium:
  - The script's done-pattern also matched "error" in the generated text (the medium prompt is a code review), so it stopped copying C1's log early. The phone ran C1 to the end; the full log was copied after, and C2 waited out a full cooldown. The pattern is now anchored to the harness's own lines.
  - The phone was disconnected when A2 was due. A2 ran 1 h 50 min after A1, after a reconnect, at 15% battery.

## Runs

`io` and `cb1-wait` are run totals per token generated.

| Run | tok/s | Tokens, text | Bytes/token, MiB | Hit rate | `io`, ms | `cb1-wait`, ms | Prefill, s / MiB | Peak, GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short A1 | 4.115 | 524, `ad431fad` | 293.70 | 62.04% | 110.5 | 110.4 | 9.58 / 8366.5 | 1.728 |
| short C1 | 6.830 | 559, `8acf334e` | 153.25 | 71.91% | 51.0 | 77.0 | 5.23 / 5200.8 | 1.721 |
| short C2 | 6.858 | 559, `8acf334e` | 153.25 | 71.91% | 51.1 | 76.2 | 5.22 / 5200.8 | 1.718 |
| short A2 | 3.933 | 524, `ad431fad` | 293.70 | 62.04% | 117.1 | 112.4 | 9.50 / 8366.5 | 1.728 |
| medium A1 | 3.814 | 714, `e870dcf7` | 304.35 | 59.23% | 121.7 | 116.3 | 11.43 / 12551.6 | 1.749 |
| medium C1 | 5.756 | 678, `b71e733e` | 157.95 | 70.01% | 55.2 | 99.2 | 11.82 / 7852.8 | 1.727 |
| medium C2 | 5.947 | 678, `b71e733e` | 157.95 | 70.01% | 60.3 | 86.2 | 12.12 / 7852.8 | 1.727 |
| medium A2 | 3.316 | 714, `e870dcf7` | 304.35 | 59.23% | 149.2 | 122.1 | 15.75 / 12551.6 | 1.749 |

Every arm repeats its text, bytes/token and hit rate exactly within a case. Medium A2 is 13% under A1 at identical work, almost all of it in `io` (+27.5 ms/token); the phone, not the run, differed (see the disturbances above). So medium's gain is quoted as the mean, +64%, and the range against each A run, +53% to +76%.

## Scoring the addendum

| Prediction | Measured | |
| --- | --- | --- |
| short A 3.7–4.1 tok/s | 4.115, 3.933 | ✓ (A1 just over) |
| short C +50 to +80% over A's mean | +70% | ✓ |
| medium A 3.5–3.9 tok/s | 3.814, 3.316 | ✓ / ✗ (A2 low) |
| medium C +45 to +80% over A's mean | +64% (+53% to +76% against each A) | ✓ |
| Bytes/token: short A 293.70, short C 153.25, medium A 304.35, exact | exact | ✓ |
| medium C bytes/token 150–180 MiB | 157.95 | ✓ |
| Hit rate: short A 62.04%, short C 71.91%, medium A 59.23% | exact | ✓ |
| medium C hit rate 67–72% | 70.01% | ✓ |
| `cb1-wait` 15–35 ms under A | short −34.8, medium −26.5 (means) | ✓ |
| Text repeats within each arm | yes, all four arms | ✓ |
| Falsified if C gains under +30% in either case | +70%, +64% | not falsified |

**Medium prefill does not get faster.** At the same 0.626× bytes (7,852.8 against 12,551.6 MiB), C took 11.8–12.1 s against A1's 11.4 s. At 438 tokens the simple IQ prefill kernels, which decode each weight row again for every token, spend what the reads save. Short (74 tokens) is still 45% faster. A faster IQ prefill kernel is the lever if longer prompts matter.

## What this decides, and what not

The speed side is measured: at the memory 16 affine slots use, ISTA's experts decode **+64 to +70% faster** on the iPhone 17. The quality side is +0.169 mean KLD against today's experts (BF16 top-1 agreement 92.4% → 86.0%). Making it the default is the user's call, and an app install path for the 11.36 GiB of layer files does not exist yet.

## The decision (2026-12-13)

The user made ISTA's IQ3_XXS experts the Qwen4 default, taking +0.169 mean KLD for +64–70% tok/s. The app reads them whenever `packed_experts_iq/iq_layout.json` is in the model directory and spends the slot setting's affine memory on them (16 → 25 slots, the protocol's C arm). Without the files it runs the affine experts as before, so the default reaches a phone only once an install path puts them there. Recorded in `docs/QWEN4_PORT.md` and `docs/RUNTIME_CONTROLS.md`. Since then the harness also defaults to them where installed, so `run-protocol.sh`'s A arm passes `--qwen4-iq-experts off`.
