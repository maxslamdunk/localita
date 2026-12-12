# Predictions: Qwen4 decode with ISTA's IQ3_XXS routed experts, iPhone 17 (2026-12-10)

Written before any phone run of the IQ path, and committed before the probe that scores it. The quality price is already measured: +0.169 mean KLD against today's experts (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/results.md`). This prices the speed side.

## What changes

`--qwen4-iq-experts packed_experts_iq` reads the routed experts from ISTA's GGUF bytes, relaid out per layer (11.36 GiB, against 18.13 GiB affine). Everything else is today's Qwen4 defaults: early read 2 per layer, keep-alive off, embedding by `pread`, chunk 1024.

- One expert's stride, summed over the 40 layers, is 47,628,288 B against 76,021,760 B: **0.626×**.
- Slot memory: 16 affine slots are 1.216 GB. The same memory holds **25 IQ slots** (1.191 GB).
- Routed GPU time per layer measured 0.77× today's for IQ3_S and 0.6× for IQ2_XXS (`results/benchmark-results-2026-12-08-ios-qwen4-iq-kernels/results.md`), so about −2 ms per token.

## The runs

The probe is one case, `short-explanation`, greedy, max-new 1024, Release, one run per arm with a 5-minute cooldown:

| Arm | Flags |
| --- | --- |
| A | `--slots 16` (today's app setting on 8 GB phones) |
| B | `--slots 16 --qwen4-iq-experts packed_experts_iq` (same slots: isolates the bytes) |
| C | `--slots 25 --qwen4-iq-experts packed_experts_iq` (same slot memory as A) |

Before the probe, the correctness gate: `--qwen4-check` against the reference dumps already on the phone, with the IQ experts.

If C gains at least 15% on A, the full protocol follows: A and C, A B B A per case, short and medium (long does not fit the 2K context).

Baseline for A, from the 2026-12-07 rows in `MEASUREMENTS.md` (short, 16 slots, keep-alive off): 3.884 tok/s, 293.70 MiB/token, hit rate 62.04%, `io` 119.7 and `cb1-wait` 113.0 ms/token.

## Predictions

| Metric | A | B | C |
| --- | --- | --- | --- |
| tok/s | 3.7–4.1 (repeats the baseline) | **+12 to +25%** over A (point +17%) | **+18 to +35%** over A (point +27%) |
| Bytes/token, MiB | 293.7 ± 1 | 170–195 (0.58–0.66× A) | 130–160 |
| Hit rate | 62.04% | 59–65% | 67–73% |
| `io`, ms/token | 110–125 | 75–95 | 60–80 |
| `cb1-wait`, ms/token | 105–120 | within ±12 of A | within ±12 of A |
| Peak footprint | 1.72 GB ± 0.05 | A − 0.40 to −0.50 GB | A ± 0.08 GB |
| Prefill bytes, MiB | baseline | 0.58–0.68× A | at or under B |

- **Prefill time** is not predicted tightly. The IQ prefill kernels are the simple ones, which decode each weight row again for every token. The short prompt (74 tokens) should land within −20% to +60% of A.
- **Correctness gate:** the layer check's decode top-1 falls from today's 92/96 to **84–91/96**, and prefill top-1 stays 3–4 of 4. The KL run showed top-1 agreement 92.4% → 86.0% with the same swap.

## The mechanism

- **Bytes:** every miss reads 0.626× the bytes. At equal slots the hit rate moves only because routing in later layers shifts with the experts' outputs, which is small.
- **`io` falls by less than the bytes do:** reads are 0.74–1.36 MB instead of 1.90 MB, so the fixed cost of each read is a larger share. At 1.65 GB/s and about 0.3 ms per read, `io` should fall about 25–35% at 16 slots.
- **Slots:** 16 → 24 affine slots raised the short hit rate 62.04% → 70.4% (`results/benchmark-results-2026-12-05-ios-qwen4-slots16/`, `…-slots/`). 25 slots should do slightly better than that, and the misses shrink to about 0.78× of B's.
- **`cb1-wait`:** the routed GPU work is about 2 ms/token cheaper. A shorter `io` also gives the GPU less time to clock down, which the keep-alive study showed costs 50–58 ms/token. So `cb1-wait` may fall a little; it should not rise.

## Controls

- **Text is not a control.** It changes with the experts. Arm A's text must match `ad431fad…` byte for byte. B's and C's must be fluent and answer the prompt; that is checked by reading.
- A's bytes/token and hit rate are exact repeats of the 2026-12-07 rows.
- The harness logs `iq-experts dir=packed_experts_iq source=… slot-bytes-all-layers=47628288` in B and C, and `iq-experts off` in A.

## What would falsify it

- **B under +5%, or C under +10%:** the smaller reads do not pay as the byte arithmetic says, and `io` is bound by something other than bytes (the per-read cost, or the early read's timing).
- **B's hit rate outside 57–67%:** routing changed much more than the KL run implies.
- **B's `cb1-wait` up by more than 15 ms:** the IQ kernels cost more in the real schedule than in the bench.
- **The layer check under 80/96, or garbled text:** a wiring or kernel defect, not a quality price. The run is then void and a defect search starts.
- **C killed for memory:** the slot arithmetic missed something, such as per-layer page rounding.

## What this does not decide

The user picks the default, with this speed figure beside the quality price. A probe is one run per arm; the noise is about 8% run to run, so only the full protocol makes a claim.

## Addendum, 2026-12-12: the full protocol, after the probe

Written after the probe (`results.md`) and before the protocol runs. The probe beat the time predictions above, so these are re-centred on it.

Protocol: A (`--slots 16`) and C (`--slots 25 --qwen4-iq-experts packed_experts_iq`), A C C A per case, `short-explanation` then `medium-review`, greedy, max-new 1024, 5-minute cooldowns, Release at `cb8d0fb`. Long does not fit the 2K context.

| | short A | short C | medium A | medium C |
| --- | --- | --- | --- | --- |
| tok/s | 3.7–4.1 | **+50 to +80%** over A's mean | 3.5–3.9 (the 2026-12-07 rows: 3.698) | **+45 to +80%** over A's mean |
| Bytes/token, MiB | 293.70, exact | 153.25, exact | 304.35, exact | 150–180 |
| Hit rate | 62.04% | 71.91% | 59.23% | 67–72% |
| `cb1-wait`, ms/token | 105–120 | 15–35 under A | 105–125 | 15–35 under A |

- **Controls:** each arm's text repeats byte for byte within a case (short A `ad431fad…`, short C `8acf334e…`, medium A `e870dcf7…`), and so do bytes/token and hit rate.
- **Mechanism:** as above. Medium misses more at 16 slots (59.2% hit rate), so the byte saving matters slightly more, but its longer context adds attention time that the experts do not touch, so the gain should be about the same as short's.
- **Falsified if:** C gains under +30% in either case, or an arm's text or bytes differ between its two runs.
