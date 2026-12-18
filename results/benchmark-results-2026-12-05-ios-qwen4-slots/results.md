# Qwen4 expert-cache slots on the iPhone 17: results

Scored against `predictions.md`. Logs: `slots-24.log`, `slots-32.log`, `slots-40.log`.

## Result: more than 24 slots does not fit on the 8 GB phone

| slots | outcome |
| --- | --- |
| 24 | 3.408 tok/s, 223 tokens. Hit rate 70.43%. `io` 124 ms and `cb1-wait` 140 ms per forward. Prefill 8.85 s. Peak 2.09 GB. |
| 32 | Loaded, then produced no token in about 30 min. A jetsam event during the run lists the app as the largest process at 2.12 GB (`rpages` 129,682 × 16 KB). |
| 40 | Loaded, then produced no token. Killed for **`proc-thrashing`** after 27 min, at 2.62 GB (`rpages` 159,884). |

The predictions are void: neither larger setting reached decode, so no hit rate or tok/s was measured.

**Correction (2026-12-18).** The 32 and 40 rows above matched UTC run stamps against Jetsam reports
named in local time. Read correctly, 32 slots was killed 51 s in (`proc-thrashing`, 2.62 GB, `rpages`
159,884) and the phone kernel-panicked 5 minutes later; the 2.12 GB event belongs to the run before it.
40 slots was killed about 26 s in, for `vm-pageshortage` at 2.88 GB. Neither ran for half an hour. The
conclusion stands. See `results/validation-results-2026-12-17-qwen4-phone-panics/results.md` and the
2026-12-18 correction row in `MEASUREMENTS.md`.

## Why

- `model_weights.bin`, the 8-bit resident projections, the head and the embedding, is **3.03 GB**. It is
  mmapped, so it is clean file-backed memory that iOS may evict at any time.
- At 24 slots the app's own footprint is 2.09 GB, so the model needs about 5.1 GB in all.
- Each further 8 slots adds 0.61 GB of wired slot buffers. That pushes the weights out of memory: every
  GPU pass faults them back in from storage, and the run thrashes.
- Gemma's resident file is 1.26 GiB, which is why Gemma takes 32 slots.

## What follows

- 24 slots is the ceiling on the iPhone 17 for this artifact. In the app, its UI adds memory on top of
  the harness, so even 24 sits near the edge.
- Raising slots, or cutting first-message latency, needs a smaller resident file:
  - 4-bit resident projections, a quality trade to measure, and opt-in;
  - or a smaller head and embedding.
- On 12 GB phones the app defaults to 32 slots. That is untested for Qwen4.
