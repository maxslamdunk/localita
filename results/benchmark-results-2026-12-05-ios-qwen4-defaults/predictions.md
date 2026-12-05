# Qwen4 standard benchmark at the new defaults on the iPhone 17: predictions

Written before the runs.

This reruns the first benchmark (`…-qwen4-baseline/`, the same script) after the day's kept changes:

- the warm-up `read` at load;
- 2 early reads per layer;
- prefill read overlap;
- prefill projections on the matrix units;
- prefill chunk 1024.

Each change was A/B'd on its own. This run checks that together they give what the parts add up to.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), every default, 24 slots.
- `--autorun --qwen4 --qwen4-generate --case <id> --slots 24`, max-new 1024, greedy.
- Order: short, medium, short, medium, with a 5-minute cooldown between runs.

## Predictions

| case | baseline prefill s | predicted prefill s | baseline tok/s | predicted tok/s |
| --- | --- | --- | --- | --- |
| short | 11.6 | 6.8–8.3 | 3.94–4.00 | 4.3–4.7 |
| medium | 32.2–32.7 | 11.5–15.0 | 3.72–3.73 | 4.0–4.4 |

- **Short prefill.** The 3-read A/B's first run had the matrix units and the overlap but no warm-up:
  10.19 s, with a 4.09 s GPU wait. The warm-up takes about 2.6 s off that.
- **Medium prefill.** The chunk A/B's 1024 arm measured 12.35 and 14.64 s.
- **tok/s.** Two early reads gave +14.4% on short (`…-qwen4-early-read/`). The decode path is
  otherwise unchanged.
- **Peak footprint: 2.30–2.36 GB**, from the chunk A/B's 2.30 GB plus the staging buffers.

**Not predicted:** the texts and token counts. Prefill on the matrix units changes the short case's
text over 500 tokens (`…-qwen4-prefill-mpp/results.md`), and decode speed depends somewhat on the
text.

**Falsified if:**
- either case's prefill lands outside its range by more than 1.5 s;
- or tok/s falls below the baseline.

## Revised before the rerun at 16 slots (2026-12-05, evening)

The predictions above were for 24 slots and stay unscored: the only attempt was killed
(`results.md`). Since then:
- the app caps Qwen4 at 16 slots on phones under 12 GB (`…-qwen4-slots16/`);
- the embedding table is read with `pread` instead of sitting in the wired GPU buffer
  (`…-qwen4-embedding-off-gpu/`).

This rerun uses that build, already installed, at `--slots 16`. Everything else is unchanged from
the setup above. `run.sh` now also logs the `mem` lines and lists the kill reports at the end.

The embedding A/B ran this same build and settings on the same prompts: three short runs and two
medium. So these predictions are mostly a repeat of that, and the run is a check that the result
holds in the protocol's order.

| case | baseline (24 slots, morning) prefill s | predicted prefill s | baseline tok/s | predicted tok/s |
| --- | --- | --- | --- | --- |
| short | 11.6 | 6.5–8.0 | 3.94–4.00 | 3.65–4.05 |
| medium | 32.2–32.7 | 11.5–15.0 | 3.72–3.73 | 3.5–4.05 |

- **tok/s:** from the embedding runs, short 3.738–3.946 and medium 3.788–3.915.
  - Short may land at or below the morning baseline. 16 slots costs about 5.5% against 24, which
    takes back most of the day's decode gain.
  - Prefill gains hold at any slot count.
- **Exact controls:**
  - Short: hit rate 62.04%, 293.70 MiB/token, 4,616 prefill reads (8,366.5 MiB), text `ad431fad…`.
  - Medium: 59.23%, 304.35 MiB/token, 6,925 reads (12,551.6 MiB), text `e870dcf7…`.
- **Peak footprint 1.72–1.76 GB.**
- **Phone-wide wired memory 5.25–5.50 GB** (mean of each run's `mem` lines).
- **No run is killed,** and no new `JetsamEvent` appears.

**Falsified if:**
- any text or exact counter differs;
- any run is killed;
- or tok/s or prefill falls outside its range by more than 0.15 tok/s or 1.5 s.
