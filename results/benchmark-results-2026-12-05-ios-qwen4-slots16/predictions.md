# Qwen4 at 16 expert-cache slots on the iPhone 17: predictions

Written before the runs.

## Why

At 24 slots, with every 2026-12-05 default, iOS killed the app for lack of memory in five runs today:

| report | footprint | note |
| --- | --- | --- |
| 01:32 | 2.88 GB | `vm-pageshortage` |
| 07:20 | 1.89 GB | `proc-thrashing` |
| 14:20 | 2.33 GB | `vm-pageshortage` |
| 15:41 | 2.32 GB | `vm-pageshortage` |
| 16:10 | — | probably killed before this report |

The phone's `JetsamEvent-2026-12-05-*.ips` reports record these kills. Earlier results files blamed
the first two stalls on a locked phone; that was wrong.

The 3.03 GB mmapped resident file is not counted in the footprint, so app and weights come to about
5.3 GB (`…-qwen4-slots/results.md`). Dropping 8 slots frees 40 layers × 8 × 1,900,544 B = 608 MB of
wired slot buffers.

This is one arm, not an A/B: 24 slots no longer completes a run reliably. Comparisons are against
today's completed 24-slot runs, which ran on the same build and settings, apart from the slot count:
- short: `…-qwen4-early-read-n3/ab-n2-1.log` and `ab-n2-2.log`;
- medium: the chunk A/B's 1024 arm, 128 tokens (`…-qwen4-prefill-chunk/`).

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), the installed build (every default).
- `--autorun --qwen4 --qwen4-generate --case <id> --slots 16`, max-new 1024, greedy.
- Order: short, medium, short, medium, with a 5-minute cooldown between runs. Script: `run.sh`.

## Predictions

1. **No memory kill.** All four runs finish, and the phone writes no `JetsamEvent` naming the app
   while they run.
2. **Peak footprint −0.55 to −0.65 GB:** short 1.69–1.79 GB, against 2.335.
3. **Hit rate (short): 57–64%, against 70.76%.**
   - Qwen4 has 256 experts per layer and Gemma 128, so the same slot count covers half the share.
   - Gemma lost 11 points going from 24 to 16 slots.
4. **Short tok/s: 3.3–3.9, against 4.17 (−21 to −6%).**
   - Foreground reads rise from 62.9 to 85–100 per token. At 24 slots they cost 1.56 ms each.
   - Against that, less memory pressure should bring each read back toward the 1.41 ms measured
     on the chunk-256 build.
5. **Decode bytes/token (short): +45 to +80 MiB**, against 255.38.
6. **Prefill unchanged within ±0.8 s:**
   - short 10.4–10.5 s at 24;
   - medium 12.35–14.64 s at 24 (the chunk A/B).

   Prefill reads every expert it uses, once per tile of 8, and the slot count doesn't change that.
7. **Medium tok/s: 2.9–3.6.** The 24-slot reference is 3.26–3.39 at 128 tokens.

**Controls:**
- Prefill reads the same as at 24 (short: 4,616).
- The text may differ from 24 slots. A cache miss doesn't change the arithmetic, so the same text is
  expected (`ad431fad…` for short). A difference would mean the cache size leaks into the numerics.

**Falsified if:**
- any run is killed;
- or the peak falls by less than 0.45 GB;
- or the short text differs from `ad431fad…`.
