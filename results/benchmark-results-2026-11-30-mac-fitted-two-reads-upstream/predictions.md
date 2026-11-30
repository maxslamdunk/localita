# Predictions: two early reads per layer on upstream main, M1 MacBook Air

Written before any measured run. Scored in `results.md`.

## What runs

Upstream's merged #187 already reads more than one expert per layer when
`TURBO_FIELDFARE_EARLY_EXPERT_READS` is set (1–8, default 1). This checks that
two reads with the fitted guess behave on branch `fitted-guess` (`ac7c97d`,
upstream `f24e598` plus the second PR) as they did on the October fork code
(`0ad7170`), whose five-Mac results the PR will quote. No code change.

[`run.sh`](run.sh): one release binary, `--early-expert-read fitted`, with and
without `TURBO_FIELDFARE_EARLY_EXPERT_READS=2`, 16 slots, benchmark seeds and
sampling, the shape of upstream's comparison:

| Stage | Case order | Mode order per case |
| --- | --- | --- |
| Discarded warmups | short, medium, long | fitted, fitted ×2 |
| Measured pair 1 | short, medium, long | fitted, fitted ×2 |
| Measured pair 2 | long, medium, short | fitted ×2, fitted |

18 fresh CLI processes. M1 MacBook Air 8 GB, on power, lid open (checked
before each run).

## Predictions

| | short | medium | long |
| --- | ---: | ---: | ---: |
| fitted ×2 vs fitted, tok/s, each pair | +8 to +17% | +8 to +17% | +8 to +18% |

From October on this Mac: medians +11.5 / +13.7 / +14.8% over 4 pairs, the
smallest single pair +7.7%
(`results/benchmark-results-2026-10-07-early-read-v3/results.md`). The fitted
vs router check of 2026-11-29 came out a little above October's
(`results/benchmark-results-2026-11-27-mac-fitted-guess-upstream/results.md`).

## Controls, which should not move

Exact counters, equal to October's two-read runs on this Mac:

| | short | medium | long |
| --- | ---: | ---: | ---: |
| `loaded-early/tok`, ×2 | 41.51 | 42.73 | 44.91 |
| `precision`, ×2 | 0.716 | 0.737 | 0.774 |
| `reads/tok`, ×2 | 58.00 | 58.00 | 58.00 |
| `needed/tok`, both | 77.45 | 83.93 | 92.08 |
| one read: `loaded-early/tok`, `precision` | 24.10, 0.831 | 24.44, 0.843 | 25.23, 0.870 |

Generated text byte-identical across both modes and equal to October's
(`9c3bd04e…`, `d1f5e61b…`, `3fce8764…`).

## Mechanism

Per layer, storage idles for longer than one read on this Mac's SSD, so a
second staged read of the next layer's runner-up expert replaces more
foreground reads than it wastes.

## What would falsify it

- fitted ×2 at or below fitted in any measured pair.
- Any counter or text different from the tables above: the new base would then
  not be reading what October's runs read, and the October results would not
  carry over.
