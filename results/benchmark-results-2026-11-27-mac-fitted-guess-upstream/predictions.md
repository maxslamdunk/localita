# Predictions: fitted guess on upstream main, M1 MacBook Air

Written before any measured run. Scored in `results.md`.

## What runs

The second upstream PR, rebuilt on upstream `main` (`f24e598`, 0.10.1) after
#187 merged with prefetch off by default. Branch `fitted-guess` in the upstream
worktree. One release binary, `--early-expert-read off|router|fitted`, upstream's
own [off/router comparison](https://github.com/drumih/turbo-fieldfare/blob/f24e598/docs/COMMUNITY_BENCHMARKS.md#optional-speculative-prefetch-comparison)
extended to three modes, as the PR proposes:

| Stage | Case order | Mode order per case |
| --- | --- | --- |
| Discarded warmups | short, medium, long | off, router, fitted |
| Measured pair 1 | short, medium, long | off, router, fitted |
| Measured pair 2 | long, medium, short | fitted, router, off |

27 fresh CLI processes, 16 slots, one early read per layer, benchmark seeds and
settings. M1 MacBook Air 8 GB, on power, other apps as the user left them.

## Predictions

Per case, each of the two measured pairs:

| | short | medium | long |
| --- | ---: | ---: | ---: |
| fitted vs router, tok/s | +2 to +6% | +2 to +6% | +2 to +6% |
| router vs off, tok/s | +12 to +22% | +12 to +22% | +10 to +20% |

`[early-read …]` precision: router 0.65 to 0.75, fitted 0.80 to 0.90.

The ranges come from the October run on this Mac (fork code at `1a4c9ab`):
fitted vs router +4.3 / +4.7 / +4.0%, router vs off +18.7 / +18.9 / +16.8%
(`results/benchmark-results-2026-10-07-early-read-v3/results.md`), widened
because upstream's code has changed since and two pairs are fewer than four.
Upstream measured router vs off at +11.2 to +14.3% on an 8 GB M2.

## Controls, which should not move

- **Generated text** byte-identical across off, router and fitted in each case
  (SHA-256 of stdout), with the same token counts and `stop=endOfTurn`.
- **`needed/tok`** in `[early-read …]`, identical between router and fitted in
  each case: prefetch never changes routing or the cache plan, so the misses
  are the same.

## Mechanism

Both guesses read one expert of layer L+1 in the storage idle time after layer
L's own reads. A read the next layer then misses replaces a foreground read. The
fitted guess picks a used expert more often (higher precision), so more
foreground reads are replaced, for the same number of early reads.

## What would falsify it

- Fitted at or below router in either pair of any case.
- Any text, token-count or `needed/tok` difference between modes.
- Fitted precision under 0.80, or not above router's in every case.
