# Predictions: an autorelease pool per Qwen4 forward (2026-12-20)

Written before the scoring runs.

## The question

Qwen4's footprint grows about 0.1 GB per 1,000 tokens. The KV cache and
indexer keys explain about a fifth of that: 20.4 KiB per token, 0.021 GB
per 1,000
([research results, open item](../research-results-2026-12-18-qwen4-inherited-assumptions/results.md#open-item-footprint-grows-01-gb-per-1000-tokens)).

The same growth shows inside a single `generate` on format 2.0. In
`../benchmark-results-2026-12-20-ios-qwen4-slots-v2/logs/ab-long-synthesis-A1.log`
(25 slots), the footprint went 1.851 → 1.893 GB from token 128 to 512:
+14.5 MB per 128 tokens, 0.113 GB per 1,000. That is 2.6 MB of KV and
about 94 KB per token of something else.

Gemma's runner does not grow. In
`../benchmark-results-2026-11-08-ios-expert-skip/logs/decode-long-A1-2026-11-08T045142Z.log`
the footprint was 3.1797 GB at token 16 and 3.1692 GB at token 576. So
Gemma needs no fix, and no Gemma run is planned.

## The change

`Qwen4ForwardRunner.forward` runs inside `autoreleasepool { }` (prefill
chunks and decode steps alike). It is on by default; the harness's
`--qwen4-no-autoreleasepool` turns it off for the A/B.

## The runs

- Two `--qwen4-fill` runs, one per arm, on one Release build:
  - 25 slots, `--qwen4-context 8192`;
  - the app's sampling (T 0.7, top-p 0.80, top-k 20, seed 1);
  - the fill's 11 turns, until the context refuses.
- Arm order: pool on first, then off. A 5-minute cooldown between.
- The slope is fitted over the per-turn `mem turn=` lines: footprint
  against KV tokens, from turn 0 to the last turn.

## What moves

1. **Pool off: the slope is 0.09–0.12 GB per 1,000 tokens**, as measured
   before.
2. **Pool on: the slope is ≤ 0.035 GB per 1,000 tokens.** That is the KV
   and indexer keys at 0.021, plus room for the n-gram and other per-token
   state.
3. **The end footprint is 0.45–0.80 GB lower with the pool** at about
   8,000 tokens.
4. **Phone-wide wired at the last turn is at least 0.2 GB lower with the
   pool**, if the held objects keep GPU buffers wired. A weaker
   prediction: a command buffer retains the buffers it used, but most of
   them are long-lived anyway.

## Controls

- **Generated text identical**, turn by turn. The pool does not touch any
  number, and the sampling is seeded.
- **tok/s per turn within ±8%** (thermal noise). Draining a pool once per
  forward costs microseconds against ~110 ms per token.
- KV tokens per turn identical.

## The mechanism

- Metal hands back command buffers and encoders autoreleased.
- The harness's fill runs every turn inside one detached task. The
  thread's pool therefore drains only at the end, and each forward's 41+
  command buffers and ~1,000 encoders, with whatever they retain, pile up.
- The app runs each turn in its own call, so there it would pile up within
  a turn and fall back after it. A long reply still adds ~0.1 GB per 1,000
  tokens at its peak.

## What would falsify it

- **A slope with the pool ≥ 0.07 GB per 1,000 tokens:** the growth is not
  autoreleased objects.
  - Then I report what the data shows and stop, without a long diagnosis.
  - Candidates to name: growing heap arrays in the runner, the n-gram
    hasher, the sampler's arrays, or Metal's own driver caches.
- **A text difference:** something else changed.
