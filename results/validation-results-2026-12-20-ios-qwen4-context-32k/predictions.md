# Predictions: one Qwen4 chat filled to 32K on the iPhone 17

Written 2026-12-20, before the run. iPhone 17 (8 GB, iOS 26.6), Release.
Qwen4 runs with the app's defaults: 25 slots and skipping off. The context is
set to 32,768 for the run by `--context-fill-check --fill-context 32768`.
The chat is filled through the app's own chat path to more than 32,000 tokens,
with the `app-memory.log` counters ticking every 2 s ([fill.sh](fill.sh)).

The user's question is whether the phone survives. This is a validation run,
not a speed measurement, and its tok/s figures are not quoted as speed.

The comparison is with today's 8K fill at the same settings
(`results/validation-results-2026-12-20-ios-memory-counters/`, Qwen4 column).
All figures are MB as `app-memory.log` writes them (10^6 bytes). On paper,
32K allocates **+623 MB** over 8K: 24,576 more tokens × 25,344 B
(`AppModelSettingsProfile.qwen4BytesPerContextToken`).

1. **`gpu-alloc` from the first turn's prefill on: 4,287 MB, ±15, and
   constant.** At 8K it was 3,664. The mechanism: the whole context is
   allocated when the model loads, so no turn changes it. This would be
   falsified by a value off by more than 15 MB, or by any growth after the
   first turn.
2. **Peak footprint at the fill's end: 2,430–2,560 MB.** At 8K the maximum was
   1,876. The KV pages count toward the footprint as the chat writes them, so
   the footprint climbs turn by turn instead of jumping at load.
3. **Wired while generating: median 5,450–5,750 MB.** At 8K the median was
   4,980. That lands at Gemma's level at 24 slots (median 5,544), which
   survives everyday use.
4. **It survives: no jetsam kill and no panic, with paging bursts on the way.**
   The confidence is low. The same allocation level as 37 slots at 8K (about
   4.24 GB on paper) was killed in real use, though that run came before the
   autorelease-pool fix. A kill or panic is recorded as one; it would show
   that 32K at 25 slots is past this phone's edge.
5. **The chat reaches more than 32,000 tokens in 28–36 turns**, at about
   1,100 tokens a turn, as in the 8K fill. Turn 4, which asks for the first
   topic, answers "the history of the bicycle".
6. **Wall tok/s per turn falls from about 7.5 to 5.5–7.0 by the last turns.**
   This is a validation run, so the figure is not scored as a speed claim.
   The reasons: a lower expert-cache hit rate, and the indexer's score and
   select work growing with position (about +3 ms a token at 32K, on paper).
