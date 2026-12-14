# Qwen4 thermal-aware GPU keep-alive — predictions

Written and committed before the run.

## Why

The GPU keep-alive made medium decode +39.8% faster in cool runs with
5-minute cooldowns
([`…-12-13-ios-qwen4-keepalive-iq`](../benchmark-results-2026-12-13-ios-qwen4-keepalive-iq/results.md)).
Hot and back to back for more than two hours, it was about 5% slower in
decode and 15–19% in prefill
([`…-12-14-ios-qwen4-keepalive-drain`](../benchmark-results-2026-12-14-ios-qwen4-keepalive-drain/results.md)),
apparently because the phone held the GPU at a lower clock. The `thermal` mode
(`Qwen4GPUKeepAlive.thermal`) runs the keep-alive only while the phone is
`nominal` or `fair`.

The gate may be too early. In the cooldown test, on the charger, the phone
read `serious` from its second run, and the keep-alive still ran at
7.0–7.4 tok/s in runs 2–4. The long soak's 4.6 came much later. So `serious` covers
a wide range, and switching off at its start may give up gain. This test
compares the mode with both off and on.

## Method

`run-sustain.sh start` runs `--qwen4-sustain A,B,C,C,B,A --qwen4-sustain-passes 8`
in one launch:

- A: keep-alive off. B: on. C: thermal. Every other Qwen4 default.
  medium-review, greedy, 25 slots.
- Before each block the harness waits until the phone is `nominal` (up to an
  hour), then runs 8 passes back to back.
- On the charger at 100%, network on, Low Power Mode off and logged. Every
  thermal change is logged with its block and pass.
- About 20 minutes of passes per block, plus the wait to cool. 3–5 hours in
  all, unattended.

Measures, per block: mean decode tok/s over the 8 passes, total time for the
8 passes with prefill, the pass where `serious` begins, and C's
`gated_tokens`.

## Predictions

Block means pooled per arm, against A:

1. **B: +15% to +35% decode tok/s.**
2. **C: +5% to +25%.**
3. **C against B: −15% to +5%.** C is expected to give up part of B's gain by
   switching off at the start of `serious`.
4. **C's gated tokens: 40–85% of its decode tokens.** On the charger,
   `serious` came within two runs in the cooldown test.
5. **Prefill:** C equals A once gated. In passes at `serious`, C's prefill is
   within ±5% of A's. B's is slower than A's in the last passes, by up to the
   drain test's 15–19%.

**Controls:** every pass generates 678 tokens with text `b71e733e…`; bytes per
token are 157.95 MiB.

## Mechanism

Cool, the GPU's clock follows how busy it is. The keep-alive fills the gaps
during expert reads, so the GPU stays fast. Hot, a temperature limit sets the
clock instead, and the keep-alive's constant activity seems to make that
limit lower. The `thermal` mode keeps the first effect and avoids the second,
if `serious` marks the change between them.

## What would falsify it

- C slower than A (pooled), or C's passes at `serious` slower than A's
  passes at `serious` by more than 5%: the gate costs more than it saves,
  perhaps by switching on and off.
- C beating B by more than 5%: B's hot loss already shows within 8 passes,
  and the gate is placed about right.
- C within 5% of A while B is well ahead: the gate is too early, and should
  move to a later signal (a pass-time trend, or `critical`).
