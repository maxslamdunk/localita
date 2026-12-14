# Qwen4 GPU keep-alive: battery drain test — predictions

Written and committed before the run.

## Why

The keep-alive (`--qwen4-keepalive`) made medium decode +39.8% faster on ISTA
experts, with identical output
([`…-12-13-ios-qwen4-keepalive-iq`](../benchmark-results-2026-12-13-ios-qwen4-keepalive-iq/results.md)).
Its power check, on the charger, gave only Apple's unitless impact score:
keep-alive's GPU score per token was +73%, its CPU score +22%. That score
counts time the GPU is awake, and the keep-alive keeps the GPU awake with one
spinning simdgroup, so the score is an upper bound. This test measures the
battery itself.

## Method

`--qwen4-drain A,B,B,A` in the Qwen4 harness (`Qwen4Harness.drain`), started
with `run-drain.sh start` on the charger. The test begins when the phone is
unplugged and needs no connection to the Mac while it runs.

- A: keep-alive off. B: on. Every other Qwen4 default. medium-review, greedy,
  25 slots, the prompt run back to back from an empty context.
- iOS reports the battery level in 5% steps. The harness polls it every 5 s
  and logs each change with the block's generated-token count. A block runs
  until the level has dropped three times. Its window runs from the first
  drop to the third: two whole 5% steps of the battery.
- **Energy per token** comes from tokens per step and **power** from minutes
  per step, B against A. The battery's capacity cancels. Prefill counts in
  both arms alike, one per 678 tokens.
- 5 minutes idle between blocks, screen on at half brightness (set by the
  harness), auto-lock off as always, network on, Low Power Mode off and logged.
- The phone will be hot: back-to-back generation reached `serious` in the
  cooldown test. That holds for both arms, and A B B A balances the drift in
  heat and battery voltage.

**Size.** Each block drains at most three steps, 15%: up to one step of
lead-in before the first drop, then two measured. Four blocks plus cooldowns
come to about 60–65% of the battery. Started at 100%, it ends around 35–40%.
The harness stops itself at 20%. At a guessed 5–8 W, a step takes 5–9
minutes and the whole test 1–2 hours.

## Predictions

1. **Energy per generated token, B against A: −15% to +15%**, central about
   −3%. The keep-alive raises power and shortens the time; the two roughly
   cancel.
2. **Power, B against A: +15% to +50%.**
3. **Tokens per second over the windows, B against A: +15% to +40%.** This
   is under sustained heat, so it is below the A/B's +39.8%.

**Controls:** every complete pass in both arms generates 678 tokens with text
`b71e733e…`; bytes per token are 157.95 MiB.

## Mechanism

During a layer's expert reads (about 56 ms of each token's ~135 ms), the GPU
would otherwise drop to a low clock. The keep-alive holds it at speed with one
spinning simdgroup, which costs the higher clock's base draw but little
switching power. The rest of the phone draws at a roughly fixed rate:
storage, DRAM, CPU and the screen. Finishing a token sooner saves that rate's
energy for the time saved, which pays for some or all of the GPU's extra
draw.

## What would falsify it

- Energy per token B against A above +15%: the keep-alive costs real battery,
  and the impact score was closer to the truth than the mechanism above. It
  would stay opt-in, or run only on the charger.
- Below −15%: the clock hold saves more than predicted.
- **Inconclusive** if the two blocks of one arm differ by more than the gap
  between the arms.

## Known limits

- iOS's battery level is the user-facing percentage, not a fuel-gauge
  reading. How often it updates is unknown, and the log will show it. A
  minute's lag at each end of a 10–18 minute window is up to ±10% per block.
- Sustained back-to-back generation is not how chats run. It measures energy
  per token with the phone hot.
