# Qwen4 GPU keep-alive: battery drain test — results

Scored against [`predictions.md`](predictions.md), committed first.

## The run

- `01e9712`, iPhone 17, 8 GB, iOS 26.6, Release.
- Qwen4-35B-A3B on ISTA IQ3_XXS experts, every Qwen4 default but the
  keep-alive, 25 slots, medium-review, greedy.
- `run-drain.sh start`: `--qwen4-drain A,B,B,A --qwen4-drain-steps 2 --qwen4-drain-cooldown 300`.
- Launched on the charger, then unplugged at 100%. It ran 2 h 18 min
  unplugged and ended at 40%.
- Screen at 0.50 brightness and Low Power Mode off, both logged at every
  block. Network on.
- Log: [`drain.log`](drain.log).

Thermal: `nominal` at the start, `fair` within A1's first window, and
`serious` from 20 minutes in to the end. B1, B2 and A2 ran entirely at
`serious`.

## Windows

From `summarize-drain.py drain.log`. Each window is two whole 5% steps of the
battery, from a block's first drop to its third.

| Block | Steps | Minutes per 5% | Tokens per 5% | Tokens/s in window | Thermal in window | Complete passes (text) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 2 | 9.96 | 2802 | 4.691 | fair, serious | 12 (b71e733e) |
| B1 | 2 | 12.52 | 3180 | 4.233 | serious | 13 (b71e733e) |
| B2 | 2 | 12.42 | 3162 | 4.245 | serious | 12 (b71e733e) |
| A2 | 2 | 10.95 | 2936 | 4.468 | serious | 12 (b71e733e) |

Pooled, B against A:

| | B against A |
| --- | --- |
| Energy per token (inverse of tokens per 5%) | **−9.5%** |
| Power (inverse of minutes per 5%) | **−16.2%** |
| Tokens/s over the windows, prefill included | **−7.3%** |

The two blocks of each arm agree more closely than the arms do. Tokens per
5% differ by 134 between A1 and A2 and by 18 between B1 and B2; the arms are
about 300 apart. So the result is not inconclusive by the rule in the
predictions.

**But the order is a confound for the battery figures.** A B B A cancels
drift that is linear in time. Here the B windows sat in the middle of the
battery (80–70% and 65–55%) and the A windows at its ends (95–85% and
50–40%). If a 5% step in the middle holds more energy than one at the ends,
B gains on both power and energy per token without doing anything. iOS's
percentage is not known to be linear in energy. The per-pass speeds below
do not depend on the battery and are not affected. Running again in the
order B A A B would separate the two: if the advantage follows the middle
blocks, it is the gauge.

**Per pass, the last six complete passes of each block (all `serious`):**

| Block | Decode tok/s | Prefill s | `io`, ms/token | `cb1-wait`, ms/token | Storage busy |
| --- | --- | --- | --- | --- | --- |
| A1 | 5.031 | 14.76 | 56.8 | 120.5 | 0.615 |
| B1 | 4.671 | 17.03 | 54.7 | 135.0 | 0.564 |
| B2 | 4.588 | 17.31 | 55.2 | 136.2 | 0.559 |
| A2 | 4.766 | 14.60 | 57.5 | 127.9 | 0.591 |

## Scoring

| # | Prediction | Result | |
| --- | --- | --- | --- |
| 1 | Energy per token, B against A: −15% to +15% (central −3%) | −9.5% | **hit**, though for a reason the predictions did not give (below) |
| 2 | Power, B against A: +15% to +50% | −16.2% | **miss**, wrong sign |
| 3 | Tokens/s over the windows, B against A: +15% to +40% | −7.3% | **miss**, wrong sign |
| — | Controls: 678 tokens, text `b71e733e…`, 157.95 MiB/token in every complete pass | all 49 | **held** |

## What it means

- **Sustained and hot, the keep-alive does not speed Qwen4 up. It slows it
  down slightly and draws less power.**
  - Decode is about 5% slower than A at `serious` (2–9% by pair of
    blocks), and `cb1-wait` is 7–16 ms/token longer.
  - Prefill takes 15–19% longer, though the keep-alive never runs in prefill
    (`T == 1` only).
  - `io` is unchanged.
  - A GPU that is slower even where the keep-alive is idle points to the
    phone's thermal control holding the GPU at a lower clock in B blocks.
    That would also explain the lower power: less voltage, less power per
    unit of work.
  - The reported thermal state cannot show this; it read `serious` in every
    block.
- **The battery cost is probably not a cost, but that is not settled.** Per
  token, B used 9.5% less battery than A. Some or all of that may come from
  the battery-position confound above. Apple's impact score (+73% GPU per token, on the charger and cool)
  was not even the right sign for sustained use.
- **The predictions' mechanism was wrong.** It assumed the keep-alive would
  raise power and shorten time. Hot, the phone gives it neither. Prediction 1
  hit only because the two errors went the same way; it is not evidence for
  the mechanism.
- **This is not the chat case.** The A/B's +16.8% and +39.8% were cool runs
  with 5-minute cooldowns, and chats are short bursts with pauses. The
  cooldown test showed the keep-alive's gain shrinking from the second
  back-to-back run. Here, A1's first passes ran at 6.0 tok/s and B1's at 7.1.
  The keep-alive helps while the phone is cool and costs a few percent once
  it is hot.
- **For the default:** nothing here argues against the keep-alive on battery
  grounds. A thermal-aware version (on below `serious`, off at it) would keep
  the cool-phone gain and drop the hot-phone loss. That is the user's call,
  and it would need its own A/B.

## Not measured

- Absolute watts or joules: the battery's capacity is not read, so only the
  ratios hold.
- How often iOS updates the level. Every drop landed between two 5-second
  polls, and the drops were 8–12.5 minutes apart. The lag is unknown, but it
  would have to differ by arm to move a ratio.
- Bursty, chat-like use, short prompts, and the cool phone.

## Decision

On 2026-12-14 the user made the keep-alive the default for Qwen4 on iOS, in
the app and the harness (`Qwen4Engine.defaultGPUKeepAlive`). The decision
rests on these figures and the cool A/B's (+16.8% short, +39.8% medium,
identical text), and accepts the ~5% loss after long back-to-back
generation. The thermal-aware mode (`--qwen4-keepalive-thermal`) was built
but not run: its predictions and script are in
[`…-12-14-ios-qwen4-keepalive-thermal`](../benchmark-results-2026-12-14-ios-qwen4-keepalive-thermal/predictions.md).
The rerun in B A A B order, which would settle the battery figures, was not
run.

