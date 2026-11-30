# Results: two early reads per layer on upstream main, M1 MacBook Air

Scores [`predictions.md`](predictions.md). Runtime: upstream fork branch
`fitted-guess` at `ac7c97d`, no code change: two reads come from
`TURBO_FIELDFARE_EARLY_EXPERT_READS=2`, which upstream's merged #187 already
supports. M1 MacBook Air 8 GB, macOS 26.6.1, Swift 6.3.3, on AC power, lid open
at every run, thermal nominal, 54–68% memory free. 2026-11-30 16:50–17:56, 18
processes, all `stop=endOfTurn`. Logs in [`runs/`](runs/), rows in
`MEASUREMENTS.md`.

**Every control matched October exactly, so October's five-Mac results carry
over to this branch. Speed held in 4 of 6 pairs; one pair fell under the range
and one went over it.**

## Speed

| Case | pair 1: fitted / ×2 | change | pair 2: ×2 / fitted | change |
| --- | --- | ---: | --- | ---: |
| short | 4.596 / 4.727 | **+2.9%** | 5.001 / 4.496 | +11.2% |
| medium | 4.085 / 4.594 | +12.5% | 4.501 / 4.048 | +11.2% |
| long | 3.758 / 4.390 | +16.8% | 4.316 / 3.550 | **+21.6%** |

Short pair 1's two-read run took 111.5 s of decode against 105.4 s in the
warmup and in pair 2, the same work; nothing in the conditions or `pmset -g log`
explains it. October's medians here were +11.5 / +13.7 / +14.8%.

## Scoring

| Prediction | Measured | Verdict |
| --- | --- | --- |
| ×2 vs fitted +8 to +17% (short, medium), +8 to +18% (long) | +2.9 to +21.6% | **missed in 2 of 6**: short pair 1 under (+2.9), long pair 2 over (+21.6) |
| Falsifier: ×2 at or below fitted in a pair | none | held |
| `loaded-early/tok` ×2: 41.51 / 42.73 / 44.91 | the same in all 9 two-read runs | held |
| `precision` ×2: 0.716 / 0.737 / 0.774; one read 0.831 / 0.843 / 0.870 | the same in every run | held |
| `reads/tok` 58.00 (×2), 29.00 (one); `needed/tok` 77.45 / 83.93 / 92.08 | the same in every run | held |
| Text equal across modes and to October | `9c3bd04e…`, `d1f5e61b…`, `3fce8764…` | held |
