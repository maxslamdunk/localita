# Is a 5-minute cooldown needed between phone runs? — predictions

Written 2026-12-13, before any run. iPhone 17 (8 GB), iOS 26.6, Release.

## Why

AGENTS.md asks for a 5-minute cooldown between phone runs. Nothing in the
repo measured whether that much is needed. In the keep-alive A/B of the same
day (`results/benchmark-results-2026-12-13-ios-qwen4-keepalive-iq/`), 11
cooldowns take 55 of about 85 minutes.

## Run

The hottest setting we run: Qwen4, `--case medium-review --slots 25
--qwen4-keepalive` (the keep-alive medium runs of 2026-12-07 ended at `fair`
even after 5-minute cooldowns). Six runs, each started 30 s after the
previous run's log was complete (`run-cooldown.sh`), after a 5-minute
cooldown before the first. Thermal state and battery are logged at the start
and end of each run. Compared with the same setting's two runs in the A/B
(`medium-B1`, `medium-B2`), which had 5-minute cooldowns.

## Predictions

| # | What | Predicted |
| --- | --- | --- |
| 1 | Thermal state | reaches `fair` at the end of some run by run 4 |
| 2 | tok/s, run 6 against run 1 | −3 to −12% |
| 3 | Runs 2–6 against the A/B's `medium-B` mean | −2 to −10% |

Controls: text, bytes/token and hit rate identical in all six runs.

## How it decides

- **30 s is enough** if every run starts at `nominal`, and runs 2–6 stay
  within 5% of run 1 with no steady fall. Then the protocol becomes "at least
  60 s, and wait until the state is `nominal`".
- **Otherwise** the six runs show how fast speed falls with back-to-back runs,
  and the cooldown is set from that, with this run as its reason.

## What would falsify it

Speed flat within run-to-run noise (about 8%) and thermal `nominal`
throughout would falsify predictions 1 and 2: the phone would not heat up
enough in these runs to matter.
