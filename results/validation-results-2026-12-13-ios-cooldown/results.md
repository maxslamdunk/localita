# Is a 5-minute cooldown needed between phone runs? — results

iPhone 17 (8 GB), iOS 26.6, Release at `6f3caaf`, battery 100% and charging.
Qwen4, `--case medium-review --slots 25 --qwen4-keepalive`, six runs, each
started 30 s after the previous log was complete (about 45 s after decode
ended), after a 5-minute cooldown before the first. Logs in `runs/`.

`run-cooldown.sh` exited 1 after the last run: its own loop counter was
reused inside `run()`, so the line meant to print each run's starting thermal
state read a file that did not exist. The runs themselves were unaffected;
the states below are from the logs. Both scripts now declare the counter
local.

## Runs

| Run | tok/s | `cb1-wait`, ms/token | `io`, ms/token | Storage busy | Thermal, start → end |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.323 | 56.4 | 57.9 | 0.869 | nominal → fair |
| 2 | 7.083 | 59.0 | 58.3 | 0.858 | fair → serious |
| 3 | 7.351 | 60.0 | 55.3 | 0.853 | serious → serious |
| 4 | 7.033 | 67.0 | 54.5 | 0.826 | serious → serious |
| 5 | 6.555 | 75.9 | 55.0 | 0.784 | serious → serious |
| 6 | 6.234 | 86.9 | 53.0 | 0.733 | serious → serious |

With 5-minute cooldowns, the same setting's two runs in the keep-alive A/B
gave 7.635 and 7.472 tok/s (mean 7.554), and every medium run there started
at `nominal` (`results/benchmark-results-2026-12-13-ios-qwen4-keepalive-iq/`).

**Controls, all held:** text `b71e733e…` (678 tokens), hit rate 70.01% and
157.95 MiB/token in all six.

## Scoring

| # | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| 1 | `fair` at the end of some run by run 4 | `fair` after run 1, `serious` from run 2 | **Hit,** sooner than predicted |
| 2 | Run 6 against run 1: −3 to −12% | −14.9% | **Missed,** larger |
| 3 | Runs 2–6 against the A/B's mean: −2 to −10% | −9.3% (mean 6.851) | **Hit** |

## What it means

- **30 s is not enough** for this setting. The phone reaches `serious` by
  the third run, and speed falls 15% by the sixth.
- **The heat lands on the GPU, not on storage.** `cb1-wait` rose from 56 to
  87 ms/token while `io` stayed at 53–58. This is the GPU throttling, which
  the keep-alive cannot prevent.
- **5 minutes was enough here:** every run in the A/B started at `nominal`.
  Whether less would do was not tested. Waiting until the state reads
  `nominal`, with a floor of 60 s, would adapt to how hot each run left the
  phone; its spread against fixed 5-minute cooldowns is untested.
- **For the app:** about 10 minutes of back-to-back long answers takes the
  phone to `serious` and costs 15%. A chat with pauses between answers is
  the A/B's condition, not this one. Whether the keep-alive heats the phone
  more than the default would need the same six runs without it.
