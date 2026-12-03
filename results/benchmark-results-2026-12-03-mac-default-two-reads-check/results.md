# Check: the two-read default reaches the runtime (M1 MacBook Air)

A functional check before pushing PR 188, not a speed measurement, so no
prediction file. Script [`run.sh`](run.sh), logs in [`runs/`](runs/).

The 2026-11-30 two-read run set the count with
`TURBO_FIELDFARE_EARLY_EXPERT_READS=2`. This run, on the PR branch at
`f5eabc0`, passes `--early-expert-read fitted` with that variable unset, so
the count comes from `RuntimeConfiguration.defaultEarlyExpertReadsPerLayer`.

| | 2026-11-30, env 2 (`…-11-30-…/runs/pair1/`) | 2026-12-03, default |
| --- | --- | --- |
| `needed/tok` | 77.45 | 77.45 |
| `loaded-early/tok` | 41.51 | 41.51 |
| `reads/tok` | 58.00 | 58.00 |
| precision | 0.716 | 0.716 |
| stop, new tokens | endOfTurn, 527 | endOfTurn, 527 |
| text SHA-256 | `9c3bd04e…` | `9c3bd04e…` |

Identical, so the default reads two experts per layer, as with the variable.
One read gives 29.00 `reads/tok` on this prompt. The run was on battery
(37%), thermal nominal, memory free 39%; its 4.665 tok/s is not a comparison.
Swap grew from 1.3 to 3.5 GB in use and free disk fell from 5.5 to 3.5 GiB
during the run.
