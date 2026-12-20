# Results: an autorelease pool per Qwen4 forward (2026-12-20)

Scored against [predictions.md](predictions.md), committed before the runs
(6e8f85b).

## The runs

- **Device and build:** iPhone 17, 8 GB, iOS 26.6. Release build at ae5e451,
  installed over the app.
- **Mode:** two `--qwen4-fill` runs at `--slots 25 --qwen4-context 8192`, the
  app's sampling, seed 1. Pool on first, then off
  (`--qwen4-no-autoreleasepool`), 300 s apart. Both ran until the context
  refused, at 8,191 tokens.
- **Conditions:** charging, Low Power Mode off. Battery 40% (on), 50% (off).
  Thermal `nominal → serious` (on) and `serious → serious` (off).
- **Crash logs:** no new JetsamEvent or panic after either run.
- **Files:** [`fills.sh`](fills.sh) and [`run.sh`](run.sh) ran them;
  [`analyze.py`](analyze.py) scored them. Logs:
  [`logs/fill-pool-on.log`](logs/fill-pool-on.log),
  [`logs/fill-pool-off.log`](logs/fill-pool-off.log).

## Footprint against context

From the per-turn `mem turn=` lines; the slope is least squares over 9 turns,
KV 651 → 8,191 tokens.

| | pool on | pool off |
| --- | --- | --- |
| Slope, GB per 1,000 tokens | **0.0029** | **0.1032** |
| Footprint, turn 0 → turn 8, GB | 1.808 → 1.831 | 1.870 → 2.648 |
| Phone-wide wired at turn 8, MB | 4,874 | 4,905 |
| Phone-wide free at turn 8, MB | 229 | 104 |
| Compressor at turn 8, MB | 288 | 452 |

## Per turn

| Turn | KV | tok/s on | tok/s off | on vs off | Text |
| --- | --- | --- | --- | --- | --- |
| 0 | 651 | 8.009 | 8.228 | −2.7% | identical |
| 1 | 1,182 | 7.593 | 6.960 | +9.1% | identical |
| 2 | 2,267 | 8.009 | 6.898 | +16.1% | identical |
| 3 | 3,306 | 7.609 | 6.640 | +14.6% | identical |
| 4 | 4,345 | 7.507 | 6.557 | +14.5% | identical |
| 5 | 5,080 | 7.379 | 6.244 | +18.2% | identical |
| 6 | 6,118 | 6.879 | 6.015 | +14.4% | identical |
| 7 | 7,157 | 6.492 | 5.739 | +13.1% | identical |
| 8 | 8,191 | 6.159 | 5.553 | +10.9% | identical |

## Scoring

| Prediction | Result | Verdict |
| --- | --- | --- |
| 1. Pool off: slope 0.09–0.12 GB/1K | 0.1032 | **Hit** |
| 2. Pool on: slope ≤ 0.035 GB/1K | 0.0029 | **Hit**, by a wide margin: even below the 0.021 of KV and indexer keys, so their memory does not grow with the context in the footprint (likely counted whole when allocated at load; not checked) |
| 3. End footprint 0.45–0.80 GB lower | 0.817 GB lower | **Miss, just above the range** |
| 4. Wired at the last turn ≥ 0.2 GB lower | 31 MB lower | **Miss** |
| Control: text identical | All 9 turns identical | Held |
| Control: KV per turn identical | Identical | Held |
| Control: tok/s within ±8% | +9 to +18% with the pool on turns 1–8 | **Missed, confounded** |

- **What it shows:**
  - The growth was autoreleased Metal objects. Draining a pool per forward
    removes all of it.
  - The pool-off arm piled up 0.78 GB by 8K tokens, but none of it was wired.
    Phone-wide wired stayed within 31 MB. The held objects are ordinary
    pageable memory: the compressor grew by 164 MB and free memory halved.
  - So on its own the pile-up does not push wired toward the panic zone. It
    does add memory pressure: compression, and less free memory for the rest
    of the phone.
- **The tok/s miss is not a speed claim.**
  - The pool-off arm started at `serious` thermal. The pool-on arm started at
    `nominal` and reached `serious` only during its run.
  - The pool-off arm also ran under heavier compression.
  - Either could explain 9–18%. One run per arm cannot separate them from the
    pool, so no speed effect is claimed.
- **Where the app stands:**
  - The app runs each turn in its own call, so there the pile-up lasted
    within a turn and fell back afterwards.
  - With the pool it no longer builds up within a long reply either.
  - The pool stays on, with no switch in the app.
