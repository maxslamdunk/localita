# Results: whose memory are the wired spikes? (iPhone 17, 2026-12-20)

Diagnostic runs, not speed measurements. The tok/s figures below are wall
figures per turn, prefill included, from a scripted fill, not the
`real-generation-v1` protocol. They are not comparable with the README tables.

## Verdict

**The spikes are not the app's GPU allocations.** `MTLDevice.currentAllocatedSize`
was exactly 3,664 MB through every Qwen4 sample after the first turn's
prefill, every spike included. The graphics ledger was flat at 569 MB. Wired
memory went above 5.6 GB only while the phone was paging: page-ins,
compressions and decompressions together above 500/s. During those windows
iOS compressed the app's own anonymous memory, `internal` fell from 1,328 to
632 MB, and the footprint did not change. Wired never reached 5.6 GB in a
quiet Qwen4 sample (0 of 478).

What does belong to the app is the steady wiring during generation: about
the size of its Metal allocations (3.44 GB against 3.66 GB). No hidden
allocation is left to find, so the brief's step 3, a drill-down into the
app's own allocations, was not triggered.

**Gemma at its defaults runs closer to the limit than Qwen4 at 25 slots.**
Gemma's Metal allocations are 4,509 MB, and its quiet wired level is already
5.5 GB. A third of its samples were above 5.6 GB, and up to 2.35 GB of its
own memory was compressed.

## Setup

- iPhone 17, 8 GB, iOS 26.6.
- Release build of `5cc646f` (counters `4576118`, fill to 8K `5591ee8`,
  tok/s fix `47fde0a`), installed over the app.
- Both runs used `fill.sh`: the app's own chat path, `--context-fill-check
  --fill-target 8000 -AppMemoryLogTickWindow 100000`, with the app's
  settings unchanged. It sends five prompts, then a 1,500-word continuation,
  until the context reaches 8,000 tokens. A `tick` line is written every 2 s
  of every generation.
- Before and after each run, `fill.sh` listed the phone's crash logs:
  JetsamEvent, panic and ResetCounter.
- **Battery: unplugged for both runs** (95% → 85% for Qwen4, 95% → 70% for
  Gemma). Low Power Mode off.
- Thermal: Qwen4 went nominal → serious from turn 2. Gemma went fair →
  serious from turn 3.
- No lock or wake: devicectl cannot lock the phone. Run 1 covered that by
  hand and saw no kill.

| run | model, slots | window (UTC) | turns | context reached | new crash logs |
| --- | --- | --- | --- | --- | --- |
| `qwen4-fill` | Qwen4 2.0, 25 i-quant | 15:15:44–15:33:50 | 9 | 8,191 | none |
| `gemma-fill` | Gemma 4, 24 (after a 5-minute cooldown) | 15:39:34–15:58:30 | 8 | 8,051 | none |

Gemma's fill passed at 8,051 tokens, over the 8,000 target, without filling
the last 141.

## Counters

All MB. "Generating" means `tick` and `generate` lines. "Turn start" means
the `turn-start`/`generate-start` lines, with the GPU idle. From
`analyze.py`.

| | Qwen4, 25 slots | Gemma, 24 slots |
| --- | --- | --- |
| `gpu-alloc` at load | 2,498 | 2,575 |
| `gpu-alloc` from the first turn's prefill on | **3,664, constant** | **4,509, constant** |
| wired at turn start | 1,403–1,601 | 1,400–1,600 |
| wired while generating, median / max | 4,980 / 6,261 | 5,544 / 6,555 |
| generating median − turn-start median | 3,444 | 3,998 |
| samples above 5,600 wired | 40 of 583 | 208 of 607 |
| … of them while quiet (paging ≤ 500/s) | **0** of 478 quiet samples | 161 of 485 quiet samples |
| free, minimum; samples under 100 | 37; 305 | 34; 463 |
| `gfx` (graphics, in the footprint) | 427–571, 569 from turn 1 on | 300–757 |
| `gfx-nofp` (graphics, outside it) | 0–2 | 0–5 |
| `internal` / `compressed` | 598–1,328 / 25–762 | 273–2,464 / 0–2,345 |
| footprint | 1,000–1,876 | 955–3,374 |

`gpu-alloc` grows once, during the first turn's prefill: +1,166 MB for Qwen4
and +1,934 MB for Gemma. That is the expert slots, KV and scratch being
allocated on first use. It then holds to the megabyte through every turn
and every spike.

**Spikes.** Qwen4 had two bursts:

- turn 5 at context ~3.4K, 15:23:04–15:23:36;
- turn 9 at context ~7.4K, 15:32:01–15:33:13.

In each burst:

- page-ins rose from near 0 to 700–24,000/s, and compressions to as much as
  21,000/s;
- wired rose 0.7–1.3 GB above the turn's level;
- iOS moved the app's own memory into the compressor: `internal` fell from
  1,328 to 632 MB and `compressed` rose from 49 to 747 MB;
- `gpu-alloc`, `gfx` and the footprint did not move.

So another process, or the system, wired about 1 GB and squeezed every other
process, the app included. A sandboxed app cannot see which process that
was. Gemma had paging bursts too, the largest in turn 7 (15:53, wired up to
6,555 MB), on top of a wired level already above 5.5 GB.

## Wall tok/s per turn

Prefill included, a scripted fill on battery, mostly at `serious` thermal.
Turn 4 is a one-line reply (38 tokens).

| turn | Qwen4 context | Qwen4 tok/s | Gemma context | Gemma tok/s |
| --- | --- | --- | --- | --- |
| 1 | 0 → 1,049 | 7.67 | 0 → 874 | 7.87 |
| 2 | → 2,042 | 7.60 | → 1,782 | 8.54 |
| 3 | → 3,212 | 7.89 | → 2,716 | 7.82 |
| 4 | → 3,278 | 4.75 | → 2,783 | 4.22 |
| 5 | → 3,908 | 7.67 (a burst) | → 3,405 | 7.75 |
| 6 | → 5,012 | 7.36 | → 5,170 | 7.26 |
| 7 | → 6,115 | 7.51 | → 6,526 | 6.11 (a burst) |
| 8 | → 7,277 | 7.26 | → 8,051 | 5.96 |
| 9 | → 8,191 | 6.76 (a burst) | | |

## Predictions, scored

From [`predictions.md`](predictions.md), committed in `5cc646f` before the
runs.

| # | prediction | result | score |
| --- | --- | --- | --- |
| 1 | `gpu-alloc` flat at 3.3–4.0 GB during Qwen4 generation, < 0.1 GB drift across turns | 3,664 MB constant from turn 1's prefill to the end | **hit.** Not predicted: the +1.17 GB step from load to first use. |
| 2 | generating − idle wired 3.0–4.0 GB, within ±0.6 GB of `gpu-alloc` | 3.44 GB vs 3.66 GB | **hit** |
| 3 | spikes are not the app's allocations (~65%) | `gpu-alloc` unchanged at, and on both sides of, every spike sample | **hit** |
| 4 | at least one sample ≥ 5.6 GB in the scripted fill (~50%) | 40 samples, max 6,261 MB | **hit** |
| 5 | Gemma: `gpu-alloc` 3.9–4.6 GB; median generating wired 5.0–5.4 GB | 4,509 MB; 5,544 MB | **half.** `gpu-alloc` in range; wired 0.14 GB above it |

## What it means

- **Wired alone does not predict a kill.** 25 slots survived 6.26 GB here
  and 6.28 GB in run 1. 37 slots was killed for `proc-thrashing` at 5.99 GB
  wired. What differs is how much memory the app needs uncompressed while
  the phone pages: Qwen4 at 37 slots had 0.57 GB more in Metal allocations.
- **Gemma, the shipped default, already lives where Qwen4 only goes during
  bursts:**
  - its quiet level is 5.5 GB wired;
  - up to 2.3 GB of its memory was compressed;
  - free memory stayed under 100 MB in three quarters of its samples.

  The Qwen4 slot default of 25 is therefore not unusual by this measure.
- **The counters to watch** for a kill margin are free memory and the
  paging rate (page-ins plus compressions per second), alongside `internal`
  being compressed. Wired by itself rises with every other process's
  allocations.

## Files

- `fill.sh`: one fill run.
- `analyze.py`: the figures above. Usage:
  `python3 -I analyze.py <app-memory.log> <from> <to> [--rows]`.
- `logs/qwen4-fill/`, `logs/gemma-fill/`: `fill.log`, the fill check's own
  log, and the phone's `app-memory.log`. For Gemma, also `app-memory.1.log`:
  the log rotated during the first turn, so read both, `.1` first. Container
  paths are redacted to `~`.
- `logs/*.out`: `fill.sh`'s output.
