# Results: one Qwen4 chat filled to 32K on the iPhone 17

Scored against [predictions.md](predictions.md). iPhone 17 (8 GB, iOS 26.6),
Release, Qwen4 format 2.0, 25 i-quant slots, skipping off, context set to
32,768 by `--context-fill-check --fill-context 32768` ([fill.sh](fill.sh)).
Unplugged, battery 55%, Low Power Mode off, thermal `nominal` throughout.

**32K at 25 slots is past this phone's edge.** The first turn's reply ran
for about 80 s with the phone paging hard, then the app stopped logging,
and about four minutes later the phone panicked and restarted: the same APFS
watchdog panic as 37 slots at 8K in real use, at almost the same memory.

## The runs

- **run0** (build at `6b5f7a5`, 21:07 UTC): refused at turn 1 by the app's
  own request check, "expert cache slots must be one of [8, 16, 24, 32]".
  That was a bug from `25588ad`: every Qwen4 turn in the app at the default
  25 slots was refused. Fixed in `d42b26b`, with a test. The model loaded at
  32K (`gpu-alloc` 3,121 MB) and no token was generated.
  Logs: `logs/run0-refused/`.
- **run1** (build at `d42b26b`, 21:10 UTC): loaded at `context=32768
  effective=32768 slots=25`, `gpu-alloc` 3,121 MB. Turn 1 started at
  21:10:18Z. Logs: `logs/run1/` (`fill.log` holds only the context-set and
  loaded lines; the turn never finished, so `app-memory.log` is the record).

## What happened in run1

From `app-memory.log`, 2 s ticks, MB as it writes them:

| UTC | generated | footprint | sys-wired | sys-free | page-ins in the 2 s |
| --- | --- | --- | --- | --- | --- |
| 21:10:18 | 0 (turn start) | 131 | 1,594 | 602 | 0 |
| 21:10:24 | 10 | 2,441 | 5,777 | 70 | 1,163 |
| 21:10:40 | 136 | 2,422 | 5,989 | 73 | 12,596 |
| 21:11:11 | 360 | 2,427 | 5,955 | 95 | 23,012 |
| 21:11:21 | 430 | 2,427 | 6,154 | 69 | 45,859 |
| 21:11:39 | 556 | 2,427 | 6,292 | 38 | 55,861 |
| 21:11:41 | 568 | 2,426 | **6,687** | 47 | 37,798 |

The log ends at 21:11:41Z, with the chat at about 620 tokens of its 32,768 (51 of prompt, 568 generated).
Over the 45 samples while generating, sys-wired had a median of **5,952 MB**,
a max of **6,687 MB**, and was above 5,600 MB in 35 of them; sys-free fell to
38 MB. The app's own memory did not move: footprint 2.42–2.43 GB and
`gpu-alloc` 4,286 MB from the first prefill on.

Then, from the panic report (`panic-full`, 22:15:56 local; not committed,
it carries device identifiers):

- The phone slept at 21:15:05Z and woke at 21:15:21Z.
- 21:15:56Z: `busy timeout[0], (60s): multiple entries holding the registry
  busy … 'AppleAPFSMediaBSDClient' … 'AppleAPFSVolumeBSDClient'`, the
  panicked task `watchdogd`. A `ResetCounter` 12 s later records a watchdog
  reset.
- The app is not in the panic's process list, so it had already ended;
  no `JetsamEvent` was written for it.

This is the signature of the 37-slot real-use failure earlier the same day
(`results/benchmark-results-2026-12-20-ios-qwen4-slots-v2/results.md`: app
killed under `proc-thrashing`, then the same APFS watchdog panic after a
sleep and wake, app not running). On paper the two load the same memory:
37 slots at 8K is 1,970 MB of slots and context, 25 slots at 32K is 2,021 MB
(47,628,288 B a slot, 25,344 B a context token).

## Scoring

| # | Prediction | Result | |
| --- | --- | --- | --- |
| 1 | `gpu-alloc` 4,287 MB ±15, constant from the first prefill | **4,286 MB**, constant over every sample | Hit |
| 2 | Peak footprint 2,430–2,560 MB at the fill's end, climbing turn by turn | **2,445 MB**, but reached within 6 s of the first prefill, not climbed to | Number in range, mechanism wrong: the whole 32K KV counts toward the footprint from the first turn |
| 3 | Wired while generating, median 5,450–5,750 MB | **Median 5,952**, max 6,687 | Miss, high |
| 4 | Survives, no kill and no panic (low confidence) | **Panic and restart** during turn 1 | Miss |
| 5 | More than 32,000 tokens in 28–36 turns | About 620 tokens, turn 1 never finished | Miss |
| 6 | Wall tok/s per turn (not scored) | No turn finished | — |

Prediction 3's miss is the warning sign: the 8K fill's max wired was
6,261 MB, and here the median was within 300 MB of that after one minute.
At 8K the same counters showed the bursts were the system's, not the
app's allocations
(`results/validation-results-2026-12-20-ios-memory-counters/results.md`);
at 32K the app holds 622 MB more, and the system's share no longer fits.

## Decisions and follow-ups

- **No rerun.** The logs show the setting as the cause: wired went past every
  earlier max within 80 s of the first reply, at the same load and with the
  same panic as 37 slots at 8K.
- **32K stays offered** behind the combined warning, as the user asked. On
  8 GB phones every slot count at 32K already warns (16 slots at 32K is
  still 194 MB above the tested 25 slots at 8K). Where between 8K and 32K
  25 slots stops holding up is not measured.
- **The fill check's restore was broken:** `--fill-context <old>
  --fill-target 0` set the context, then the run's own `defer` put the 32K
  back. A target of 0 now only sets the context and keeps it. Used after
  this run to put the phone back to 8,192, checked by a second launch.
