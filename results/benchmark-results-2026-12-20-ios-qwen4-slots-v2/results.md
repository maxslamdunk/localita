# Results: Qwen4 expert slots on format 2.0, iPhone 17 (2026-12-20)

Scores [`predictions.md`](predictions.md).

## Conditions

- iPhone 17, 8 GB, iOS 26.6.
- Release build at `8f33fa2`: main plus the Low Power Mode log line.
- The model: the in-app-updated format 2.0 install.
- `--autorun --qwen4 --qwen4-generate --case <case> --qwen4-context 8192
  --slots <n> --max-new 1024`, greedy, with expert skipping off, early reads
  2 with the fitted guess, and keep-alive on.
- **Slots are i-quant slots per layer** (the harness's `--slots`). The app's
  setting of 16 is 25 of these.
- Unplugged, Low Power Mode off. Battery 100% → 80% over the session.
- Cooldown 30 s after a run that ended `nominal`, else 300 s.
- After every run, the phone's crash logs were listed for new
  `JetsamEvent` or `panic` files. There were none.
- Scripts: `sweep.sh`, `ab.sh`, `run.sh` and `summarize.py`. Logs are in
  `logs/`.

## The sweep: one run per step

| run | slots | tok/s | hit | bytes/tok MiB | io ms/tok | cb1-wait ms/tok | prefill s | peak GB | sys-wired median / max MB | sys-free min MB | available min GB | thermal end | battery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short-explanation-s29 | 29 | 8.766 | 75.35% | 131.66 | 43.2 | 46.3 | 7.15 | 2.062 | 5248 / 5304 | 69 | 4.38 | nominal | 100%/unplugged |
| short-explanation-s33 | 33 | 9.200 | 78.14% | 125.92 | 37.2 | 46.0 | 4.84 | 2.255 | 5363 / 5426 | 44 | 4.19 | nominal | 100%/unplugged |
| short-explanation-s37 | 37 | 9.729 | 80.54% | 121.11 | 31.6 | 45.9 | 4.80 | 2.449 | 5428 / 5555 | 46 | 3.99 | nominal | 100%/unplugged |
| long-synthesis-s29 | 29 | 8.311 | 70.25% | 144.45 | 51.0 | 48.5 | 41.24 | 2.099 | 5286 / 5300 | 60 | 4.34 | nominal | 100%/unplugged |
| long-synthesis-s33 | 33 | 8.659 | 73.35% | 137.22 | 45.0 | 48.8 | 41.24 | 2.293 | 5299 / 5358 | 50 | 4.15 | fair | 100%/unplugged |
| long-synthesis-s37 | 37 | 8.442 | 76.08% | 131.28 | 44.6 | 48.5 | 41.08 | 2.486 | 5387 / 5458 | 72 | 3.96 | fair | 95%/unplugged |

The 25-slot reference for this table is the A arms of the A B B A below.

- **Text:** identical at every step. Short `613c43db67b4f6fe`, long
  `e1cedb8cb36706aa`.
- **Prefill and early reads unchanged:** prefill bytes were 5,196.6 / 29,267.5
  MiB at every step, and early reads issued per run were identical.
- **No stop:** no step crossed the stop line of a `sys-wired` sample
  ≥ 5,900 MB. The highest sample was **5,555 MB**, at 37, short.

## The pick: 37 slots

37 is the highest step with every `sys-wired` sample ≤ 5.7 GB in both
cases, which is the committed rule. Its margin to the ~6.3 GB where Qwen4 has
been killed is 0.74 GB at the highest sample.

**Overturned by [the in-app check](#the-in-app-check-37-slots-panicked-the-phone):**
in real use, 37 was killed at 5.99 GB wired and the phone then panicked.

## A B B A: 25 against 37

| | A1 (25) | B2 (37) | B3 (37) | A4 (25) | B mean vs A mean |
| --- | --- | --- | --- | --- | --- |
| long, tok/s | 8.154 | 8.350 | 9.312 | 7.825 | **7.990 → 8.831, +10.5%** |
| short, tok/s | 8.740 | 9.063 | 8.964 | 8.922 | **8.831 → 9.014, +2.1%** |

| run | slots | tok/s | hit | bytes/tok MiB | io ms/tok | cb1-wait ms/tok | prefill s | peak GB | sys-wired median / max MB | sys-free min MB | available min GB | thermal end | battery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ab-long-synthesis-A1 | 25 | 8.154 | 66.51% | 153.29 | 56.1 | 48.4 | 41.10 | 1.906 | 5118 / 5136 | 124 | 4.54 | fair | 95%/unplugged |
| ab-long-synthesis-B2 | 37 | 8.350 | 76.08% | 131.28 | 44.0 | 49.0 | 41.69 | 2.486 | 5431 / 5466 | 49 | 3.96 | fair | 95%/unplugged |
| ab-long-synthesis-B3 | 37 | 9.312 | 76.08% | 131.28 | 38.1 | 48.5 | 41.72 | 2.487 | 5427 / 5488 | 50 | 3.96 | fair | 90%/unplugged |
| ab-long-synthesis-A4 | 25 | 7.825 | 66.51% | 153.29 | 59.9 | 48.2 | 40.89 | 1.906 | 5121 / 5150 | 141 | 4.54 | fair | 90%/unplugged |
| ab-short-explanation-A1 | 25 | 8.740 | 72.08% | 138.80 | 47.4 | 45.5 | 4.88 | 1.877 | 5058 / 5181 | 54 | 4.57 | nominal | 85%/unplugged |
| ab-short-explanation-B2 | 37 | 9.063 | 80.54% | 121.11 | 34.8 | 46.0 | 4.97 | 2.448 | 5402 / 5564 | 47 | 3.99 | fair | 85%/unplugged |
| ab-short-explanation-B3 | 37 | 8.964 | 80.54% | 121.11 | 35.5 | 46.2 | 4.98 | 2.448 | 5411 / 5455 | 51 | 3.99 | nominal | 85%/unplugged |
| ab-short-explanation-A4 | 25 | 8.922 | 72.08% | 138.80 | 45.9 | 45.6 | 4.76 | 1.878 | 5119 / 5157 | 47 | 4.56 | fair | 80%/unplugged |

The long case's gain rests partly on B3, the fastest run; B2 alone was
+4.5% against the A mean. Every run in the A B B A ended `fair` except two
of the short ones, so read the long figure as about +5 to +15%.

## Scoring

| Prediction | Measured | |
| --- | --- | --- |
| Hit rate, short, 29 / 33 / 37: 74.0–75.6 / 76.0–77.8 / 77.6–79.6% | 75.35 / 78.14 / 80.54% | ✓ / ✗ high / ✗ high |
| Hit rate, long, 29 / 33 / 37: 68.6–70.6 / 71.0–73.4 / 72.8–75.6% | 70.25 / 73.35 / 76.08% | ✓ / ✓ / ✗ high |
| Bytes/token, short, 29 / 33 / 37: 122–134 / 112–128 / 102–122 MiB | 131.66 / 125.92 / 121.11 | ✓ / ✓ / ✓ |
| Bytes/token, long, 29 / 33 / 37: 136–149 / 124–145 / 114–140 MiB | 144.45 / 137.22 / 131.28 | ✓ / ✓ / ✓ |
| tok/s at 37 vs 25, short: +6 to +14% | **+2.1%** (A B B A) | ✗ low |
| tok/s at 37 vs 25, long: +7 to +16% | **+10.5%** (A B B A) | ✓ |
| Peak footprint per step of 4: +0.17 to +0.21 GB | +0.19 (25 → 37: 1.877 → 2.448 short, 1.906 → 2.486 long) | ✓ |
| Median `sys-wired` per step of 4: +0.15 to +0.25 GB | **+0.06 to +0.12** (median 5.09 → 5.41 GB, 25 → 37) | ✗ low |
| `available` per step: −0.17 to −0.21 GB | −0.19 (4.57 → 3.99 GB, short) | ✓ |
| No kill or panic through 37 | none | ✓ |
| Stop line (sample ≥ 5.9 GB) first crossed at 37, long | **never crossed**: highest 5,564 MB | ✗ (safe side) |
| Text byte-identical at every slot count | identical in all 14 runs | ✓ |
| Prefill bytes ±1%, early reads ±10% | identical | ✓ |

What the misses say:

- **The hit rate rose faster than the 16 → 25 fit.** At 37 the miss rate is
  0.70× of 25's on short and 0.71× on long, against the fitted 0.77×.
- **Phone-wide wired rose about half as fast as the slot memory.** The
  footprint grew by the full 0.19 GB per step, but `sys-wired` by only
  0.06–0.12. Part of the slot memory seems to come out of what iOS already
  had wired, or not to be wired the whole time; this was not separated.
  The limit therefore moved less than feared.
- **Decode gained much less than the storage time it saved.** At 37, `io`
  fell by 11.5 ms/token on short (47 → 35) and by 17 ms on long (58 → 41).
  `cb1-wait` stayed flat. Yet a token got only ~2 ms faster on short and
  ~12 ms faster on long. So most of the saving reappears in time this
  harness does not split, probably the routed experts' GPU work that the
  reads used to hide. Qwen4 has no `[phase-time …]` breakdown, so this is
  the likely reading, not a measurement.

## The in-app check: 37 slots panicked the phone

**37 is ruled out as a default.** In real use the app was killed for
memory, and three minutes later the phone kernel-panicked and rebooted.

- **The run:** build `e412a90`, launched from the Mac with the never-saved
  `-Qwen4IQSlots 37`, at 13:36:08 local (12:36Z). The app confirmed
  `qwen4-app-slots iq=37` when the Qwen4 chat opened. The user then drove
  the app through the planned steps: photo picker, app switching, lock
  during generation, a long chat. Which step was under way at the kill is
  not known.
  - An earlier launch at 37 (05:06 local) was gone by the time it was
    checked, with no Jetsam or panic report; it had most likely been
    closed without loading Qwen4 (no `qwen4-app-slots` line).
- **13:44:05:** the Mac's console connection to the app dropped.
- **13:44:41, `JetsamEvent`:** the app was killed for `proc-thrashing` as
  the foreground app at **2.56 GB** (156,157 pages). In the same event, 145
  other processes were killed for `proc-thrashing`, 105 for
  `vm-pageshortage` and 12 for `fc-thrashing`. Phone-wide at that moment:
  **wired 5.99 GB, free 36 MB**, file-backed 0.30 GB, compressor 1.38 GB.
  The next largest process was backboardd at 0.29 GB.
  Apple Intelligence's on-device inference service (0.16 GB) was also
  running and was killed too.
- **13:47:19, `panic-full`:** the same panic as the four in
  [`validation-results-2026-12-17-qwen4-phone-panics`](../validation-results-2026-12-17-qwen4-phone-panics/results.md):
  `busy timeout[0], (60s)` with `AppleAPFSMediaBSDClient` and
  `AppleAPFSVolumeBSDClient` holding the registry busy, panicked task
  `watchdogd` (pid 61). Sleep 13:47:10, wake 13:47:13, panic 13:47:19, so
  as on 12-17 the 60 s busy window opened before the sleep. The app was not
  running at the panic. Free 118 MB, wired 1.55 GB at the panic. Boot time
  in the header is 2026-12-17 16:30:37, the previous panic's reboot.
  `ResetCounter` at 13:47:58: watchdog reset.
- The app does not log the harness's `mem` lines, so there is no wired or
  free figure from inside the app before the kill. The Jetsam report's
  figures above are the closest.

### What this says about the harness sweep

- The sweep's highest wired sample at 37 was 5.56 GB; real use reached
  5.99 GB, **at least 0.43 GB more**. The 0.74 GB margin claimed above was
  really under 0.3 GB, and gone under real use.
- The sweep measures the app's own memory per slot well: footprint
  +0.19 GB and wired +0.06–0.12 GB per 4 slots. It cannot see what real
  use adds:
  - **KV growth over a long chat.** The harness runs end at the long
    prompt plus 1,024 new tokens. On 12-17 the 8K fill (1.x, 25 slots)
    grew the footprint 1.88 → 2.48 GB by 6,423 positions.
  - **The rest of the phone:** other apps, the photo picker, Apple
    Intelligence's services, and the UI's own GPU memory.
- So the sweep cannot certify any slot count as safe in real use, 25
  included: the 12-17 panic came at 25 slots, on 1.x, during an 8K fill
  with wired 5.48–5.75 GB.
- 33 would sit about 0.06–0.12 GB of wired below 37, by the sweep's own
  slope: about 5.9 GB in the same situation, inside the zone where every
  kill and panic so far happened. It is not shown safe by this.
- Trusting any count needs a real-use measurement with memory logged from
  inside the app, at 25 first as the baseline.

