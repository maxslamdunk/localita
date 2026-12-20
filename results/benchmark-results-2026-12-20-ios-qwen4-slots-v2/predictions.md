# Predictions: Qwen4 expert slots on format 2.0, iPhone 17 (2026-12-20)

Written before any scored run.

## Why re-ask

Phase 7 concluded that format 2.0 frees no room for slots, because the app's
footprint did not move (`../benchmark-results-2026-12-19-ios-qwen4-ista-resident/results.md`,
"What this means"). The earlier Qwen4 kills point at a different limit:

- 2026-12-05: kills at 1.73–2.33 GB of footprint, with phone-wide wired at
  6.31–6.45 GB (`../benchmark-results-2026-12-05-ios-qwen4-slots16/results.md`);
- 2026-12-13: `short-B2` killed at token 128.

Both were killed for `vm-pageshortage` or `proc-thrashing`. iOS wires the
resident `MTLBuffer`s while the GPU reads them, so the binding limit is
phone-wide wired and free memory, not the app's footprint. Format 2.0 cut
`sys-wired` by about 0.67 GB (median 5,780 → 5,109 MB in Phase 7).

## Units and setup

- **Slots are the harness's `--slots`: i-quant expert slots per layer,** taken
  literally. The app's setting counts the memory of the old affine slots; its
  16 becomes 25 i-quant slots on the iPhone 17 (`Qwen4Model.iqSlots`).
- **One i-quant slot over 40 layers is ~48 MB,** from 16 → 25 slots costing
  +434 MB of peak footprint (`../benchmark-results-2026-12-10-ios-qwen4-iq-experts/results.md`).
  So each step of 4 slots costs about +0.19 GB.
- **The build:** main plus a harness change that logs Low Power Mode on the
  prompt line, Release.
- **The model:** the in-app-updated format 2.0 install.
- **The settings:** expert skipping off, context 8,192, early reads 2 with
  the fitted guess, keep-alive on, max-new 1024.
- **The cases:** short-explanation and long-synthesis.

## The baseline: 25 slots, format 2.0

From Phase 7's B2/B3 runs and today's three short runs:

| | short | long |
| --- | --- | --- |
| Hit rate | 72.08% | 66.51% |
| Bytes/token, MiB | 138.80 | 153.29 |
| tok/s | 8.53–8.92 | 6.54 (`serious`), 7.50 (`fair`) |
| `io`, ms/token | 47–49 | 62–71 |
| Peak footprint, GB | 1.88 | 1.91 |
| `sys-wired`, MB | 4,830–5,231 | 5,015–5,160, plus one sample at 6,341 (B2, right after prefill) |

## 1. What moves

The hit-rate fit comes from 16 → 25 slots (miss 38.0 → 28.1%). That gives
miss ∝ slots^−0.68, applied to each case's measured miss rate at 25.

| Slots | Short hit, % | Long hit, % | Short bytes/token, MiB | Long bytes/token, MiB | Short tok/s vs 25 | Long tok/s vs 25 |
| --- | --- | --- | --- | --- | --- | --- |
| 29 | 74.0–75.6 | 68.6–70.6 | 122–134 | 136–149 | +2 to +7% | +2 to +7% |
| 33 | 76.0–77.8 | 71.0–73.4 | 112–128 | 124–145 | +4 to +11% | +5 to +12% |
| 37 | 77.6–79.6 | 72.8–75.6 | 102–122 | 114–140 | +6 to +14% | +7 to +16% |

Each step of 4 slots adds memory:

- **Peak footprint:** +0.17 to +0.21 GB, so 37 slots peaks at 2.40–2.50 GB.
- **Median `sys-wired`:** +0.15 to +0.25 GB, so 37 slots reaches a median of
  5.6–5.9 GB.
- **`available`:** −0.17 to −0.21 GB.

**Kills:** I predict no kill at any step through 37 on a phone with other
apps closed.

**The stop line:** a sample within 0.4 GB of 6.3 GB, so ≥ 5.9 GB. I predict
it is crossed first at **37**, in the long case, at the sample right after
prefill. That sample was B2's 6.34 GB outlier at 25, so a single outlier
could stop the sweep earlier, at 29 or 33. If that happens, it is recorded as
the rule stopping the sweep, not as a kill.

**Where a kill would come:** around a median `sys-wired` of 6.2–6.4 GB, or
about 45–55 slots. That is beyond this sweep.

## 2. Controls

- **Generated text is byte-identical at every slot count,** by SHA over the
  harness's `text` lines: short `613c43db67b4f6fe`, long `e1cedb8cb36706aa`.
  Slots change which experts are read, not what is computed.
- **Prefill bytes stay within ±1%.** Prefill reads each layer's experts once
  over the prompt.
- **Early reads issued per token stay within ±10%.**

## 3. Mechanism

More slots per layer hold more of each layer's 256 experts across tokens. So
fewer routed experts miss and need a foreground read. Decode is
storage-bound: `io` is 41–47% of a token. `io` should fall roughly with the
foreground misses, and the early reads hide part of what is left.

## 4. What would falsify it

- **The hit-rate fit:** a step's hit rate outside its range.
- **The tok/s prediction:** tok/s outside its range at 33 or 37. At 29 the
  range is inside the ~8% noise, so it is not scored there.
- **The cost of a slot:** `sys-wired` or footprint growing more than
  0.3 GB per step.
- **No kill through 37:** a kill or a panic at or below 37.
- **The text control:** any text SHA that differs.

## How the pick is made

- **The pick:** the highest step with no kill, no panic, and every
  `sys-wired` sample ≤ 5.7 GB (0.6 GB margin), in both cases. If an outlier
  sample at the pick's own step breaks that, I fall back one step.
- **Then:** A B B A of the pick against 25 on the long case, and on the short
  case too if the measured long gain is under ~15%.
- **The real-use check:** the pick in the app. Photo picker, switching apps,
  locking mid-generation, and a long chat.
