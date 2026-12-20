# Predictions: whose memory are the wired spikes? (2026-12-20)

Written before the scored runs. Diagnostic, not a speed change: nothing here
should move tok/s, and no number below is a performance claim.

## The question

In real use at 25 slots (run 1,
`results/validation-results-2026-12-20-ios-qwen4-realuse-25/`), phone-wide
wired sat at ~1.6 GB between turns and 4.9–6.3 GB during Qwen4 generation,
while the app's footprint stayed flat at 1.86–1.90 GB. On paper the app's
GPU working set is about 3.6 GB: resident tensors 1.87 GB, 25 i-quant slots
~1.19 GB, KV and scratch ~0.5 GB. Run 1 reached 6.28 GB, so the spikes carry
about 1 GB more than the paper figure. Are they the app's own GPU
allocations, or wiring by iOS and its driver? Does any counter predict a
kill better than wired? (37 slots was killed for `proc-thrashing` at
5.99 GB wired; 25 survived 6.28 GB.)

## What was added

The app's `app-memory.log` and the harness's memory lines now carry, on every
sample (all MB):

- `gpu-alloc`: `MTLDevice.currentAllocatedSize`;
- from `task_vm_info`: `internal`, `compressed`, the graphics ledger counted
  in the footprint (`gfx`, `gfx-c`), the one that isn't (`gfx-nofp`,
  `gfx-nofp-c`), and `neural`;
- phone-wide paging traffic since the previous sample: `dt`, `d-pageins`,
  `d-pageouts`, `d-compressions`, `d-decompressions`, `d-swapins`,
  `d-swapouts`.

A `tick` line is written every 2 s of each generation, for its first 30 s
by default. These runs widen that to the whole generation with
`-AppMemoryLogTickWindow 100000`.

## Runs

1. **Qwen4, 25 slots**, the app's own chat path (`--context-fill-check
   --fill-target 8000`), filling one chat toward 8K over several turns. The
   app's settings are unchanged (the slot setting's default, 16, gives 25
   i-quant slots). No lock or wake: devicectl cannot lock the phone, so
   that step of real use is not reproduced.
2. **Gemma 4, the app's defaults** (24 slots), the same fill, after a
   5-minute cooldown.

## Predictions

1. **`gpu-alloc` is flat during Qwen4 generation:** 3.3–4.0 GB, varying by
   less than 0.1 GB from the first turn to the last.
2. **Generation wires about the app's GPU allocations:** median wired during
   generation minus wired between turns is 3.0–4.0 GB, within ±0.6 GB of
   `gpu-alloc`.
3. **The spikes are not the app's allocations** (about 65% confident).
   Wherever wired rises 0.6 GB or more above the turn's median, `gpu-alloc`
   is within 0.1 GB of the samples on either side. If so, the extra wiring
   is iOS's: driver residency of the same buffers, or another process.
4. **Spikes recur in the scripted fill:** at least one sample at 5.6 GB or
   more wired (about 50%; run 1 had them in 3 of 5 turns, with a person
   using the phone).
5. **Gemma at 24 slots:** `gpu-alloc` 3.9–4.6 GB (resident 1.35 GB +
   24 × 30 × 3.36 MB slots = 2.42 GB + KV and scratch). Median wired during
   generation 5.0–5.4 GB, the reference figure for Gemma's real use.

## What would falsify them

- `gpu-alloc` jumps 0.3 GB or more together with a wired spike. The spikes
  are then the app's own allocations, and the next step is finding their
  owner in code (prediction 3 wrong).
- `gpu-alloc` grows turn by turn by more than 0.1 GB. Something is allocated
  per turn and kept (prediction 1 wrong).
- Wired during generation exceeds idle by much more than `gpu-alloc`
  (prediction 2 wrong). Something outside the app's Metal allocations is
  being wired.
