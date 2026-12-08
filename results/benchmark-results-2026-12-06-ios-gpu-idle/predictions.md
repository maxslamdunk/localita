# Qwen4 decode: keep the GPU busy during expert reads — predictions

Written before the runs that score the change. The microbenchmarks in
`microbench/` came first and are why the change exists; they are summarised in
`results.md`.

## Change

- **New kernel:** `gpu_keepalive_spin` (`Metal/Primitives/gpu_keepalive.metal`).
  One simdgroup loops until the CPU writes a flag, or a bound of 200,000
  iterations (about 14 ms on the iPhone 17) runs out.
- **In the runner:** in decode (`T == 1`), after each layer's `cb1` wait the
  runner commits a spin. It releases the spin right before it commits the next
  buffer (routed experts plus the next layer's `cb1`). The spin covers the
  expert reads and the CPU's encoding. Three spins in a row that run out turn
  the keep-alive off for the rest of the engine's life.
- **Switch:** `--qwen4-keepalive` in the harness, off by default. One binary.
- **Not changed:** prefill, the reads, the plan, any kernel math.

## Setup

- iPhone 17 (8 GB), iOS 26.6, Release. Commit `c3c14d5` plus this uncommitted
  change.
- Harness `--autorun --qwen4 --qwen4-generate --case <case> --slots 16`. The case
  is `short-explanation` or `medium-review`, with max-new 1024, greedy.
  `long-synthesis` does not fit the 2K context.
- Order off, on, on, off per case, 5-minute cooldown between runs.
- Battery and thermal recorded per run.

## Baseline

The 2026-12-05 defaults benchmark at 16 slots (`MEASUREMENTS.md`):

| case | tok/s | `io` ms/token | `cb1-wait` ms/token |
| --- | --- | --- | --- |
| short | 3.886 | 119.7 | 112.6 |
| medium | 3.834 / 3.738 | 121.6 / 125.3 | 116.4 / 117.7 |

- Profiled GPU time per decode forward is about 92 ms, against about 115 ms of
  `cb1-wait`.
- 40 layers, so `cb1-wait` is about 2.9 ms per layer.

The microbenchmark (8 routed experts, 3 ms of CPU sleep standing in for `io`):

- **GPU left idle:** the CPU waits a median 1.50–1.57 ms for 0.82–0.87 ms of
  GPU time.
- **Spin running:** it waits 0.34–0.37 ms for 0.20 ms of GPU time.

## Predictions

1. **`cb1-wait` per decode token:** −20 to −50 ms in both cases, to about
   65–95 ms. Per layer that is −0.5 to −1.25 ms. The microbenchmark's
   −1.15 ms is the top of that range. The real buffer is longer, about 2.3 ms
   of GPU work, and only its first part runs at the cold clock.
2. **tok/s:** +8 to +25%, from the `cb1-wait` saving over a token of about
   255 ms.
3. **`io` per token:** unchanged, within ±5%. The spin reads one word per
   iteration and should not slow storage or the CPU.
4. **Spins:** 40 per token. `ran_out` is at most 1% of spins, and
   `disabled_by_run_out` is false. The spin sees its release only once the
   next buffer moves memory. The microbenchmark missed 1 in 120 behind
   8 routed experts (see `results.md`), and decode's next buffer moves more.

## Controls (should not move)

- **Generated text:** byte-identical, by SHA-256. Greedy decoding, and the spin
  writes no buffer the model reads.
- **Hit rate and decode bytes/token:** identical. The plan and reads are
  untouched.
- **Prompt and prefill bytes:** identical. The spin does not run in prefill.

## Mechanism

- **Clock-down:** the GPU slows within about 2 ms of idling. Routed work took
  0.16–0.21 ms back to back and 0.65–0.83 ms after a 2–5 ms gap.
- **Slow handoff after idle:** the cost of a small buffer after a 2 ms gap was
  0.54–0.64 ms more than its GPU time.
- **Why the spin helps:** every decode layer idles the GPU for its ~3 ms of
  `io`. A GPU that never idles keeps its clock up and takes the next buffer
  with less delay.

## Risks

- **Power and heat:** the GPU is active through `io`, about 45% of each token,
  where it used to idle. Over about 700 tokens per run, thermal may reach `fair`
  sooner, which costs speed through `io`. Watch thermal per run.
- **A missed release:** the next buffer runs alongside the spin but completes
  only after it. So a spin that misses its release stalls that layer until
  the bound, up to about 14 ms. At 1% of spins that is about 5 ms per token.
  After three misses in a row, the runner turns the keep-alive off.

## What would falsify it

- `cb1-wait` falls by under 10 ms per token in either case.
- Or tok/s gains under 4% in both cases.
- Or the text, hit rate or bytes/token differ between arms.
- Or more than 1% of spins run out.
- Or `io` rises by more than 10%, which would eat the gain.

## Amendment, 2026-12-07: a chain of short spins

Written after the first A/B was stopped and before the runs that score the
new design.

- **What happened:** in the first "on" run (`short-on-1`, in
  `ab-single-spin/`) 10 of 1,870 spins ran to the 200,000 bound. Three did so
  in a row about 46 tokens in, and the runner turned the keep-alive off for
  the rest of the run. That hits prediction 4 ("`disabled_by_run_out` is
  false"), so the single long spin is rejected as it stands. The A/B was
  stopped there; the next runs could not have scored it.
- **The new design:** each decode layer opens a window that runs a chain of
  short spins (`GPUKeepAliveChain`), 7,000 iterations each, about 0.5 ms.
  Each link's completion handler commits the next while the window is open.
  The CPU closes the window, and releases the link in flight, right before it
  commits the next buffer. A link that misses its release stalls that buffer
  by at most about 0.5 ms, which its own ~2 ms of GPU work covers. The
  turn-off after three run-outs is gone.
- **The cost:** a short GPU gap between links, the completion-handler
  handoff. The GPU did not slow after 0.5 ms idle in the microbenchmark.

Predictions 1–3 and the controls stand as written. Prediction 4 becomes:

4. **Windows:** 40 per token. **Links per window:** 4–10, from about 3 ms of
   `io` and encoding per layer over 0.5 ms links. **Last link run out:** not
   predicted; any fraction is bounded by one link.

New risk: each link wakes a CPU thread, about 6 per layer, so ~240 per token.
That could cost `io` some speed; it is inside prediction 3's ±5%.

Falsifiers stand, except "more than 1% of spins run out", which no longer
applies.

## Probe, 2026-12-07: why `io` rises

Written before the probe. Both smoke runs with the keep-alive on had `io`
about 21–23% higher per token than the run without it (`smoke/`), at
identical bytes.

- **Mechanism proposed:** the early expert read runs on storage after a
  layer's own reads, during the next layer's `cb1-wait`. Storage serves one
  read at a time. With `cb1-wait` halved, the early read has not finished
  when the next layer's reads begin, so they queue behind it, and `io` absorbs
  time that used to hide under `cb1-wait`.
- **Prediction:** with early reads off (`--qwen4-early-read 0`), turning the
  keep-alive on moves `io` per token by under 5%, and `cb1-wait` still falls
  by 20 ms or more.
- **What would falsify it:** `io` rises by 10% or more with early reads off.
  The cause would then be something else, such as a power budget shared
  between the busy GPU and the CPU or storage.
- **Setup:** `short-explanation`, max-new 48, off then on, 5-minute cooldown
  before each. A probe (n = 1), not a speed figure.
