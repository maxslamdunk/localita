# Qwen4 decode: the GPU idles during expert reads — results

iPhone 17 (8 GB), iOS 26.6. Commit `c3c14d5` plus uncommitted work.

## Why this was measured

- **The question:** why is `cb1-wait` about 115 ms per token? The profiled GPU
  work is about 92 ms.
- **The plan:** the user picked two kernel ideas, the routed experts split into
  bit planes and one fused hyper-connection kernel.
- **The finding:** the microbenchmarks below show that neither has much to win,
  and show where the time goes instead.

## Microbenchmarks (`microbench/`)

- **Suite:** `Tests/TurboFieldfare/Core/Kernels/MoE/Qwen4DecodeKernelBench.swift`, run on the phone as:
  ```bash
  TEST_RUNNER_QWEN4_KERNEL_BENCH=1 xcodebuild test -project iOS/TurboFieldfareiOS.xcodeproj \
    -scheme TurboFieldfareiOS -destination 'id=<udid>' \
    -only-testing:TurboFieldfareiOSTests/Qwen4DecodeKernelBench
  ```
- **Build and data:** Debug test bundle, random weights.
- **What it measures:** GPU time from `gpuStartTime`/`gpuEndTime`, and CPU wait
  from the commit to `waitUntilCompleted` returning.

### The kernels are near the memory roofline

All from `microbench/phone3.txt`:

| work | µs | GB/s |
| --- | --- | --- |
| routed, 8 experts, both phases, back to back | 243 | 62.5 |
| GEMV, DeltaNet qkv, 8192×2048 | 316 | 56.5 |
| GEMV, DeltaNet out, 2048×4096 | 157 | 56.8 |
| hyper-connection, all of it | 82 | 55.0 |

- **No kernel has more than about 10% to win from its bytes.** About 62 GB/s
  is the best any of them reached.
- **A dispatch in its own encoder costs 1.5 µs.** At a few hundred dispatches
  per token, that is under 1 ms.
- **Bit-plane split:** the routed experts are already at the roofline, so it
  has no headroom.
- **Fused hyper-connection kernel:** the whole block is 82 µs per layer, so
  fusing it saves little.

### Idle gaps make the next GPU work slow (`phone3.txt`)

The routed work's GPU time after an idle gap of a given length:

| gap | median µs | p10 | p90 |
| --- | --- | --- | --- |
| 0 | 206 | 150 | 249 |
| 500 µs | 163 | 151 | 326 |
| 2 ms | 659 | 589 | 832 |
| 5 ms | 648 | 587 | 859 |

- **Handoff after a 2 ms gap:** a small command buffer took 540–640 µs longer
  than its GPU time. This held whether the CPU waited, spun on the status, used
  a completion handler, or spun on a shared event.
- **The cost of the gap:** after 2 ms or more idle, the same work runs about
  3–4× slower.
- **Why decode is exposed:** every decode layer leaves the GPU idle for its
  ~3 ms of `io`.

### A spinning simdgroup keeps it fast

The setup:

- A spin kernel is committed.
- The CPU sleeps 3 ms, standing in for `io`.
- The CPU sets the flag and commits the routed work.
- The routed work completes.

One run per variant:

| variant | CPU wait median µs | routed GPU µs | spin iterations |
| --- | --- | --- | --- |
| no spin (`phone5-volatile.txt`) | 1,574 | 872 | — |
| atomic relaxed load (`phone4.txt`) | 22,507 | 194 | 200,000 (ran out) |
| atomic RMW (`phone5-rmw.txt`) | 3,405 | 189 | 50,000 (ran out) |
| **`volatile` read** (`phone5-volatile.txt`) | **370** | **202** | 43,336 |
| `volatile` read, work gated on a shared event | 336 | 203 | 43,242 |

- **The flag:** only the `volatile` read saw the CPU's write while the kernel
  ran. The atomic variants kept the GPU fast, but ran to their bound.
- **The gain:** with the spin, the CPU waits about 1.2 ms less per routed
  buffer.
- **On the M1:** the `volatile` read never sees the release, with or without a
  device-scope fence. `GPUKeepAliveTests.releaseWhileRunningIsSeen` therefore
  runs on Apple10 only.

### When the spin sees its release

The production kernel `gpu_keepalive_spin` reads the flag through `volatile`,
as the benchmark kernel does. Inside the benchmark loop it behaves the same:
median 43,644 iterations, with one spin in 120 running to the 50,000 bound.

Alone, in `GPUKeepAliveTests`, it never saw the release. Probes on the phone,
each releasing 2–3 ms after the spin started, with the bound at 200,000:

| after the release | spins that saw it |
| --- | --- |
| nothing committed | 0 of 30 |
| a 16-byte fill, or a grid of compute that reads nothing | 0 of 3 each |
| a 1 MB copy | 3 of 4 |
| a 64 MB copy | 4 of 4 |
| 8 routed experts (the benchmark loop) | 119 of 120 |

None of these made a difference:

- MSL 3.1, 4.0 or the default;
- a `const` or non-`const` flag;
- flag and count in one buffer or in two;
- a write-combined or untracked flag buffer.

What follows from this:

- **What makes the write visible:** memory-moving work committed after the
  release. The likeliest reading is that the spin reads a GPU cache line the
  CPU's write does not update, until other traffic evicts it.
- **The next buffer runs alongside the spin:** its `gpuStartTime` came up to
  16 ms before the spin's `gpuEndTime`.
- **But it completes after the spin:** `waitUntilCompleted` returns only once
  the spin has ended.
- **The cost of a miss:** the runner's wait stalls until the spin's bound.
- **Why decode should be safe:** its next buffer is the routed experts plus the
  next layer's `cb1`, tens of MB. The runner turns the keep-alive off after
  three misses in a row.
- **On the M1:** a 64 MB copy behind the release still gave 0 of 8.

### Device kernel suites

All pass on the phone: 228 tests in 63 suites, Debug, with the final kernel
(`device-kernel-suites.txt`).

## Decode smoke run on the real model (`smoke/`, n = 1, not a speed figure)

- **Harness:** `--autorun --qwen4 --qwen4-generate --case short-explanation
  --slots 16 --max-new 48`, Release, keep-alive on, then off.
- **Conditions:** thermal `fair` throughout, battery 20%, unplugged.

| | off | on |
| --- | --- | --- |
| tok/s | 4.031 | 4.381 |
| `cb1-wait`, ms/token | 110.8 | 59.4 |
| `io`, ms/token | 115.8 | 142.9 |
| hit rate | 60.05% | 60.05% |
| decode bytes/token | 304.46 MiB | 304.46 MiB |
| text SHA-256 | `a349d05d…` | `a349d05d…` |
| spins, run out | — | 1,920, 3 |

- **Controls:** text, hit rate and bytes are identical.
- **`cb1-wait`** fell by about half.
- **`io` rose by 23%,** which the prediction did not expect. Candidates, not yet
  separated:
  - a power budget shared between the CPU and the busy GPU;
  - thermal;
  - noise over 48 tokens.
- **Prefill:** the "on" run went first after the install, and its prefill took
  10.09 s against 6.86 s. The spin does not run in prefill.

## First A/B, stopped: the single spin turned itself off (`ab-single-spin/`)

2026-12-07, Release, thermal nominal, charging (45% then 55%).

| run | tok/s | `io` s | `cb1-wait` s | spins, run out |
| --- | --- | --- | --- | --- |
| `short-off-1` | 3.921 | 61.90 | 59.31 | — |
| `short-on-1` | 3.846 | 64.77 | 57.91 | 1,870, 10 |

- **What happened:** in `short-on-1` spins ran to their 14 ms bound three in a
  row about 46 tokens in (1,870 spins at 40 per token). The runner turned the
  keep-alive off for the remaining ~478 tokens, so the run is mostly "off".
- **Scored:** prediction 4 ("`disabled_by_run_out` is false") failed. Text,
  hit rate (62.04%) and bytes/token (293.70 MiB) matched.
- **Why it stopped:** a miss in a row means the next buffer did not bring the
  release into view for three layers. A likely cause is the GPU not running
  the next buffer alongside the spin for a while, but this was not separated.
- **What changed:** the A/B was stopped. Decode now runs a chain of short
  spins, so a miss costs one ~0.5 ms link, and the turn-off is gone
  (`predictions.md`, amendment).

## The chain, smoke run (`smoke/smoke-chain-on.log`, n = 1, not a speed figure)

Same harness as the first smoke run, 48 tokens, thermal nominal, battery 65%
and charging. Compared with the first smoke run's "off" (thermal `fair`):

| | off (first smoke) | chain on |
| --- | --- | --- |
| tok/s | 4.031 | 4.470 |
| `cb1-wait`, ms/token | 110.8 | 59.6 |
| `io`, ms/token | 115.8 | 140.4 |
| hit rate | 60.05% | 60.05% |
| decode bytes/token | 304.46 MiB | 304.46 MiB |
| text SHA-256 | `a349d05d…` | `a349d05d…` |

- **Windows:** 1,920 (40 per token), 9,677 links (5.0 per window). 362 last
  links (19%) ran to their bound instead of seeing the release.
- **`io` rose again** (+21%), as in the single-spin smoke run, so it comes with
  the shorter `cb1-wait`, not with long spins. The probe below tests the
  early read as the cause.

## Probe: why `io` rises (`probe-no-early-read/`, n = 1, not a speed figure)

`short-explanation`, 48 tokens, `--qwen4-early-read 0`, off then on, 5-minute
cooldowns, thermal nominal, battery 70% and 75%, charging.

| | off | on |
| --- | --- | --- |
| tok/s | 3.403 | 4.265 |
| `io`, ms/token | 162.7 | 160.8 |
| `cb1-wait`, ms/token | 112.9 | 58.1 |
| hit rate | 60.05% | 60.05% |
| decode bytes/token | 231.70 MiB | 231.70 MiB |
| text SHA-256 | `a349d05d…` | `a349d05d…` |

- **Scored:** the prediction held. With early reads off, `io` moved −1.2%,
  inside 5%, and `cb1-wait` fell 54.8 ms per token.
- **So `io` rises because of the early read.** It runs on storage during the
  next layer's `cb1-wait`. With that wait halved, the next layer's own reads
  queue behind it.
- **The two compete for the same idle storage time.** In the smoke and probe
  runs together, the early read was worth +18% without the keep-alive
  (3.403 → 4.031) and +5% with it (4.265 → 4.470). The keep-alive was worth
  +25% without the early read and +11% with it. These are separate n = 1
  runs, so they are a direction, not figures.
- **Windows:** 1,920, 10,261 links (5.3 per window), 450 last links ran out.

## Decode A/B on the real model (`ab/`)

2026-12-07, Release, the chain of short spins, `run-ab.sh`: off, on, on, off
per case, 5-minute cooldowns, greedy, max-new 1024, 16 slots. Battery 80% →
100%, charging throughout. Per-token figures are per generated token.

| run | tok/s | `io` ms/token | `cb1-wait` ms/token | thermal | links / window | last link ran out |
| --- | --- | --- | --- | --- | --- | --- |
| `short-off-1` | 4.041 | 112.2 | 112.5 | nominal → nominal | — | — |
| `short-on-1` | 4.154 | 148.1 | 59.9 | nominal → nominal | 5.54 | 19.3% |
| `short-on-2` | 4.698 | 130.6 | 58.8 | nominal → nominal | 4.78 | 15.0% |
| `short-off-2` | 3.884 | 119.7 | 113.0 | nominal → nominal | — | — |
| `medium-off-1` | 3.715 | 125.8 | 118.6 | nominal → nominal | — | — |
| `medium-on-1` | 4.415 | 140.9 | 61.1 | nominal → fair | 5.10 | 17.7% |
| `medium-on-2` | 4.327 | 145.0 | 60.3 | nominal → fair | 5.26 | 15.7% |
| `medium-off-2` | 3.698 | 126.9 | 118.7 | nominal → nominal | — | — |

Means, off → on:

| case | tok/s | `cb1-wait` ms/token | `io` ms/token |
| --- | --- | --- | --- |
| short (524 tokens) | 3.963 → 4.426 (**+11.7%**) | 112.8 → 59.4 (**−53.4**) | 116.0 → 139.4 (**+20.2%**) |
| medium (714 tokens) | 3.707 → 4.371 (**+17.9%**) | 118.7 → 60.7 (**−58.0**) | 126.4 → 143.0 (**+13.1%**) |

**Controls, all held:**

- text SHA-256 identical within each case, `ad431fad…` (short) and
  `e870dcf7…` (medium);
- hit rate 62.04% and 59.23%;
- decode bytes/token 293.70 and 304.35 MiB;
- prefill bytes 8,366.5 and 12,551.6 MiB.

Prefill time varied (medium 11.55–14.99 s) at identical bytes, which is the
usual thermal and storage noise; the spin does not run in prefill.

### Scoring the predictions

| # | predicted | measured | verdict |
| --- | --- | --- | --- |
| 1 | `cb1-wait` −20 to −50 ms/token | −53.4 / −58.0 | **Missed, by being larger.** About −1.4 ms per layer, more than the microbenchmark's −1.15 ms: the real buffer's whole ~2.3 ms of GPU work had been running slowed, not only its first part. |
| 2 | tok/s +8 to +25% | +11.7 / +17.9% | **Hit.** |
| 3 | `io` within ±5% | +20.2 / +13.1% | **Missed,** and the falsifier "`io` rises by more than 10%" fired in both cases. It did not eat the gain. The probe above shows why: the early read now spills into `io`. |
| 4 (amended) | 40 windows per token, 4–10 links per window | 40 exactly; 4.78–5.54 | **Hit.** 15–19% of last links ran out, each costing at most one link. |
| controls | text, hit rate, bytes identical | identical | **Held.** |

The single long spin had already failed prediction 4 as first written (it
turned itself off).

### What it means

- **The keep-alive works:** with output unchanged it gives +11.7% (short) and
  +17.9% (medium) tok/s on the iPhone 17.
- **Half of the saved time comes back as `io`.** `cb1-wait` fell 53–58 ms per
  token, but tok/s rose by only 26–41 ms per token, because the early read
  now overlaps less.
- **Storage is now the bottleneck.** The early read and the keep-alive both
  win by using time when storage would otherwise wait on the GPU, and the
  keep-alive takes most of that time away.
- **The risk that showed up:** both medium "on" runs ended at thermal `fair`;
  no "off" run did. Over longer chats that could cost some of the gain.
- **Variance:** the two short "on" runs were 13% apart (4.154 vs 4.698), mostly
  in `io` (148.1 vs 130.6 ms/token), at the same `cb1-wait`.

### Not measured

- The long case, which does not fit Qwen4's 2K context.
- Sampling as the app runs it, and multi-turn chats.
- Gemma, whose runner does not have the keep-alive.
- The M1, where the release is never seen and each window would end on its
  last link's bound.
