# Results: Qwen4's i-quant routed prefill on the matrix units

Scored 2026-12-19 against [`predictions.md`](predictions.md), which was
committed first (`4ce0990`). Kernel targets: [`targets.md`](targets.md).

**Verdict.** Long-prompt prefill fell **25.5%**, from 62.74 / 69.92 s (A) to
46.76 / 46.44 s (B). Its GPU wait fell from 36.85 / 38.86 s to 20.75 / 20.72 s.
Reads, decode speed and B's determinism are unchanged. B's mean prefill was
just under the predicted range, and the falsifier (< 45 s) was not reached.

One control missed. Prefill bytes were meant to be identical, but they moved:
−0.15% for long, +0.05% for medium. The cause is that B writes routed outputs
in FP16, which shifts later layers' routing (see below). The medium case is
confounded by thermal and has no A4. The short case and the two profiling
runs did not run.

## Conditions

- **Device and setup:** iPhone 17, 8 GB, iOS 26.6, Release. The Qwen4 harness
  ran `--autorun --qwen4 --qwen4-generate --case <case> --qwen4-context 8192
  --slots 25 --max-new 1024`, with every Qwen4 default and expert skipping off.
  Prompt SHA-256s match the frozen prompts (long `b12e4a71…`).
- **Builds:**
  - A is `adf46b4`, the simple `qwen4_moe_iq_prefill_*` kernels;
  - B is `92df715`, whose code is `c1d39ae` (`qwen4_moe_iq_mpp_*`).

  They were installed over each other by [`ab.sh`](ab.sh), with 5-minute
  cooldowns.
- **Battery and thermal:** the battery went from 45% unplugged to 60% charging.
  It was plugged in between long A4 and medium A1. The harness logs thermal
  state only at the start and end of a run. The long runs were `nominal`
  throughout. Medium A1 went `nominal → fair`, and both medium B runs went
  `fair → serious`. The Qwen4 harness does not log Low Power Mode. The battery
  never went under 25%, so `ab.sh`'s guard never fired.
- **The Jetsam event** (`logs/JetsamEvent-2026-12-19-020736.ips`) is stamped
  02:07:36 local (UTC+1), which is 01:07:36Z.
  - That is 32 s into **long A4** (start 01:07:04Z), during its prefill. It is
    not medium A4, which never started.
  - iOS killed ~100 system daemons for `vm-pageshortage` and one for
    `vm-compressor-thrashing`.
  - TurboFieldfareiOS was the largest process (104,464 pages, ~1.71 GB) and was
    not killed. A4 finished normally, with text byte-identical to A1.
  - The paging probably explains A4's prefill `io_s` of 24.64 s, against
    21.19–21.27 s in the other long runs, and some of its 69.92 s.
- **What ran:**
  - long A1 B2 B3 A4;
  - medium A1 B2 B3;
  - a 64-token B smoke run of the short case, before the A/B.

  Medium A4 did not run. Installing A for it failed with `CoreDeviceError
  3002`, "Connection interrupted", and `ab.sh` stopped, so the short case and
  the profiling runs never started. They were not rerun: the long case scores
  the change, and the phone was needed elsewhere.

## Runs

| Run | battery | prefill_s | prefill io_s | gpu_wait_s | experts | prefill_mib | generated | tok/s | peak, B | thermal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long A1 | 45%/unplugged | 62.74 | 21.27 | 36.85 | 25,857 | 29,243.8 | 628 | 7.618 | 1,917,849,712 | nominal → nominal |
| long B2 | 40%/unplugged | **46.76** | 21.26 | **20.75** | 25,818 | 29,200.4 | 581 | 7.576 | 1,905,938,544 | nominal → nominal |
| long B3 | 40%/unplugged | **46.44** | 21.19 | **20.72** | 25,818 | 29,200.4 | 581 | 7.314 | 1,906,839,664 | nominal → nominal |
| long A4 | 35%/unplugged | 69.92 | 24.64 | 38.86 | 25,857 | 29,243.8 | 628 | 7.518 | 1,918,079,088 | nominal → nominal (Jetsam) |
| medium A1 | 40%/charging | 12.34 | 5.89 | 5.47 | 6,924 | 7,852.8 | 678 | 7.983 | 1,895,682,136 | nominal → fair |
| medium B2 | 55%/charging | 9.16 | 6.04 | 2.26 | 6,925 | 7,856.5 | 669 | 8.002 | 1,888,063,600 | fair → serious |
| medium B3 | 60%/charging | 11.29 | 5.81 | 4.46 | 6,925 | 7,856.5 | 669 | 7.786 | 1,888,522,376 | fair → serious |
| short B smoke (`--max-new 64`) | 45%/unplugged | 8.18 | 3.94 | 3.71 | 4,607 | 5,205.7 | 64 | 7.840 | 1,813,745,752 | nominal |

In every case `missed` equals `experts`.

The generated text was deterministic within each build:

- long A1 and A4 share SHA `5ee187db…`;
- long B2 and B3 share `bf3243bd…`;
- medium B2 and B3 share `4525d84c…`;
- medium A1 is `16035e96…`.

`text-head2`, the first two `text` lines, matched A in both cases: long
`9930aac3…`, medium `0677e583…`.

## Scoring

| Prediction | Predicted | Measured | Score |
| --- | --- | --- | --- |
| Long `prefill_s` | 47–53 (falsified > 55 or < 45) | 46.76, 46.44 | **Missed low by 0.2–0.6 s; falsifier not reached.** −25.5% against A1/A4, −27% against the 12-17 baseline. |
| Long `gpu_wait_s` | 21–27 | 20.75, 20.72 | **Missed low by 0.3 s.** The routed overhang is fully gone. Non-routed GPU work was ~1 s less than the ~22 s assumed. |
| Medium `prefill_s` | 8.0–9.4 | 9.16, 11.29 | **Inconclusive.** B2 in range, B3 out. Both B runs reached `serious`, against A1's `fair`; A1's 12.34 s is itself above the 12-17 baseline (9.27–9.78); A4 is missing. |
| Medium `gpu_wait_s` | 1.5–2.7 | 2.26, 4.46 | **Inconclusive**, for the same reasons. B2 in range. |
| Short `prefill_s` | unchanged ±0.5 s | not run | **Not scored.** The smoke run (8.18 s) is inside the 12-17 A range (5.23–7.71) plus noise, but it is not a paired measurement. |
| Long routed GPU-s, profiled | 2.5–6 (falsified > 8) | not run | **Not scored.** |
| A19 kernel benchmark | ≥ 0.6 TFLOP/s useful | 1.574 (layer-weighted, 32.75 ms per chunk-layer) | **Held.** Target in `targets.md` was ≥ 1.5 / ≤ 34 ms. `bench-a19-mpp.txt`. |
| Peak footprint | −5 to −12 MB | long −11.24 to −11.91 MB (A4−B3, A1−B2), medium −7.16 to −7.62 MB | **Held.** |
| Control: `prefill_mib`, `experts`, `missed` identical | identical | long −0.15% (−39 experts), medium +0.05% (+1), short smoke +0.09% (+5) | **Missed.** See the mechanism below. |
| Control: prefill `io_s` ±1.5 s | unchanged | long B 21.19–21.26 against A1 21.27 (A4 24.64, Jetsam); medium B 5.81–6.04 against 5.89 | **Held.** |
| Control: decode tok/s within ~8–10% | unchanged | long B 7.576 / 7.314 against A 7.618 / 7.518 (−1.6% mean); medium 8.002 / 7.786 against 7.983 | **Held.** |
| Control: B2 = B3 text | byte-identical | identical in long and medium | **Held.** |
| Control: first ~32 tokens match A | `text-head2` equal | equal in long and medium. The whole text diverges at char 135 (19 words) in long and at char 156 (24 words) in medium, roughly 25–35 tokens. | **Held as written** (`text-head2`), at the edge of "~32 tokens". |

## Why prefill bytes moved, and whether the size fits

**The mechanism.** A accumulated each routed expert's output in FP32. B
writes the gate/up activations and the down products through FP16. The routed
FFN output that enters the residual stream therefore differs in its last
bits: about 5×10⁻⁴ relative, the same as the worst activation error in the Mac
kernel tests (4.8×10⁻⁴).

The router of the next layer reads that residual. Wherever two experts' router
logits are closer than the perturbation, the top-8 pick flips. Prefill reads
the union of experts that a chunk's tokens pick in each layer. So a flip
changes bytes only when the expert that enters or leaves is picked by no other
token in that chunk-layer.

**Why the size fits:**

- **The scale is small.** Long prefill reads ~215 of 256 experts in each of
  120 chunk-layers (25,857 total). Each chunk-layer makes 8,192 picks. The net
  change is −39 experts, about 0.3 per chunk-layer. That is the sign of a few
  near-tie flips landing on rarely picked experts, not a systematic change.
- **The direction is random.** Long is −0.15%, medium +0.05%, short +0.09%.
  A kernel bug that dropped or added experts would move all three the same way.
- **The plan is unchanged.** Tile composition is the same in both builds: the
  per-expert byte count is the same (1.131 MiB), and `missed` equals
  `experts` in both.
- **There is a precedent.** Gemma's PF-19 moved prefill routed experts to the
  matrix units with the same FP16 rounding. Its prefill bytes moved by
  −0.15 / +0.07 / +0.05% (`…-11-04-ios-prefill-routed-tensorops/`), the same
  size as here.

**The text difference fits too:**

- Both builds are deterministic, so any A–B difference comes from numerics
  alone.
- The first ~25–35 generated tokens match in both cases. A decision then
  lands on a near tie and the continuations part. The long one continues "The
  full Gemma 4…" in A and "Gemma 4 26B-A4B has…" in B.
- Both continuations stay on topic and in the same structure.
- Decode bytes/token and hit rate differ only by what different text implies:
  154.32 against 153.94 MiB, and 0.6607 against 0.6612.

**What the prediction got wrong.** It treated the prefill bytes as exact for
this change. They are exact only for a change that leaves the numbers fed to
the router untouched. A numerics change in an earlier layer's FFN does not.

## What this changes in the project's model

- **The long-prompt prefill is now reads + non-routed GPU work + CPU.**
  `gpu_wait_s` of 20.7 s against `io_s` of 21.2 s means the remaining GPU wait
  is the non-routed work: attention, DeltaNet, router and shared expert. It is
  ~20.7 s, not the ~22 s assumed.
- The audit's 30–35 s estimate assumed reads and non-routed GPU work overlap.
  They do not: they run in sequence, and the measured 46.5 s confirms it.
- **The next lever for long prefill is the non-routed GPU work.** It is about
  as large as the reads now. Main's TensorOps prefill attention is aimed at
  part of it.

## Files

- `logs/`: harness logs per run, and the Jetsam report.
- `bench-a19-mpp.txt`, `bench-a19-variants.txt`: the A19 kernel benchmarks
  (profiling, not tok/s). `bench-a19-concurrent-suites.txt` is a discarded
  run in which two bench suites shared the GPU.
- `device-kernel-suites.log`: 261 tests in 72 suites passed on the phone, with
  B's kernels.
- `bench-m1-*.txt`: the M1 kernel benchmarks.
