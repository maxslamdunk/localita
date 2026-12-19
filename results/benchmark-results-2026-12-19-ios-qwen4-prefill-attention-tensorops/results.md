# Results: Qwen4 prefill attention on the TensorOps kernel (head dim 256)

Scored 2026-12-19 against `predictions.md` (committed at `edececd`, before
any run). Code at `d4b6283`: one Release build with a runtime switch,
**A** = `--qwen4-tiled-attention` (the old kernel), **B** = default
(TensorOps). iPhone 17, 8 GB, iOS 26.6, expert skipping off,
`--autorun --qwen4 --qwen4-generate --qwen4-context 8192 --slots 25
--max-new 1024`, unplugged, battery 95% → 85%, no Low Power Mode.

## Verdict

**Kept as the default.** Long prefill −4.3 s (−9.3%), at the low end of the
predicted −4 to −7.5 s; `fa-attn` GPU time 12.17 → 8.10 s, inside the
predicted 6–9 s. No falsifier tripped. The saving is smaller than the
kernel's own speedup suggests because the sparse third chunk, which this
change does not touch, now holds most of the attention time (below).

## Long-synthesis, A B B A (2,951 tokens, 3 chunks)

| | A1 | B2 | B3 | A4 |
| --- | --- | --- | --- | --- |
| Prefill s | 47.15 | 42.20 | 42.11 | 45.78 |
| Prefill `gpu_wait` s | 20.93 | 16.58 | 16.70 | 20.48 |
| Prefill `io` s | 21.79 | 21.15 | 21.05 | 20.95 |
| Prefill MiB | 29,200.4 | 29,230.3 | 29,230.3 | 29,200.4 |
| Generated tokens | 581 | 668 | 668 | 581 |
| Decode tok/s | 7.754 | 7.398 | 7.434 | 7.761 |
| Hit rate | 0.6612 | 0.6633 | 0.6633 | 0.6612 |
| Thermal | nominal | nominal | nominal | nominal |
| Battery | 95% | 90% | 90% | 90% |

- **Prefill:** mean A 46.47 s, mean B 42.16 s: **−4.31 s (−9.3%)**. B2 and
  B3 agree within 0.1 s. The whole saving is in `gpu_wait` (−4.07 s); `io` is
  flat, as expected for a GPU-only change.
- **Prefill bytes: +0.10%** (29,200.4 → 29,230.3 MiB), inside the ±0.5%
  control. The TensorOps kernel reduces in a different order, so hidden
  states shift by FP16 rounding and a few later routing decisions flip; 4a saw
  the same mechanism at −0.15%.
- **Text:** each arm repeated its own text exactly (A `bf3243bd…`, B
  `e8d2efc2…`); the arms share the first two lines (`text-head2 9930aac3…`)
  and then part, as predicted.
- **Decode tok/s: −4.4%** in B, inside the ±8% noise band, but consistent in
  both B runs. B wrote 87 more tokens (668 against 581) of a different text,
  so its decode runs at longer contexts and over different experts; decode
  kernels are untouched. Recorded as unresolved noise, not zero.

## Profiling pair (labelled profiling; not speed figures)

`--qwen4-gpu-profile`, long, A then B, no cooldown (thermal stayed nominal;
B ended at `fair`).

| GPU seconds | A | B | Δ |
| --- | --- | --- | --- |
| `fa-attn` (30 buffers: 10 layers × 3 chunks) | 12.169 | 8.102 | −4.067 |
| `routed` | 4.745 | 4.739 | 0 |
| `deltanet` | 2.737 | 2.737 | 0 |
| `router` | 2.415 | 2.441 | +0.03 |
| `fa-qkv` | 0.434 | 0.434 | 0 |
| prefill total | 24.743 | 20.697 | −4.046 |

Every other phase is unchanged to the millisecond, so the GPU did not run at
a different speed between the two runs, and the whole delta is `fa-attn`.
The wall saving (−4.31 s) matches the GPU saving (−4.07 s) nearly 1:1, as
the mechanism said (prefill attention sits before the router, not under a
read).

### Why −4 s and not more

The profile does not split `fa-attn` by chunk, so this is inferred. If the
dense chunks run *k*× faster on TensorOps and the sparse chunk is unchanged,
then dense + sparse = 12.17 s and dense/*k* + sparse = 8.10 s. For *k* = 4
to 10, the dense part was 4.5–5.4 s and the **sparse third chunk is 6.7–7.6
s**, now 83–94% of the remaining attention time. The prediction assumed the
dense share was 40–60% of a 13.5 s total; it was 37–45% of 12.2 s. The next
lever on long-prompt prefill attention is the sparse kernel
(`qwen4_attn_prefill_sparse`), not this one. A per-chunk GPU split would
confirm the inference.

## Medium: skipped on purpose

Medium-review is one 438-token dense chunk whose prefill attention is about
0.3 s (predicted gain −0.1 to −0.4 s, inside run-to-run noise). It could not
show the effect, and long already answered the question with exact byte
counts, so the medium A B B A was stopped before it started, under the
control chat's A/B-sizing rule of 2026-12-19.

## Layer check (`--qwen4-check qwen4-dumps-v1`, both arms)

| | A (tiled) | B (TensorOps) |
| --- | --- | --- |
| Prefill top-1 | 2/4 | 2/4 |
| Decode teacher-forced top-1 | 87/96 | 85/96 |
| Router overlap | 0.8758 | 0.8751 |
| Worst layer rel | 0.779 @ 23 | 0.779 @ 23 |

Unchanged within the stated bound (decode within 3). The prediction quoted
the check's level as 4/4 and 92/96; that was stale, from before the IQ
experts (85/96 and 2/4 since 2026-12-12). The control that matters is A
against B of the same check, and it holds.

## Device kernel suites

263 tests in 72 suites passed on the A19, including the ten head-dim-256
cases against the CPU reference and the check that Qwen4's prefill selects
the hd256 TensorOps pipeline (`logs/device-kernel-suites.log`). The first
attempt lost the test runner before launch; the rerun from the same build
passed.

## Scored against the prediction

| Prediction | Result | |
| --- | --- | --- |
| `fa-attn` 13.5 → 6–9 s | 12.17 → 8.10 s | hit (baseline lower) |
| Long wall −4 to −7.5 s | −4.31 s | hit, low end |
| Medium wall −0.1 to −0.4 s | not run (on purpose) | — |
| Decode unchanged ±8% | −4.4% | hit (inside noise) |
| Prefill bytes ±0.5% | +0.10% | hit |
| Text not identical, layer check holds | parts after 2 lines; check holds | hit |
| Other GPU phases unchanged | to the ms | hit |
