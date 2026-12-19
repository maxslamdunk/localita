# Predictions: Qwen4 on ISTA's resident tensors (format 2.0), Phase 7

Written 2026-12-19, before the scoring runs, by the coordinator of
`docs/QWEN4_ISTA_MIGRATION.md`. Phase 5's runtime (branch
`worktree-agent-a8395dc7f86023866`) is not merged yet; the runs use main
after that merge, stated in `results.md`.

## Protocol

- iPhone 17, one Release binary, the model folder as the only variable:
  **A** = the 1.x model (no flag), **B** = `--qwen4-folder qwen4-v2`, the 2.0
  model installed beside it on 2026-12-19
  (`results/validation-results-2026-12-19-qwen4-v2-layer-checks/`). Every
  run logs `model-format=`; a run whose line disagrees with its arm is void.
- `--autorun --qwen4 --qwen4-generate --case <case> --qwen4-context 8192
  --slots 25 --max-new 1024`, every other default (expert skipping off for
  Qwen4).
- Under the A/B-sizing rule of 2026-12-19 (expected decode effect under
  ~8%): **long-synthesis A B B A and short-explanation A B B A.** Medium is
  skipped: short (decode-heavy) and long (prefill and context-heavy) bracket
  it. Cooldowns of 5 minutes only if thermal leaves `nominal`. Battery level,
  charging state and thermal state at every run; stop under 25%.
- Profiling runs, if any, are labelled and not quoted as tok/s.

## The memory measure

`phys_footprint` cannot see this change. The resident weights are a
read-only `mmap` wrapped in `MTLBuffer`s, and clean file-backed pages do not
count in the footprint, so `peak=` and `available=` (the jetsam headroom) are
the same for both models. The agent's single 2.0 run already showed it:
footprint 1,851,871,248 against 1,854,509,120 B on 1.x at 128 tokens,
`available` 4.591 against 4.588 GB.

The measures used instead:

1. **Resident bytes, exact:** the harness's `warm mode=read bytes=` line, the
   bytes of resident weights read at load.
2. **Phone-wide wired memory:** `sys-wired` in the `mem` lines at 128 and 256
   tokens, MB. It is phone-wide, so other processes move it; quote the mean
   per arm and its spread.
3. **The jetsam view:** `footprint` and `available` at 128 tokens, as a
   control that should not move.

## What moves

| Metric | Prediction | Basis |
| --- | --- | --- |
| Resident bytes (`warm`) | **2,522,972,160 → 1,873,690,624 B (−649.3 MB, −25.7%)**, exact | The warm read covers the resident tensors only: 1.x's `model_weights.bin` (2.82 GB on the phone) less its 8-bit embedding, which has been read by row since 2026-12-05, against all of 2.0's `model_weights.bin` (its BF16 embedding is a separate file, also read by row). Both figures are in logs already: 1.x at every run since 2026-12-14, 2.0 in the agent's run. The migration doc's −0.57 to −0.60 GB was built from a 1.914 GB estimate; the file came out at 1.874 GB |
| `sys-wired` at 128–256 tokens | **−0.55 to −0.75 GB** (1.x: 5,544–5,733 MB over 8 runs on 2026-12-19) | The GPU wires the buffers it uses; 649 MB fewer of them. One 2.0 run read 4,940–5,023 MB |
| Decode tok/s, long and short | **+3 to +9%** | Decode reads 649 MB less resident weight per token. `cb1-wait` per token: 1.x 57.2 ms (B runs of the attention A/B) against 48.3 ms in one 2.0 run (−9 ms of ~130 ms per token), and the M1 bench put the resident GEMVs at 40.8 against 51.4 ms summed. Storage stays ~85% busy, and the early read overlaps less when cb1 is shorter, so only part of it shows. A slower Q6_K head would pull it down |
| `cb1-wait` per token | **−6 to −12 ms** | As above |
| Prefill wall, long | **−2 to +2 s** (±5%) | Projections are on the matrix units either way; 2.0's MPP kernels ran at 0.98–1.04× the 8-bit floor on the M1. One 2.0 run: 40.98 s against 42.1–42.2 s |

## Controls

- **`footprint` and `available` at 128 tokens: within ±40 MB.** If they drop
  by hundreds of MB, the mechanism above is wrong, and the slots decision
  below changes.
- **Decode bytes/token and hit rate: within ±3%.** Same experts and slots;
  the routing differs because the hidden states do.
- **Prefill bytes: within ±2%,** for the same reason (one 2.0 run: 29,267.5
  against 29,230.3 MiB).
- **Fitted-guess precision: 0.60–0.63** (one 2.0 run: 0.615; 1.x 0.618–0.622).
- **Arm A's text is byte-identical to today's 1.x text.** Phase 5 keeps
  1.x's kernels and arithmetic (the new `_v2` instantiations are separate;
  `-exp(A) * s` equals `-(A * s)` exactly). So long A must log text SHA
  `e8d2efc20453a3aa` (668 tokens), as both TensorOps B runs did on
  `d4b6283` (`results/benchmark-results-2026-12-19-ios-qwen4-prefill-attention-tensorops/`),
  with prefill 29,230.3 MiB and hit rate 0.6633. A different SHA means the
  merge changed the 1.x path, and the A/B stops until that is understood.
- **Generated text: changes.** The weights change. Correctness is Phase 5's
  layer check, not this.
- `model-format=` matches the arm on every run.

## What would falsify it

- Resident bytes other than the two figures above: a loader maps or reads
  something it should not.
- `sys-wired` falling by under 0.4 GB: the GPU wires something other than
  the resident buffers, or 1.x's 8-bit buffers were never all wired.
- Decode slower on 2.0 beyond noise (beyond −3%): a 2.0 GEMV, most likely
  the Q6_K head, is slower on the A19 than the M1 bench suggested.
- `footprint` or `available` moving by more than 40 MB.

## What it means for the decision after Phase 7

The migration doc framed Phase 7's end as "spend the 0.57 GB on slots (25 →
37) or keep it as headroom". If the controls hold, that framing is wrong: the
saving is in phone-wide wired and file-backed memory, not in the footprint
that the jetsam limit counts, while every extra slot is anonymous memory
that the footprint does count (47,628,288 B per slot over 40 layers). So 12
more slots would cost about 0.57 GB of footprint against the same limit as
today, and the saving would only make the rest of the phone roomier. The
question for the user becomes whether to spend footprint headroom on slots at
all, measured on its own.
