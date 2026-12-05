# Qwen4 resident-weight warm-up on the iPhone 17: predictions

Written before the runs.

## The problem

With `--qwen4-repeat 3 --max-new 32` on one loaded model (2026-12-05T010810Z):

| pass | prefill s | prefill GPU wait s | prefill `io` s | experts missed |
| --- | --- | --- | --- | --- |
| 1 | 8.80 | 4.68 | 3.99 | 3157 |
| 2 | 5.44 | 1.42 | 3.93 | 3032 |
| 3 | 5.63 | 1.47 | 4.06 | 3030 |

So the first prompt after a load waits about 3.3 s longer on the GPU, while its reads are unchanged.

- Every run in the GEMV A/B paid it too, 5 minutes after the previous process, with prefill at 8.9–9.4 s.
- So whatever is warm at pass 2 does not survive from one process to the next.

## Two explanations

- **H1, page-in.** `model_weights.bin` (3.03 GB) is mmapped with `POSIX_MADV_RANDOM`, which turns
  read-ahead off. The first pass therefore faults it in one page at a time: 3.03 GB in 3.3 s is
  0.92 GB/s. Under H1 the file cache does not keep the file between processes, which the A/B suggests.
- **H2, GPU mapping.** The cost is the GPU's per-process mapping of the 3 GB no-copy buffer, whether or
  not the pages are in the file cache.

## Change

`Qwen4Engine.warmResidentWeights(_:)`, switched by the harness's `--qwen4-warm none|read|forward`:

- **`read`:** `pread` the file start to end, in 8 MiB chunks, into one scratch buffer. This fills the
  file cache and touches nothing on the GPU.
- **`forward`:** one throwaway token through every layer and the head, then a reset. This pays whatever
  the first prompt pays.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), GEMV on, 24 slots.
- `--autorun --qwen4 --qwen4-generate --max-new 32 --qwen4-repeat 2 --qwen4-warm <mode>`, greedy, the
  default 35-token prompt.
- Order: none, read, forward, forward, read, none, with a 5-minute cooldown between runs.

## Predictions

1. **`read` (H1 holds):**
   - the warm-up takes 1.4–2.6 s (3.03 GB sequential at 1.2–2.2 GB/s);
   - pass 1's prefill GPU wait falls from ~4.7 s to 1.4–1.9 s, within 0.5 s of pass 2;
   - pass 1's prefill falls from ~8.8 s to 5.4–6.1 s.
2. **`forward`:**
   - the warm-up takes 2.5–4.5 s (it pays the faults itself, plus up to 320 expert reads);
   - pass 1's prefill GPU wait is 1.4–1.9 s.
3. **`none`:** reproduces the problem, with pass 1's GPU wait at 4.2–5.2 s.

**Controls:**
- Prefill `io` stays at 3.8–4.3 s in every arm.
- Pass 1 misses all 3157 experts under `none` and `read`. Under `forward` it misses up to 320 fewer,
  since the warm token leaves its experts cached.
- Decode tok/s within ±8% across arms.
- Generated text byte-identical across all arms and passes: the warm-up changes no numerics, and greedy
  output does not depend on the cache.

**Mechanism:** sequential reads with large requests run near the storage's sequential rate, while
faults
through a random-advised mapping run at single-page granularity. Once the pages are in the file cache,
the GPU's faults are soft.

**Falsified if:**
- `read` leaves pass 1's GPU wait above 3.0 s. That would mean the cost is not page-in (H2), and only
  `forward` can help;
- or the text differs between arms.

## Which to ship

If both work, the app takes `read`:

- it costs no expert reads and no GPU work;
- it can be stopped between chunks when a load is cancelled.

If only `forward` works, the app takes `forward`.
