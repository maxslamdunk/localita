# Qwen4-35B-A3B on the iPhone 17: first standard benchmark

This measures where things stand; it tests no change, so it has no prediction. Logs: `short-1.log`,
`short-2.log`, `medium-1.log`, `medium-2.log`. Script: `run.sh`.

## Setup

- iPhone 17 (8 GB), iOS 26.6, Release, branch `qwen4` (uncommitted).
- Model: `unsloth/Qwen4-35B-A3B-MLX-4bit` repacked for the runtime. The resident weights are 8-bit; the
  routed experts are 4/4/5-bit.
- Defaults at this point:
  - one-token GEMV on, 24 slots, LFU with count aging, `F_NOCACHE`;
  - no early read, no expert skipping, no warm-up;
  - prefill chunk 256.
- Harness: `--autorun --qwen4 --qwen4-generate --case <id> --slots 24`, max-new 1024, greedy, no
  thinking.
- Order: short, medium, short, medium, with a 5-minute cooldown between runs.
- State: battery 100%, full; thermal `nominal` at every start and end.
- The prompt hashes match the frozen `real-generation-v1` files. Medium's
  `23add797…` is the hash in Gemma's logs.
- The long case (~3000 tokens) does not fit the v1 context of 2048.

## Results

| run | prompt tok | prefill s | prefill `io` s | prefill GPU wait s | new tok | tok/s | `io` ms/fwd | `cb1-wait` ms/fwd | hit rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short-1 | 74 | 11.59 | 5.69 | 5.72 | 547 | **4.001** | 118.3 | 111.0 | 71.61% |
| short-2 | 74 | 11.62 | 5.75 | 5.70 | 547 | **3.939** | 121.7 | 110.5 | 71.61% |
| medium-1 | 438 | 32.23 | 14.55 | 16.78 | 660 | **3.724** | 130.8 | 117.8 | 68.37% |
| medium-2 | 438 | 32.70 | 15.00 | 16.80 | 660 | **3.727** | 131.7 | 116.6 | 68.37% |

- Each case reproduced its text exactly (short `77acf4a3…`, medium `20ecc3ca…`, SHA-256 of the logged
  text lines), and its hit rate.
- Both ended at end of turn.
- Peak footprint was 2.13 GB (short) and 2.14 GB (medium), plus the 3.03 GB mmapped resident file.
- Decode bytes/token, computed from the hit rate (320 lookups per token × miss rate × 1,900,544 B), is
  164.7 MiB for short and 183.5 MiB for medium.
- Prefill read 4591 and 11,652 experts, every one a miss.

## Against Gemma 4 26B-A4B on the same phone

Gemma's figures are from the in-app benchmark, 2026-11-10 (`MEASUREMENTS.md`). Its defaults then were
the early read, expert skipping at `miss:0.08`, T 0.2, prefill chunk 1024, and layer-at-a-time prefill.

| case | Gemma tok/s | Qwen4 tok/s | Gemma prefill s | Qwen4 prefill s |
| --- | --- | --- | --- | --- |
| short | 7.981 | 3.94–4.00 | 10.2 | 11.6 |
| medium | 7.131 | 3.72–3.73 | 10.0 | 32.2–32.7 |

Not a like-for-like comparison:
- Gemma ran with two decode features Qwen4 lacks: the early read (+17–20% on Gemma) and skipping
  (+18–33%).
- It sampled where Qwen4 decoded greedily.
- Its prefill used the matrix units for routed experts, chunk 1024, and layer-at-a-time prefill.

Even so, the gaps show where the work is.

## Where the time goes

**Decode** spends about 250 ms per token:
- `io` 118–132 ms;
- `cb1-wait` 111–118 ms;
- the rest is encode and the head.

The GPU is busy about 92 ms of each token (the GEMV A/B's profile).

**Prefill** is the larger problem in a chat.
- **Short, 74 tokens: 11.6 s.**
  - 5.7 s of reads: 4591 experts at about 1.24 ms each.
  - 5.7 s of GPU wait. About 3.3 s of that is the first-prefill penalty after a load (see
    `benchmark-results-2026-12-05-ios-qwen4-warm/`), and about 1.5 s is compute.
- **Medium, 438 tokens: 32 s.**
  - 14.6–15.0 s of reads.
  - 16.8 s of GPU wait.
  - The prompt runs as two chunks of 256 and 182. Each chunk reads its own experts for every layer, so
    experts both chunks use are read twice.
  - The GPU time, about 13.5 s without the first-prefill penalty, is about 31 ms per token. The 8-bit
    projections run a scalar T-token matmul, not the matrix units Gemma's prefill uses.

## Levers, in the order they are being tried

1. Warm the resident weights at load, to remove the ~3.3 s first-prefill penalty.
2. The early expert read, for decode `io`.
3. Prefill projections on the matrix units (`qwen4_mpp_int8_affine_f16`).
4. Prefill reads: a larger chunk, or layer-at-a-time across chunks as in Gemma's PF-20.
