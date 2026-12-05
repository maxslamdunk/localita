# Qwen4 expert-cache slots on the iPhone 17: predictions

Written before the runs. A sweep, one run per setting, not an A/B.

## Setup

- iPhone 17 (8 GB), Release, branch `qwen4` (uncommitted), installed Qwen4-35B-A3B (unsloth MLX 4-bit).
- Harness `--autorun --qwen4 --qwen4-generate --max-new 256 --slots N`, greedy, with the default prompt
  ("Explain in three short paragraphs why the sky is blue.", 35 tokens). This is not `real-generation-v1`:
  the Qwen4 harness does not run those prompts yet.
- N = 24 (baseline), 32, 40.

## Baseline, measured 2026-12-05 (24 slots, 128 tokens)

- 3.147 tok/s, which is 318 ms per forward.
  - `io`: 132 ms per forward.
  - `cb1-wait`: 152 ms per forward.
- Hit rate 70.1%. Peak 2.08 GB.

## Predictions

Each slot holds one 1,900,544 B expert in each of the 40 layers, so +8 slots is +0.61 GB.

| | 24 | 32 | 40 |
| --- | --- | --- | --- |
| hit rate | ~70% | 75–79% | 79–84% |
| misses/token (of 320) | ~95 | 67–80 | 51–67 |
| `io` ms/forward | ~130 | 95–115 | 75–100 |
| tok/s change vs 24 | — | +6 to +14% | +11 to +22% |
| peak footprint | 2.08 GB | 2.66–2.75 GB | 3.27–3.36 GB |

- **Mechanism:** a hit is a read that did not happen. `io` scales with misses.
- **Controls:**
  - `cb1-wait` per forward should stay within ±8%.
  - Greedy text should be byte-identical across slot counts, because the cache does not change the math.
- **Falsified if:**
  - the hit rate gains less than 3 points at 32;
  - `io` does not drop with the misses;
  - the text differs;
  - `cb1-wait` rises more than 10%. That would be a sign that the resident 8-bit weights (about 3 GB mmapped) are being evicted from the page cache and faulted back in.
