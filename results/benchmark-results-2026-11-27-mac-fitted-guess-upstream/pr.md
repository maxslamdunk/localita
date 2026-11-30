## Summary

Follows #187. Adds a second prediction for expert prefetch, `fitted`, next to
`router`. Prefetch stays off by default, and Router stays the default prediction
when it is on.

1. **The fitted guess.** `router` scores layer L+1's experts as
   `x_L · W_{L+1}ᵀ`. `fitted` uses `x_L · (W_{L+1} + B_{L+1})ᵀ`, where `B` is a
   per-layer ridge correction fitted offline on routing traces and `W` is the
   model's router, unchanged. It ships for gemma4 as `NextLayerGuess/` (11.1 MB,
   mapped read-only, in the router's 8-bit format so the existing router kernel
   runs it). A model with no fitted file falls back to `router`.
   `--early-expert-read off|router|fitted`; `[early-read …]` names the guess
   that ran.
2. **The app.** Runtime → Expert prefetch gains a **Prediction** picker,
   Router or Fitted. It is saved, needs a reload like the switch, and goes to
   the decode service as `expertPrefetchGuess`. Settings and requests without
   the field keep Router.
3. **Training code and data.** `TURBO_FIELDFARE_ROUTING_TRACE=<dir>` writes a
   research trace (off otherwise). `Scripts/next-layer-guess/` collects traces
   of the seven app prompts (training) and the three benchmark prompts (held
   out), fits, scores, and writes the file. On the M1 that fitted it, they
   reproduce the shipped file byte for byte from this branch (about 27 minutes
   of collection, 20 seconds of fitting). Held-out precision at 16 slots:
   router 0.705, fitted 0.848.
4. **Docs.** Runtime controls, system design, the benchmark guide (the
   off/router comparison gains `fitted`), the issue template, and the
   benchmark page.

## Validation

- `swift build -c release`; Markdown links, SwiftUI macro checks, symlinks;
  the focused suites through `Scripts/test.sh` (guess, prefetcher, trace
  writer, CLI, server, app settings), then the full suite. It passes except 7
  number-format tests in `ConversationContextPresentationTests` and
  `ConversationSidebarPresentationTests`, which this PR does not touch and
  which fail on this Mac's `en_NL` locale ("1 234" for "1,234").
- New tests: the guess loader against the CPU reference through the router
  GEMV, bad headers and sizes, the shipped file found by snapshot hash with a
  matching SHA-256; the trace writer's layout; the app setting through
  settings, the wire format and the decode service.
- Real model: the extended comparison on an 8 GB M1 MacBook Air, below.

## Memory and performance

11.1 MB of read-only mapped file when `fitted` is on; nothing when it is off.

Upstream's [off/router comparison](docs/COMMUNITY_BENCHMARKS.md#optional-speculative-prefetch-comparison),
extended to `fitted`: one release binary, discarded warmups, two measured pairs
in reversed order, 16 slots, benchmark seeds and sampling. 8 GB M1 MacBook Air,
macOS 26.6.1, Swift 6.3.3, `c630106`, on power, thermal nominal.

| Case | off | router | fitted | router vs off | fitted vs router |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short, pair 1 | 3.624 | 4.412 | 4.634 | +21.7% | +5.0% |
| Short, pair 2 | 3.587 | 4.269 | 4.599 | +19.0% | +7.7% |
| Medium, pair 1 | 3.202 | 3.668 | 3.815 | +14.6% | +4.0% |
| Medium, pair 2 | 3.315 | 3.855 | 4.119 | +16.3% | +6.8% |
| Long, pair 1 | 2.971 | 3.590 | 3.798 | +20.8% | +5.8% |
| Long, pair 2 | 2.990 | 3.422 | 3.627 | +14.4% | +6.0% |

Decode tok/s. Output bytes, token counts and `endOfTurn` matched across all
three modes in every case. Precision in `[early-read …]`: router 0.685 / 0.704 /
0.723, fitted 0.831 / 0.843 / 0.870, with the same `needed/tok`. A lid close
interrupted the first medium pair's fitted run (3.552 tok/s, −4.2% against
router), so that pair was rerun the next day; the others ran in one session.

## Remaining limitations

- Measured on one 8 GB M1 here. In October, on five Macs with the earlier
  version of this code, fitted gained +2 to +5% over router on 8 GB Macs and
  little or nothing on 16 GB ones. It has not run on an M5 Pro, where router
  was slower than off; a better guess wastes fewer reads, so it may narrow
  that, but that is untested.
- Fitted on English prompts. In October it beat the router on Russian,
  Chinese and Spanish prompts too; other languages are untested.

- [x] The change does not load a complete checkpoint, shard, or large model
      tensor into Swift heap memory.
- [x] Logs and artifacts contain no credentials, private paths, or model
      weights.
