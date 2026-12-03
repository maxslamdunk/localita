## Summary

Follows #187. Expert prefetch stays off by default. This PR makes it predict
better and read more when it is on, and says who it is for: Macs with 8 to
16 GB, where it measured faster.

1. **The fitted guess.** `router` scores layer L+1's experts as
   `x_L · W_{L+1}ᵀ`. `fitted` uses `x_L · (W_{L+1} + B_{L+1})ᵀ`, where `B` is a
   per-layer ridge correction fitted offline on routing traces and `W` is the
   model's router, unchanged. It ships for gemma4 as `NextLayerGuess/` (11.1 MB,
   mapped read-only, in the router's 8-bit format so the existing router kernel
   runs it). A model with no fitted file falls back to `router`.
   `--early-expert-read off|router|fitted`; `[early-read …]` names the guess
   that ran.
2. **Two reads per layer when prefetch is on.**
   `RuntimeConfiguration.earlyExpertReadsPerLayer`, default 2;
   `TURBO_FIELDFARE_EARLY_EXPERT_READS` (1–8) still overrides it.
3. **The app.** Runtime → Expert prefetch gains **Prediction** (Fitted, the
   default, or Router) and **Reads per layer** (2, the default, or 1). Both are
   saved, need a reload like the switch, and go to the decode service as
   `expertPrefetchGuess` and `expertPrefetchReadsPerLayer`. The caption under
   the switch is unchanged.
4. **Training code and data.** `TURBO_FIELDFARE_ROUTING_TRACE=<dir>` writes a
   research trace (off otherwise). `Scripts/next-layer-guess/` collects traces
   of the seven app prompts (training) and the three benchmark prompts (held
   out), fits, scores, and writes the file. On the M1 that fitted it, they
   reproduce the shipped file byte for byte from this branch (about 27 minutes
   of collection, 20 seconds of fitting). Held-out precision at 16 slots:
   router 0.705, fitted 0.848.
5. **Docs.** Runtime controls, system design, the README, the benchmark guide
   (the off/router comparison gains `fitted`), the issue template, the
   benchmark page, CACHE-10, the optimization journey, and the implementation
   references.

## Validation

- `swift build -c release`; Markdown links, SwiftUI macro checks, symlinks;
  the focused suites through `Scripts/test.sh` (guess, prefetcher, trace
  writer, CLI, server, app settings), then the full suite. It passes except 7
  number-format tests in `ConversationContextPresentationTests` and
  `ConversationSidebarPresentationTests`, which this PR does not touch and
  which fail on this Mac's `en_NL` locale ("1 234" for "1,234").
- New tests: the guess loader against the CPU reference through the router
  GEMV, bad headers and sizes, the shipped file found by snapshot hash with a
  matching SHA-256; the trace writer's layout; the read count's default and
  override; both app settings through settings, the wire format and the
  decode service, and that changing either needs a reload.
- Real model: the extended comparison and a two-read check on an 8 GB M1 MacBook Air, and October's five-Mac comparison, below.

## Memory and performance

With prefetch on at the defaults: two 3.36 MB staging buffers and 11.1 MB of
read-only mapped file. Nothing when it is off.

The fitted guess is unchanged since October (same file, loader and tests), and
on this branch it reads exactly what it read then: on the M1 below, precision,
`needed/tok`, early reads per token and the generated text all match October's
runs to the last digit. So October's five-Mac comparison, run with the same
guess, still describes it. Decode tok/s, short / medium / long, median change
over the 4 adjacent pairs of each case:

| Mac | fitted vs router | two reads vs one (fitted) | total, off → fitted, two reads |
| --- | --- | --- | --- |
| M1 MacBook Air, 8 GB ([report](https://github.com/maxslamdunk/turbo-fieldfare/issues/5)) | +4.3 / +4.7 / +4.0% | +11.5 / +13.7 / +14.8% | +37 / +42 / +40% |
| M1 MacBook Pro, 8 GB ([report](https://github.com/maxslamdunk/turbo-fieldfare/issues/7)) | +3.8 / +2.3 / +2.4% | +9.8 / +12.6 / +12.6% | +29 / +31 / +29% |
| M1 MacBook Pro, 16 GB ([report](https://github.com/maxslamdunk/turbo-fieldfare/issues/4)) | +0.9 / +1.6 / +1.9% | +4.9 / +2.4 / +3.6% | +37 / +36 / +33% |
| M3 MacBook Air, 16 GB ([report](https://github.com/maxslamdunk/turbo-fieldfare/issues/8)) | +1.3 / +1.7 / −3.3% | +12.3 / +23.8 / +65.8% | +46 / +46 / +67% |
| M4 MacBook Air, 16 GB ([report](https://github.com/maxslamdunk/turbo-fieldfare/issues/9)) | +0.4 / −0.3 / +0.9% | +8.7 / +9.8 / +11.2% | +23 / +21 / +23% |

With the fitted guess, two reads beat one in all 60 pairs. The total column
compares the mean of 4 runs each.

On this branch, the 8 GB M1 MacBook Air with upstream's comparison extended to
three modes (two measured pairs, `c630106`, macOS 26.6.1, Swift 6.3.3):

| Case | off | router | fitted | router vs off | fitted vs router |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short, pair 1 | 3.624 | 4.412 | 4.634 | +21.7% | +5.0% |
| Short, pair 2 | 3.587 | 4.269 | 4.599 | +19.0% | +7.7% |
| Medium, pair 1 | 3.202 | 3.668 | 3.815 | +14.6% | +4.0% |
| Medium, pair 2 | 3.315 | 3.855 | 4.119 | +16.3% | +6.8% |
| Long, pair 1 | 2.971 | 3.590 | 3.798 | +20.8% | +5.8% |
| Long, pair 2 | 2.990 | 3.422 | 3.627 | +14.4% | +6.0% |

Two reads against one with the fitted guess, same Mac and protocol, next day:
+2.9 / +12.5 / +16.8% (pair 1) and +11.2 / +11.2 / +21.6% (pair 2), with
`loaded-early/tok` 41.51 / 42.73 / 44.91 as in October.

Output bytes, token counts and `endOfTurn` matched across every mode in every
case. A lid close interrupted the first medium pair's fitted run (3.552 tok/s,
−4.2% against router), so that pair was rerun the next day.

## Remaining limitations

- Prefetch hides SSD reads, so it helps only when the experts come from the
  SSD, that is, when the 12 GiB of expert files don't fit in the OS file cache
  beside everything else in memory. That is why the app says 8 to 16 GB. On
  the 24 GB M5 Pro in the benchmark page, router with one read was 3.4 to
  12.5% slower than off; the file cache there probably serves most misses,
  but nobody has measured how many. Fitted and two reads have not run on a
  Mac with more than 16 GB.
- At one read, the fitted guess gained little on the 16 GB Macs, and nothing
  on the M4 or in the M3's long case (−3.3%). Two reads were faster than one
  in every case on every Mac.
- Every router measurement here and in the benchmark page used one read.
  With Router chosen, the app now reads two per layer, and that pairing has
  not been timed.
- Fitted on English prompts. In October it beat the router on Russian, Chinese
  and Spanish prompts too; other languages are untested.

- [x] The change does not load a complete checkpoint, shard, or large model
      tensor into Swift heap memory.
- [x] Logs and artifacts contain no credentials, private paths, or model
      weights.
