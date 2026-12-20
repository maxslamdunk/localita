# Runtime controls

> **Current, macOS runtime.** This is the authoritative list of controls the Mac
> app, CLI, and local server expose. It is not a closed set — the iOS port will
> add controls (expert-cache sizing against the device memory ceiling, jetsam
> policy); document them here when it does.

The Mac app, CLI, and local server expose generation and runtime controls. The
app keeps them in its fixed right settings pane. FP16 is the fixed KV format.
Generation settings apply to the next turn or request; app load-time settings
require a reload.

## Generation controls

The Mac app and CLI expose these generation controls. The iOS app exposes
temperature, Top-K, Top-P and maximum context in its Settings sheet, with the
same ranges except where a row says otherwise.

**Each model keeps its own settings** (since 2026-12-05,
`AppModelGenerationSettings`): context, slots, the expert-read controls and
sampling. The settings file stores them by model key in `modelSettings`; a
Gemma model's also stay in the top-level fields, so an older file becomes
Gemma's. A model without an entry starts on its profile's defaults
(`AppModelSettingsProfile`), and an entry its model cannot run is dropped on
load. The iOS Settings sheet has a model picker over the downloaded models.
It opens on the model the app is on, and shows only what the picked model
reads. Reset to Defaults resets the picked model, and a new iOS build resets
every model.

| Control | Mac values | CLI flag | Default | Effect |
| --- | --- | --- | --- | --- |
| Maximum response | Automatic | `--max-new` | App: remaining context; CLI: 1,024 tokens | The app can use the context space left after the retained conversation and new turn. The CLI uses its explicit or default `--max-new` limit. |
| Maximum context | 4K, 8K, 16K, 32K, 64K, 128K, 256K, depending on your Mac's RAM and cache settings; **iOS: 4K, 8K** | `--max-context` | CLI and app: 8K; server: 16K | ⚠️ **iOS stops at 8K (2026-09-24).** 16K at 32 slots was killed once for `proc-thrashing` at 4.44 GB and completed once, in the same memory state, so it is not offered. KV pages are committed lazily, so the setting is a ceiling and only tokens held cost memory (`results/benchmark-results-2026-09-24-ios-context/`). Sets the combined capacity for the prompt or conversation and the response. The app shows how much FP16 KV-cache memory each size adds. The server defaults to 16K because agent clients routinely send prompts near 8K. |
| Temperature | 0...2 in 0.05 steps | `--temperature` | 0.2 | `0` is greedy; positive values sample. |
| Top-K | Off or 1...256 | `--top-k` | 64 | Keeps at most K candidates. CLI `0` turns it off. |
| Top-P | Off or 0.01...1 | `--top-p` | 0.95 | Applies nucleus truncation before Top-K and is effective only while Top-K is enabled. |
| Reasoning | Not exposed on macOS; iOS has a status-bar toggle | *(no flag)* | Off | Whether the model reasons on a thought channel before answering. iOS draws that reasoning in grey above the reply as it streams. ⚠️ **The mechanism runs backwards from the obvious reading:** with reasoning *off* the generation prompt ends with an already-closed empty thought block (`<\|channel>thought\n<channel\|>`), which is what makes the model skip to the answer — so enabling it *removes* that suffix and adds a `<\|think\|>` marker to the first system turn. Applies to the next turn and needs no model reload, since it changes only the prompt's tokens. **It costs real latency:** reasoning tokens decode at the same rate as answer tokens, so on a device at single-digit tok/s they are seconds of wait before the first visible word. |

With positive temperature, a CLI Top-P below `1` requires Top-K between `1`
and `256`. To disable both truncation controls, pass `--top-k 0 --top-p 1`.
Generation controls apply to the next request and do not require a model
reload. They are interactive product settings, not the fixed community
benchmark protocol.

## Runtime settings

The CLI and the [local server](OPENAI_SERVER.md) accept these flags with the
same names and values. Their defaults agree except for `--max-context`, which
the server defaults to 16,384 rather than 8,192. The server resolves them before it loads the
model, so an unsupported combination fails immediately with the usage text.

| Control | Mac values | CLI and server flag | Production default | Effect |
| --- | --- | --- | --- | --- |
| Expert-cache slots | 8, 16, 24, 32; **iOS Settings: 16, 24, and 32 on 12 GB phones only** (since 2026-11-10: on the 8 GB iPhone 17 with the early read on, the user saw 32 slower than 24, unmeasured; `DeviceMemory.offersLargeExpertCache`) | `--expert-cache-slots` | **16 on macOS, 24 on iOS** (32 on iOS until 2026-09-24); **the iOS app uses 32 on 12 GB iPhones** since 2026-11-12 (`AppRuntimeOptions.defaultExpertCacheSlots`) | More slots can retain more routed experts and reduce later reads, but values above 16 use more RAM. Chunked prefill requires at least 16 slots. ⚠️ **Slots are per layer**, so the cost is 30 × slots × 3,358,720 B: 16 → 32 is **+1.61 GB**, not a few tens of MB. The default differs by platform because that cost does. On the 8 GB macOS validation host [CACHE-03](experiments/summaries/03-expert-cache-prediction-and-layout.md#cache-03) measured 32 as *actively harmful* — the cache thrashed and decode collapsed to 1.578 tok/s. On the iPhone 17 the same setting measured **+59 / +56 / +34%** with hit rate rising 67.7/64.9/62.3% → 86.5/83.0/80.6% and bytes/token falling 48–58%, at a 3.77 GB peak footprint against a measured 5.60 GB jetsam ceiling; `io` falls monotonically as slots rise there, so the Mac's thrashing failure does not reproduce. Memory-funded speed, not a free win. ⚠️ **The iOS default is 24 since 2026-09-24.** At 32 the chat app rests at about 4.1 GB, and it was killed for `proc-thrashing` with the system photo picker open. At 24 it rests at about 3.3 GB, and the same text-and-two-photos session completed (`results/benchmark-results-2026-09-24-ios-vision-memory/`). 24 measured +37 / +28 / +21% over 16 on 2026-09-16, against +59 / +56 / +34% at 32. |
| Expert-cache policy | LFU | `--expert-cache-policy lfu\|lru` | LFU | Chooses which expert is evicted when the cache is full. |
| Expert-cache count aging | On, off | *(no flag)*; environment `TURBO_FIELDFARE_EXPERT_CACHE_AGING=1\|0`. iOS harness: `--expert-cache-aging`, `--no-expert-cache-aging` | **On, both platforms, since 2026-10-03** (`PreadExpertStreamer.countAgingByDefault`) | With aging, each cache plan multiplies every LFU count by 0.97 before adding 1 for the planned experts, and `RealForwardRunner.reset()` (a new or restored conversation, or a one-shot prompt) zeroes the counts while keeping the resident experts. Without it the counts only grow for as long as the model stays loaded, so a session of several conversations evicts by the first ones' routing. Changes only which experts stay resident, never the arithmetic. In replay at 24 slots: single prompts +0.5 hit-rate points; 11 conversations back to back 66.5% → 75.7% (CACHE-11, `results/research-results-2026-10-03-cache-policy/`). The benchmark protocol starts a fresh process per run and cannot show it; the iOS harness's `--session` mode can. **On the iPhone 17**, a session of 11 prompts back to back went **4.73 → 5.83 tok/s (+23.1%)**, hit rate 67.7% → 75.4%, bytes/token −18.5%, `io` −34.6 ms/forward, with byte-identical output. The first prompt gained 1 point. Prefill bytes rose 6.2%, because the reset comes before prefill (`results/benchmark-results-2026-10-03-ios-expert-cache-aging/`). The Mac's case is replay only: 57.6% → 65.0% at 16 slots. The `runner-ready` line logs `expertCacheAging=`. |
| Prompt prefill | On, off | `--prefill on\|off` | On | On processes known prompt tokens through the chunked prefill path. Off disables that path. |
| Prefill chunk size | 128 | `--prefill-chunk-tokens 32\|64\|128\|256\|auto` on macOS; **iOS also offers 512 and 1024** | 128 on macOS; **the 1024 cap in the iOS chat app** (`ChatSession.prefillChunkTokens`, since `f25f390`); `auto` in the iOS benchmark harness | Sets the number of prompt tokens processed by each chunked-prefill step, and has no effect while prefill is off. Chunks loop outside layers, so each one re-reads that layer's routed experts: fewer, larger chunks read less. A prompt from an empty KV runs layer at a time instead (below), which reads each layer's experts once whatever the chunk size. `auto` picks the smallest size that covers the prompt. On the server `auto` is the cap, 256: a per-request size is the smallest allowed size covering the span, so the cap prefills every prompt in exactly those spans, and the KV ring is sized from the cap either way. Only the prefill scratch is sized from the chunk, at about 137.1 KB per token over a fixed 193 KB up to 256 tokens, so the cap holds about 35.3 MB of it against 17.7 MB at 128, and a per-request size would reallocate it whenever the chosen size moved. On a 7,019-token prompt, 256 measured 16% faster than 128 with byte-identical output. ⚠️ **The shared `RuntimeConfiguration` default is still 128 on every platform** — the iOS benchmark harness leaves the size unset and resolves `auto` once the prompt is tokenized, because `auto` depends on prompt length and so cannot be expressed as a fixed default. The iOS chat app cannot do that, since `RealInferenceSession.run` reads the prefill config before tokenizing, so it pins the cap instead. The cap is a ceiling, so a prompt shorter than one chunk still runs as one chunk and reads the same bytes. On the iPhone 17, 256 over 128 measured prefill bytes −39.6% (medium) and −43.2% (long), prefill time −31.9% / −32.3%, and long-case wall 313.4 → 243.3 s. ⚠️ Chunk count is the dominant term but **not the only one**: per-chunk read volume also grows with chunk size (6,341 → 7,659 MiB/chunk on the medium case), so doubling the size does not halve the bytes, and assuming it does over-predicts the saving by 6–10 points. ⚠️ **The cap is platform-split as of 2026-09-22: 256 on macOS, 1024 on iOS** (`PrefillRuntimeConfig.maxChunkTokens`). Raising it is not free and the cost is **unconditional** — `RealForwardRunner` sizes the KV ring from the static cap, not from the chunk a run selects, so every run on the platform pays it, including decode-only ones and ones that never ask for a large chunk. At 1024 that is **+152.4 MB of ring** (`swaCapacity` goes 1,304 → 2,048 tokens across the 25 sliding-window layers at 4,096 B/token for K and V each) plus **+94.1 MB of scratch** when such a chunk is actually selected, so **+246.5 MB** in total. The phone has the headroom — ~14% of the 1.79 GB between a measured 3.81 GB peak and the 5.60 GB jetsam floor — and the 8 GB macOS validation host does not, which is the whole reason for the split. `KVRingChunkCapTests` pins those bytes; it lives in `Tests/.../Runtime/Configuration/` because that is the directory the iOS test bundle compiles, so the iOS branch actually runs. **Measured on device 2026-09-22** (`results/benchmark-results-2026-09-22-ios-prefill-chunk/`): prefill bytes **−70.6% on the long case** (104,248.91 → 30,605.86 MiB) and **−42.1% on medium** (15,317.34 → 8,875.86), unchanged on short because `auto` resolves a 61-token prompt to 64 either side of the change. Token counts identical, so quality-neutral. Prefill *time* fell 24.6–36.9% across two treatment runs against a 120–121 s baseline — the predicted −35 to −42% missed on the mean (−30.9%), and the spread between two byte-identical runs tracks thermal, so quote the bytes and treat the time as noisy. **Medium now runs in one chunk**, the floor, so no further cap raise can help a prompt of ≤512 tokens. |
| RDADVISE | Off, Default, Bounded, Adaptive | `--rdadvise off\|default\|bounded\|adaptive` | Off | Applies experimental read advice. Its effect depends on the workload; it may help a short decode and slow a long one. |
| Early expert read | On, off | *(no flag)*; environment `TURBO_FIELDFARE_EARLY_EXPERT_READ=off\|next-layer`, `TURBO_FIELDFARE_EARLY_EXPERT_GUESS=router\|<file>`, and `TURBO_FIELDFARE_EARLY_EXPERT_READS=1`–`8`. iOS harness: `--no-early-expert-read`, `--early-expert-read`, `--early-expert-guess router\|<file in Documents>`, `--early-expert-reads <n>`. **iOS Settings › Expert reads › Early reads: Off, 1, 2** (`RuntimeConfiguration.earlyExpertRead` and `earlyExpertReadsPerLayer`; applies on reload; the environment wins; the in-app benchmark always runs the default, and its settings sweep keeps it) | **On, both platforms, since 2026-10-03** (`RuntimeConfiguration.earlyExpertRead`), **one read per layer** | Per layer, guesses one expert the next layer will miss and reads it while storage would otherwise sit idle, into a separate staging buffer. When the next layer does miss it, that read is skipped. **Output is byte-identical and hit rate unchanged either way.** The trade is bytes/token for time: wrong guesses are extra reads. On the iPhone 17 at 24 slots, against off: about **+17–20% tok/s for +11–18% bytes/token** (cross-session; `results/benchmark-results-2026-10-03-ios-fitted-guess/`). The guess comes from a fitted file shipped in the runtime's `NextLayerGuess/` resources, matched to the model by its manifest `sourceSnapshotHash`. gemma4 (`mlx-community/gemma-4-26b-a4b-it-4bit`) and supergemma4 share one file: supergemma4's routers are byte-identical to gemma4's, and gemma4's file scored 0.721 precision@1 on supergemma4 traces against 0.720 for supergemma4's own fit (offline, Mac; `results/research-results-2026-10-04-supergemma4-next-layer-guess/`). Any other model uses the next layer's own router, which on gemma4 is right less often (0.55–0.61 against 0.68–0.75 on the phone) and alone measured +12–15% tok/s. On the phone, supergemma4 with the shared file against its router measured precision 0.530 / 0.555 / 0.597 → 0.657 / 0.698 / 0.746, bytes/token −11.8 to −13.8 MB, and tok/s +2.9% where GPU speed matched (`results/benchmark-results-2026-10-04-ios-supergemma4-guess/`). Costs one 3.36 MB staging buffer per read plus 11.1 MB of mapped file. `TURBO_FIELDFARE_EARLY_EXPERT_READS` reads the next layer's *n* likeliest uncached experts instead of one, best first; other values fall back to 1. On the M1 8 GB two reads beat one by +11.5 / +13.7 / +14.8% (`results/benchmark-results-2026-10-07-early-read-v3/`). On the iPhone 17 two reads are **slower**, −25.9 / −14.6 / −20.7% tok/s at +47 to +57 MB/token, because each wrong second guess costs one full serial read (`results/benchmark-results-2026-10-08-ios-early-read-x2/`); one stays the default on both platforms. Logs: the `[expert-io …]` line ends with `early decode reads/tok=… used/tok=…`, and the iOS harness's `runner-ready` line names the guess, its SHA-256 and `earlyExpertReads=`. |
| Expert reads past the file cache (`F_NOCACHE`) | On, off | *(no flag)*; environment `TURBO_FIELDFARE_EXPERT_READ_NOCACHE=1\|0`. iOS harness: `--expert-read-nocache`, `--expert-read-cached`. **iOS Settings › Expert reads › Skip file cache** (`RuntimeConfiguration.expertReadsBypassFileCache`; applies on reload; the environment wins; the in-app benchmark always runs the default, and its settings sweep keeps it) | **On on iOS since 2026-10-03; off on macOS** (`PreadExpertStreamer.readsBypassFileCacheByDefault`) | Sets `F_NOCACHE` on each layer's expert file, so routed-expert `pread`s skip the OS file cache. Output, bytes/token and hit rate are identical either way. On the iPhone 17, mean time per read fell 0.50–0.67 ms in every case, and tok/s rose +4 to +8% where GPU speed matched (`results/benchmark-results-2026-10-03-ios-expert-read-nocache/`). Off on the Mac, where it measured neutral (IO-03). The iOS harness's `runner-ready` line logs `expertReadNoCache=`. |
| Prefill phase profiling | On, off | *(no flag)*; environment `TURBO_FIELDFARE_PREFILL_PROFILE=1`. iOS harness: `--prefill-profile` | Off | Profiling only. Commits each prefill layer's attention block in five command buffers (QKV projections, QK norm + RoPE + KV write, attention, output projection + norms, router) and waits on each, so the `[prefill-time …]` footer can give each its own GPU time. Adds about 150 waits per chunk, so a profiled run is not a speed measurement. Output is unchanged. Without it the footer still reports CPU-side wall per phase, GPU time per command buffer, and storage-busy time against GPU-busy time. |
| Prefill routed experts on the matrix units | On, off | *(no flag)*; environment `TURBO_FIELDFARE_PREFILL_ROUTED_TENSOROPS=0` turns it off. iOS harness: `--no-routed-tensorops` | **On where the MSL tensor pipelines build** (the iPhone 17 and the M1 both build them) | Ported from zw5/ane-fieldfare (`587953b`). Prefill's routed gate/up and down run as 32×64×32 `matmul2d` tiles of up to 32 same-expert pairs, FP32 accumulation, with FP16 activations carried at a power-of-two scale per pair and 64-row block, in microbatches of up to 2048 pairs. Off, or where the pipelines do not build, the thread-per-row kernels run. Output is not bit-identical; the quality gate is the iOS harness's `--score-endpoints <n>`, which prefills each case's prompt to *n* endpoints and logs each endpoint's NLL of the prompt's own next token and its top 5 (`PrefillEndpointScoring`). On the M1 a 43-token prompt's routed GPU time rose 0.88 → 1.70 s, with greedy text identical: short prompts give each expert too few pairs to fill a tile. On the iPhone 17 (A B B A, `--max-new 32`): long prefill 67.13 → 55.19 s (−17.8%), medium 11.87 → 10.14 s (−14.6%), short +0.73 s on one pair, GPU routed time 23.2 → 4.3 s on long. Text identical over 32 tokens on all three cases. Quality gate in the model's own reply: mean ΔNLL −0.0012 nats, top-1 24/24 (`results/benchmark-results-2026-11-04-ios-prefill-routed-tensorops/`). ⚠️ Place `--score-endpoints` inside a reply (`--score-continuation`): inside the user turn this model's next-token distributions are near degenerate, and the first gate, placed there, failed on noise. |
| Prefill layer at a time across chunks | On, off | *(no flag)*; environment `TURBO_FIELDFARE_PREFILL_LAYER_MAJOR=0` turns it off. iOS harness: `--no-layer-major-prefill` | **On, both platforms** (`PrefillLayerMajorPolicy`) | Applies to a text prompt that starts an empty KV, needs more than one chunk, and has at most 4096 tokens. For each layer, every chunk's attention block and shared expert run in order, then the routed experts, reduce and tail run once over the whole prompt, so each layer's experts are read once rather than once per chunk. KV advances and the prefill commits after the last layer. Prompt-wide rows cost 67,632 B a token (203.91 MB at 3015 tokens, 277.02 MB at the cap), allocated for the prefill and released after it; 5,632 B of that is a second residual buffer, so that a prefill the GPU refused resumes from its unfinished layer rather than from zero. Step 3's measurements below were taken at 62,000 B a token. A prompt after cached tokens keeps chunk by chunk: by the last layer the SWA rings have wrapped past what a failed turn could rewind to. Output is byte-identical: every kernel involved works per row or per pair. Idea from zw5/ane-fieldfare `c17d0c2`. **On the iPhone 17** (A B B A, `--max-new 32`), long prompt: prefill bytes 30,561.02 → 11,140.47 MiB (−63.5%), wall 54.52 → 44.81 s (−17.8%) with the first-load SHA-256, and 67.27 → 50.73 s (−24.6%) with `--trust-install`, which is closer to a new chat on a loaded model. Peak footprint +132 MB. Medium (one chunk) unchanged. On the M1, long prefill bytes −93.9% at chunk 128 (`results/benchmark-results-2026-11-06-ios-prefill-layer-major/`). Each layer logs one progress line. |
| Expert skipping (changes output) | Off, or a policy spec | iOS app: Settings → Expert reads → Skip unlikely experts (Off, 0.08, 0.10; `AppRuntimeOptions.expertSkipThreshold`). Runtime: `RuntimeConfiguration.expertSkipMissThreshold`. Environment `TURBO_FIELDFARE_EXPERT_SKIP=<spec>` or `off` overrides it, for example `miss:0.08`, `cum:0.85`, `early:0.30`, `bias:0.05`, or two chained with `+`. iOS harness: `--expert-skip <spec>` or `--expert-skip off` | **`miss:0.10` on iOS** (since 2026-11-12; `miss:0.08` from 2026-11-08; recorded quality spends, `docs/IOS_PORT.md`); **off on macOS** | In decode only, drops or swaps some of a layer's routed experts (`ExpertSkipPolicy`). `miss:<t>` drops an expert that would be a cache miss and weighs under *t*: on the M1 at 24 slots, `miss:0.08` cut the reads a token waits for by 39.1% at about half the KL of one INT4 rounding (`results/research-results-2026-10-04-lossy-experts/`); the other policies scored no better (`results/research-results-2026-11-04-miss-skip-variants/`). On the iPhone 17, `miss:0.08` gave +32.9 / +18.2 / +26.0% tok/s (short / medium / long, `results/benchmark-results-2026-11-08-ios-expert-skip/`), and solved 47 of 50 GSM-Symbolic P2 problems, as defaults did (`results/validation-results-2026-11-08-ios-expert-skip-accuracy/`). In a GPU simulation of the app on 3,321 questions, `miss:0.08` cost −0.55 MMLU-Pro points (not significant) and −1.06 GSM8K points (p 0.004, about half of it answer formatting); `miss:0.10` cost −0.25 and −0.45, neither significant (`results/validation-results-2026-11-11-skip-accuracy/`). **Output differs.** The user chose it as the iOS default on 2026-11-08; the user made 0.10 the iOS default on 2026-11-12: graded, it was no worse than 0.08, and on an iPhone 18 Pro 13–15% faster (on the M1, −62% waited-for reads at 0.94× one rounding's KL; unmeasured on the iPhone 17). The in-app benchmark runs the default. Its settings sweep, offered on 12 GB phones, runs off, 0.08 and 0.10 at 24 and 32 slots and records each in report format 3 (`BenchmarkSweep`, `results/benchmark-results-2026-11-10-ios-settings-sweep/`). An invalid spec fails the load. Logs: `TurboFieldfareScore` prints a `skip:` line; the iOS harness names the policy in `runner-ready` (`expertSkip=`) and adds an `expert-skip` line after `expert-io`, cumulative since load. |

In the app, changing context length, expert-cache slots, or RDADVISE requires a
reload. Some sampling changes also require a reload because greedy and sampled
generation use different output-head paths. Prompt-prefill settings apply to
each turn and do not require a reload. A reload ends the retained KV lineage;
the app preserves the visible transcript and marks where the model's new
context begins. Each CLI invocation loads a new model process, so its selected
runtime settings apply immediately. The server fixes its runtime settings at
startup, so changing one means restarting the process;
`--prefill-chunk-tokens auto` resolves to the cap there — 256 on macOS, which
allocates about 35.3 MB of prefill scratch against about 17.7 MB at the 128
default. The server is macOS-only, so the larger iOS cap does not reach it.

### macOS interactivity mitigation

Before the first Metal device is created, TurboFieldfare defaults
`AGX_RELAX_CDM_CTXSTORE_TIMEOUT` to `1`. This relaxes an AGX context-store
deadline that can terminate a long prefill dispatch as
`kIOGPUCommandBufferCallbackErrorImpactingInteractivity` on macOS 26. It is a
mitigation, not a guarantee: failures have also been reported with the setting
enabled.

Export `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=0` before launching TurboFieldfare to
restore stock driver behavior. An explicit environment value is never
overwritten. If a command buffer still fails, the error includes its prefill
phase label, Metal status, domain, code, and IOGPU diagnostic token without
including prompt or generated content.


## Qwen4-35B-A3B controls (iOS, v1)

The Qwen4 runtime (`Sources/TurboFieldfare/Runtime/Qwen4/`) has its own engine, `Qwen4Engine`. None of
the Gemma controls above apply to it, except sampling and slots. The app keeps Qwen4's own sampling,
starting from the model card's non-thinking setting (temperature 0.7, top-p 0.80, top-k 20, without its
presence penalty 1.5, which the sampler lacks), and its own slot count. It runs every other Qwen4
default, and the iOS harness's
`--autorun --qwen4 --qwen4-generate` reaches each one with a flag. All were measured on the iPhone 17
on 2026-12-05, in `results/benchmark-results-2026-12-05-ios-qwen4-*/`.

| Control | Harness flag | Default | Effect |
| --- | --- | --- | --- |
| Expert-cache slots | `--slots N` (harness); iOS Settings → Expert slots, a stepper (since 2026-12-20); `-Qwen4IQSlots N` launch argument (app, unsaved, unclamped) | 24 in the engine and harness. **The app: 25 below 12 GB, 38 on 12 GB phones** (`AppModelSettingsProfile.qwen4SlotRange`). The user picks any count from 16 to 40 below 12 GB, 16 to 64 on 12 GB; above 25 (38) Settings shows a warning, and the load clamps a stored value to the phone's range (`Qwen4SessionState.slots`). Counted in i-quant experts per layer since 2026-12-20; an older settings file's value, in units of the former affine expert, is converted once (16 → 25, 24 → 38). Applies at the next load | Each slot is 47,628,288 B over the 40 layers (one IQ3_XXS expert per layer), wired while the GPU runs. On the 8 GB iPhone 17, 25 survived real use; 29 and 33 finished harness runs only; at 37 iOS killed the app in real use and the phone restarted (`results/validation-results-2026-12-20-ios-qwen4-realuse-25/`, `results/benchmark-results-2026-12-20-ios-qwen4-slots-v2/`). |
| Context | `--qwen4-context N` (harness), up to 16,384 (`Qwen4Engine.maxContextLimit`) | **8,192 in the app since 2026-12-18** (`AppModelSettingsProfile.qwen4ContextTokens`; 2,048 before, the user's decision); 2,048 in the harness | The user chose 8K on the evidence of 2026-12-17 on the iPhone 17: the teacher-forced sparse check (selection overlap 0.949 with the model's own code; NLL within 0.0005 of the reference), a chat filled to 8,191 tokens without a kill (peak 2.66 GB), and short chats unchanged in speed at 8,192 against 2,048 (A B B A, +3.1%, noise; text identical) for **+0.17 GB peak** (`results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`). One 8,192 fill ended in a kernel panic of a kind seen before Qwen4's sparse path existed (`results/validation-results-2026-12-17-qwen4-phone-panics/results.md`); its rerun reached the cap. A stored Qwen4 entry at 2,048 loads at 8,192 with its other settings kept. Past 2,051 tokens the full-attention layers attend sparsely, as the model defines (docs/QWEN4_PORT.md, "Sparse attention"); built and checked on the phone 2026-12-17, to 8,191 tokens (`results/validation-results-2026-12-17-qwen4-sparse-attention/`). `--qwen4-teacher <file> [--qwen4-dense]` is that check's teacher-forced pass; `--qwen4-dense` attends densely past 2,051, which is not the model's attention. A context of 2,048 skips the indexer. At 2,048: a turn needs its message plus 256 tokens of room, so a chat holds about three long answers; then the next message is refused and the chat kept as it was. A reply that runs into the cap stops there. Checked on the phone to 2,047 tokens, with the model recalling the chat's first message at the cap (`results/validation-results-2026-12-05-ios-qwen4-context-fill/`). |
| Weight warm-up | `--qwen4-warm none\|read\|forward` | `read` (`Qwen4Engine.defaultWarmup`) | After the load, reads `model_weights.bin` through once (1.75 s), so the first prompt's GPU work does not fault it in page by page. First prefill 8.78 → 5.97–6.25 s; `forward` reaches 5.5 s for about 4 s at load (`…-qwen4-warm/`). |
| Early expert reads | `--qwen4-early-read N` (0 is off) | 2 per layer (`Qwen4Engine.defaultEarlyReadsPerLayer`) | Reads the next layer's N likeliest uncached experts, by that layer's router, while storage is idle. Text and hit rate are unchanged. Short case: 0 / 1 / 2 gave 4.00 / 4.27 / 4.58 tok/s at 165 / 202 / 252 MiB per token. Two pay here, unlike on Gemma, because Qwen4's reads are half the size (`…-qwen4-early-read/`). Three cost 15.2% against two (`…-qwen4-early-read-n3/`). |
| Early-read guess | `--qwen4-early-guess router` (the next layer's own router) or `<file in Documents>` (another fitted file); harness only | **The shipped fitted guess, since 2026-12-14**, for the pinned source (`NextLayerGuess/qwen4-35b-a3b.bin`, listed in `index.json` with `"format": "qwen4"`); other sources use the router | Scores the early read with a fitted guess (`Qwen4NextLayerGuess`, BF16 `[256][2048]` per target layer 1–39, written by `results/benchmark-results-2026-12-14-ios-qwen4-fitted-guess/fit_qwen4_guess.py`) instead of the next layer's own router. Output unchanged. 39 MiB, mapped into a GPU buffer, so wired; it also adds 39 MiB to the app. On the iPhone 17, against the router (2026-12-14, N F F N): 2-read precision 0.379 → 0.538 short and 0.408 → 0.584 medium, bytes/token −8.7% and −9.4%, **+7.5% and +8.8% tok/s**, text and hit rate identical. The user made it the default the same day. |
| Expert skipping | iOS Settings → Expert reads → Skip unlikely experts (Off, 0.08, 0.10), applied at load (`Qwen4Engine.setExpertSkip(missThreshold:)`); `--qwen4-expert-skip <spec>` in the harness | Off, in the app too (`AppModelSettingsProfile.qwen4`); kept off by the user's decision on 2026-12-16, after the accuracy run, with 0.08 and 0.10 as options. A Qwen4 entry stored before 2026-12-14 held Gemma's default without reading it, and loads off (`MacAppSettings.qwen4ExpertSkipIsOwn`) | **Changes the output.** Decode runs Gemma's `ExpertSkipPolicy` (the iOS app's `miss:<t>` for Gemma, and its other specs) on Qwen4's router: Qwen4's weights are the softmax of the top 8 logits, the same weights the policy computes, so it uses a per-expert scale of 1 (`Qwen4ForwardRunner.applySkip`). `miss:0.10` drops an expert of rank 2 or later that weighs under 0.10 and would be a foreground read, and puts a resident expert at weight 0 in its slot. Prefill is unaffected. Built 2026-12-13, in the app's Settings since 2026-12-14. Speed on the iPhone 17 at `miss:0.10`, O S S O: **+21.5% tok/s short, +14.1% medium**, bytes/token −20.6 and −18.1%, 0.69–0.71 experts dropped per layer (`…-12-14-ios-qwen4-expert-skip/`). Quality, in a GPU simulation of the app's cache on 3,321 graded questions: `miss:0.10` cost **−1.50 MMLU-Pro points** (−2.81 to −0.19, p 0.03) and −0.45 GSM8K (not significant; +0.45 graded by value); `miss:0.08` cost −0.45 and +0.23, neither significant, but drops only 0.23–0.28 experts per layer against 0.10's 0.85–0.89, and its phone speed is unmeasured (`results/validation-results-2026-12-14-qwen4-skip-accuracy/`). |
| Prefill read overlap | `--qwen4-no-overlap` turns it off | On | Prefill reads a routed tile's experts while the GPU runs the previous tile. Text is identical. Medium prefill −4.3 to −4.7 s (`…-qwen4-prefill-overlap/`). |
| Prefill chunk | `--qwen4-chunk N` | 1024 (`Qwen4Engine.defaultMaxChunk`) | Chunks loop outside layers, so each chunk reads its own experts. 1024 against 256: medium prefill reads −40.5%. Scratch is sized from the cap: +215 MB at all times (`…-qwen4-prefill-chunk/`). |
| GPU keep-alive | `--qwen4-no-keepalive`, `--qwen4-keepalive`, or `--qwen4-keepalive-thermal` for on only below `serious` (harness; `Qwen4Engine.gpuKeepAliveMode`: `off`, `on`, `thermal`) | **On on iOS** since 2026-12-14, the user's decision (`Qwen4Engine.defaultGPUKeepAlive`, which the app and harness both use); off on macOS, unmeasured there | Decode only. The `thermal` mode reads the thermal state once per decode token; the footer's `gated_tokens` counts the tokens it ran without the keep-alive. Built 2026-12-14, unmeasured. While each layer's experts are read, a chain of short one-simdgroup spins (`gpu_keepalive_spin`, `GPUKeepAliveChain`, about 0.5 ms each) runs on the GPU until the runner commits the next buffer, so the GPU does not clock down in the gap. A spin does not reliably see the release, so a miss costs at most one link. The M1 never sees it, so there every window ends on its last link's bound. On the iPhone 17 (2026-12-07, A B B A): +11.7% (short) and +17.9% (medium) tok/s, `cb1-wait` −53 to −58 ms/token, with identical output; `io` rises 13–20% because the early read overlaps less. On ISTA IQ3_XXS experts (2026-12-13, A B B A): **+16.8% (short) and +39.8% (medium)** tok/s, `cb1-wait` −24 and −49 ms/token, identical output, `io` unchanged; storage is then 86–87% busy. Under Instruments on the charger its GPU impact score per token was +73% (Apple's unitless score, which counts the spin as GPU activity). In a battery drain test, back to back and hot (`serious`), it used 9.5% less battery per token (unconfirmed: its blocks sat mid-battery) and was 7.3% slower, prefill included, with the GPU apparently held at a lower clock (`results/benchmark-results-2026-12-14-ios-qwen4-keepalive-drain/`). The user made it iOS's default on 2026-12-14 on these figures; the `thermal` mode stays opt-in, untested (`results/benchmark-results-2026-12-06-ios-gpu-idle/`, `results/benchmark-results-2026-12-13-ios-qwen4-keepalive-iq/`). |
| Autorelease pool per forward | `--qwen4-no-autoreleasepool` (harness, every mode; A/B only) | On (`Qwen4Engine.drainsAutoreleasePool`), since 2026-12-20 | Each forward, prefill chunk or decode step, drains its own autorelease pool, so Metal's autoreleased command buffers and encoders do not pile up until the calling thread's pool drains. Output unchanged. On the iPhone 17 over an 8K-token fill at 25 slots, footprint growth fell from 0.103 to 0.003 GB per 1,000 tokens, 0.82 GB less at 8K, with identical text. Phone-wide wired was unchanged (−31 MB): the held objects were pageable, and they added compression instead (`results/benchmark-results-2026-12-20-ios-qwen4-memory-growth/`). |
| i-quant experts | none | Always, since 2026-12-13: the only Qwen4 experts. The load fails without `packed_experts_iq/` | A recorded quality spend. Reads the routed experts in GGUF i-quant form (ISTA's GSQ-RCO IQ3_XXS build: IQ1_M to IQ3_S, per layer) from `packed_experts_iq/` inside the model directory: `iq_layout.json` and one `layer_XX.bin` per layer, written byte for byte from the GGUF by `results/validation-results-2026-12-10-qwen4-iq3xxs-quality/gguf_experts_relayout.py` (`Qwen4IQExpertSet`). Experts take 0.626× the bytes (11.36 against 18.13 GiB), so a slot costs 1,190,707 B on average across layers. Prefill runs on the matrix units (`qwen4_moe_iq_mpp_*`) since 2026-12-19, with no switch: long prefill −25.5% on the iPhone 17 (`results/benchmark-results-2026-12-18-ios-qwen4-iq-prefill-mpp/`). Output changes: +0.169 mean KLD against the affine experts it replaced (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/`). On the iPhone 17 at 25 slots (the same memory as 16 affine slots), A C C A: **+70% tok/s short, +64% medium**; a probe at 16 slots gave +42%, `results/benchmark-results-2026-12-10-ios-qwen4-iq-experts/`. The user made it the default on 2026-12-13, then the only experts: the repack stopped writing the affine ones, and the app removed them from older installs until 2026-12-19, when format 1.x went (docs/QWEN4_PORT.md). The app's Qwen4 install fetches them with the weight files (`Qwen4ISTAInstall` runs `Qwen4IQExpertInstall`, from the pinned table `Qwen4IQExpertTable`, written by `Scripts/generate_qwen4_iq_install_table.py`); on the Mac, `TurboFieldfareRepack --qwen4-ista <qwen4.gturbo>`, and on the phone the harness's `--qwen4-ista-install`. The standalone expert installs (`--qwen4-iq-experts`, `--qwen4-iq-install`) were for 1.x models and went on 2026-12-20, with the affine expert kernels. |
| Qwen4 prefill attention on TensorOps | `--qwen4-tiled-attention` (harness) turns it off; `Qwen4Engine.prefillTensorOpsAttention` | **On** since 2026-12-19, both platforms (`Qwen4FullAttention.defaultPrefillPath`: explicit `.fullTensorOps2DValidityV2` on iOS, which fails loudly if the pipeline is missing; `.fullTensorOps2DPreferred` on macOS) | Dense full-attention prefill (positions under 2,051) runs the `matmul2d` kernel instantiated at head dim 256 (`attention_prefill_full_tensorops_2d_validity_v2_hd256`) instead of the scalar tiled kernel. Decode and the sparse prefill past 2,051 are unchanged. On the iPhone 17 (A B B A, long): prefill **−4.3 s (−9.3%)**, `fa-attn` GPU 12.17 → 8.10 s, prefill bytes +0.10%, text parts after two lines, layer check unchanged (`results/benchmark-results-2026-12-19-ios-qwen4-prefill-attention-tensorops/`). |
| Qwen4 model format | The model folder's manifest; the harness's `--qwen4-folder <name>` loads `Documents/<name>/qwen4.gturbo` instead of the model | 2.0, the only format the runtime reads since 2026-12-19 (Phase 8 of docs/QWEN4_ISTA_MIGRATION.md). **1.x is update-only:** the load refuses it with "Qwen4 format 1.x: update the model" (`Qwen4Model.LoadError.formatVersion1`), and the app reads a 1.x folder, complete or not, as part-downloaded with the update as its reason (`AppModelInstallationProbe`). Its conversations stay listed | A 2.0 folder's resident projections all go through `Qwen4GGUFLinear` by GGUF type, and the load fails if any projection lacks its pipeline or any indexed tensor goes unused; DeltaNet runs in llama.cpp's tiled value-head order with F32 `ssm_a`. On the iPhone 17 against 1.x (A B B A): resident bytes 2,522,972,160 → 1,873,690,624, footprint unchanged, decode +5.2% short and +2.6% long, `cb1-wait` −9 to −10 ms/token, long prefill −4% (`results/benchmark-results-2026-12-19-ios-qwen4-ista-resident/`). Layer checks: `results/validation-results-2026-12-19-qwen4-v2-layer-checks/`. The 1.x runtime and its controls (`--qwen4-no-gemv`, `--qwen4-no-mpp`, `--qwen4-embed-gpu`) were removed on 2026-12-19. |
| Format 2.0 install | None in the app; on the Mac, `TurboFieldfareRepack --qwen4-ista <dir> [--ista-files a,b]`; on the phone, the harness's `--qwen4-ista-install --qwen4-folder <name>` (a side install, which on a 1.x model is the real update into a side folder) | The only Qwen4 install since 2026-12-19 (Phase 6 of docs/QWEN4_ISTA_MIGRATION.md made it the default; Phase 8 removed the unsloth 1.x install) | The app installs Qwen4 in format 2.0 by range reads from ISTA's pinned GGUF (`Qwen4ISTAInstall`): about 36.9 GB with the experts. A 1.x install gets a one-time update of about 24.7 GB (`AppModelInstallationProbe.pendingUpgrade`, `AppModel.modelUpgradeReason`), with bytes and an ETA while it runs; it cannot run until the update is done. Stopped or failed, the 1.x folder is kept, and the next start resumes without fetching finished jobs again. The disk check comes first: short of room, Settings says how much to free and nothing changes. Crash-safe at every step: built in `<model>.partial`, swapped in with one `renamex_np(RENAME_SWAP)`, and the old folder is deleted only after the new files have verified and the swap is done. A finished folder carries no scratch (`.ista-staging`, `.part`, the expert install's partial folder or lock). `--ista-files` installs a subset, for tests (`results/validation-results-2026-12-18-qwen4-ista-install/`). |
| GPU profile | `--qwen4-gpu-profile` | Off | Profiling only: GPU time per block, prefill and decode apart. Not a speed figure. The full-attention layers are split into `fa-qkv`, `idx-prep`, `idx-scores`, `idx-select`, `idx-gather` and `fa-attn`. |
| Sparse attention | `--qwen4-dense` (harness: generate and teacher modes) attends to every key | On (`Qwen4Engine.sparseAttention`) | A control for checks, not the model's attention. No effect below 2,052 tokens. |
| Grouped decode attention | `--qwen4-ungrouped-attention` (harness) | On (`Qwen4Engine.groupedDecodeAttention`), since 2026-12-17 | Decode's full attention runs one threadgroup per KV head and chunk, and sparse rows are read from the caches in place. Off: the per-Q-head kernel over a gathered copy, as before. Output is bit-identical (`Qwen4IndexerTests`). |
| Raw prompt | `--qwen4-prompt-ids <file in Documents> [--qwen4-prompt-length N]` (harness, generate mode) | Off | The file's `ids`, unformatted, repeated to N tokens: a context of a chosen length for profiling. |

## Image controls

Image input needs the companion pack installed beside the text model. Without
it, these controls have nothing to select.

| Control | Values | Default | Effect |
| --- | --- | --- | --- |
| Vision pack | directory | `<model>.vision.gturbo` beside the model | Where the companion pack is read from. If you pass a path that does not exist, the load fails. It does not fall back to serving text with the images missing. |
| Vision residency | `on-demand`, `keep-ready` | `on-demand` | `on-demand` releases the routed-expert streamers and their slot scratch before encoding, then recreates them for language prefill. `keep-ready` maps the tower during the load and leaves it mapped. Changing this requires a reload. |

The CLI takes `--vision-pack` and `--vision-residency`, plus `--image <path>`,
which is repeatable, and `--chat-prompt`. The server takes the first two.

A request whose images cannot fit the selected context is refused before any
pixel is decoded. The rejection reports the token cost, not the number of
images, because an image's cost scales with its dimensions.

## Run an experiment

1. Start from the 8K default context, 16 expert-cache slots, prefill on, and
   RDADVISE off.
2. Keep the prompt and generation controls fixed.
3. Record a baseline after a warmup.
4. Change one runtime control and reload the app model, or start a new CLI run.
5. Compare prompt prefill, request TTFT, decode rate, peak memory, and I/O per
   token over repeated runs.
6. Restore the production defaults when the experiment ends.

Use the [community benchmark protocol](COMMUNITY_BENCHMARKS.md) for a standard
production result. A run with changed runtime controls is experimental and must
name the changed setting.

## Read the results

- **Decode rate** measures generated tokens per second after prompt prefill.
  In the app since 2026-12-20, the live figure leaves out waits on a locked
  phone or a backgrounded app: a gap of more than 1 s between two tokens
  counts as 1 s (`DecodePauseTracker`).
- **The iOS app's memory log**, `Documents/app-memory.log` (`AppMemoryLog`),
  gets a line at each generation's start and end and every 128 tokens. Since
  2026-12-20 it also gets a `tick` line every 2 s for the first 30 s of each
  generation; the launch argument `-AppMemoryLogTickWindow <seconds>` widens
  that, for a measurement. Lines carry the footprint and phone-wide
  wired/free/compressor, `MTLDevice.currentAllocatedSize` (`gpu-alloc`), the
  task's graphics ledgers, and the phone's paging traffic since the previous
  sample. The harness's memory lines carry the same counters.
- **Request TTFT** includes prompt or new-turn prefill and the wait for the first
  generated token.
- **Peak memory** in Last run is the highest decode-service memory observed
  during the request. The HUD shows the service's current memory instead of the
  much smaller foreground UI process.
- **I/O / token** reports routed-expert read time per generated token.
- **Expert bytes / token** reports routed-expert bytes actually read from disk
  per generated token — the binding constraint. It counts real `pread` traffic
  and is live under production defaults, unlike the RDADVISE data figure, which
  is zero whenever RDADVISE is off.
- **Expert cache hit rate** is the share of routed-expert requests served from a
  resident slot over the decode window, across all layers. A hit is a read that
  did not happen, so it and the bytes figure are the same lever seen twice. An
  em dash means no routed-expert requests were observed.
- **Advanced** shows decode duration and per-token cb1, cb2, and output-head
  time, plus routed-expert requests and slot fills per token. When RDADVISE
  runs, it also shows time, calls, data, and skipped advice.

Both expert figures cover **decode only**; prefill reads are excluded. The CLI
reports the same counters, plus prefill totals, on its own footer line.
The `[prefill-time …]` footer line, in the CLI and the iOS harness, splits a
chunked prefill into its phases in seconds: CPU-side wall per phase, GPU time
per part from command-buffer timestamps, and the union of the expert reads with
how much of it overlapped GPU work.

During chunked prefill, the phase label reports exact progress, for example
`Prefill (128/514)`. Errors and unsupported configurations appear only when
they occur. RDADVISE remains experimental and is off by default. A measured
result is a data point, not a performance ceiling.

## Context length and memory

Use the default context unless you need a longer conversation: 8K in the app
and CLI, or 16K in the server.

The model supports up to 256K tokens, but larger contexts need more RAM. The
KV cache is allocated when the model loads, even if the conversation is empty.
The server also offers 96K and 192K.

The memory check includes the KV cache, 2 GiB for the runtime with 16
expert-cache slots, and 3 GiB for macOS and the file cache. Choosing 24 or 32
slots adds about 0.75 or 1.50 GiB. On an 8 GB Mac, neither leaves enough room
for 128K under this estimate.

When a setting exceeds the estimate:

- The app hides it and lowers an incompatible saved setting, with a notice.
- The server refuses to load.
- The CLI warns but continues.

For diagnostic runs, `TURBO_FIELDFARE_ALLOW_UNBACKED_CONTEXT=1` bypasses the
server check.

Passing the check doesn't guarantee enough free memory: it uses total RAM,
and other apps need memory too. Answer quality at 256K and memory use at 128K
on an 8 GB Mac still need testing. See the
[long-context report](experiments/summaries/10-long-context.md).

The app allows up to 32 images per message. The remaining context may fit fewer.
