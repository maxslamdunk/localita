# Qwen4 sparse attention: results

Scored against [predictions.md](predictions.md). iPhone 17 (8 GB, iOS 26.6,
23G71), Release build of `35c418a`, installed over the app; every Qwen4 default,
`--slots 25` (the app's 16-slot setting on IQ3_XXS experts). Runs go through
[run.sh](run.sh); logs are in [logs/](logs/). In progress: the teacher-forced
check and the reference job are not scored yet.

## Device kernel suites

`xcodebuild test` (Debug) on the phone, 2026-12-17 15:33–15:39: **251 tests in
69 suites passed**, `Qwen4IndexerTests` among them (7 tests, 95 s). Margins
match the Mac's: prep, blocks and scores 1.0–1.6e-7, attention 2.9–4.3e-4,
against a 1e-2 tolerance ([logs/device-kernel-suites.log](logs/device-kernel-suites.log)).

## Control: one short prompt at 2,048 and 8,192

`--qwen4-context 2048|8192 --slots 25 --max-new 256`, the harness's default
prompt (35 tokens), greedy. Battery 35%, unplugged; thermal nominal → nominal.

| Context | Text SHA-256 | Peak footprint | tok/s | `io` s | `cb1-wait` s | Hit | Bytes/token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2,048 | `f61b6373…26a9` | 1.678 GB | 7.612 | 11.24 | 12.54 | 70.62% | 143.95 MiB |
| 8,192 | `f61b6373…26a9` | 1.840 GB | 6.529 | 13.44 | 13.92 | 70.62% | 143.95 MiB |

The text (218 tokens) is byte-identical, as predicted (prediction 5), and the
exact counters match. Peak footprint +0.162 GB, below the predicted +0.17 to
+0.19 GB (prediction 6): **missed low by 8 MB**. Wired memory, which is what
iOS kills Qwen4 on, was 5.49 vs 5.67 GB at the end of each run.

Not predicted, one run each: decode −14% at 8,192. Most of it is `io` at
identical bytes (mean read 1.33 → 1.55 ms, storage noise or the extra memory
pressure); `cb1-wait` +6.4 ms/token. Below position 2,051 a runner sized past it
still runs the indexer's projection and block keys every forward (10 GEMVs of
2048 × 640, 8-bit, and 20 small kernels per token). That is too little work to
explain 6 ms on its own, and the documented whole-run GPU variance is up to
~40%. An A B B A run would settle it.

## A chat past 2,048 tokens: `--qwen4-fill`, context 4,096

Battery 35%, unplugged; thermal nominal → serious. Five turns, KV 651 → 1,182 →
2,267 → 3,306 → 4,095; the sixth was refused at the cap, `lineage-match=true`.
Turns 2–4 decoded past position 2,051, on the sparse path. **No kill.** Peak
footprint 2.142 GB, wired 5.49–5.64 GB per turn. tok/s 7.285 / 6.493 / 6.359 /
5.903 / 5.827. Turn 2 recalled the opening question and its four parts
correctly; turns 3 and 4 continue the history of refrigeration coherently.

## A chat to 8,192 tokens: the phone kernel-panicked (failed run)

`--qwen4-fill --qwen4-context 8192 --slots 25`, log stamp 2026-12-17T150307Z.
Battery 20%, unplugged; thermal fair at the start. Turns 0–6 finished (KV 651 →
… → 5,384 → 6,423; tok/s 7.050 / 6.704 / 6.004 / 5.411 / 4.615 / 4.296 /
4.246; footprint 1.877 → 2.480 GB; wired 5.48–5.75 GB). The last log line is
turn 6 at 16:23:51. During turn 7 **the phone kernel-panicked at 16:30:45 and
rebooted** ([logs/fill-8192-panic.log](logs/fill-8192-panic.log)):

> panic(cpu 2 …): busy timeout[0], (60s): multiple entries holding the registry
> busy, IOKit termination queue depth 0: 'AppleAPFSMediaBSDClient' (1,1812001),
> 'AppleAPFSVolumeBSDClient' (1,1812001) @IOService.cpp:5986

There is no Jetsam event for it. The same panic string is in the phone's crash
logs from 2026-12-05 01:04, 2026-12-05 11:36 and 2026-12-13 20:58
(`panic-full-*.ips`), all before this change. Its cause is not investigated
here.

### The rerun: filled to 8,191 tokens

Same command after a cooldown, log stamp 2026-12-17T182750Z. Battery 100%, on
the charger; thermal nominal → serious. Ten turns, KV 651 → 1,182 → 2,267 →
3,306 → 4,345 → 5,384 → 6,423 → 7,462 → 7,773 (the model ended its essay) →
8,191; the eleventh was refused at the cap, `lineage-match=true`. **No kill, no
panic.** Peak footprint **2.655 GB**; wired 5.25–5.76 GB per turn, once 6.28 GB
(turn 2). tok/s 8.124 / 6.926 / 6.749 / 6.597 / 6.696 / 6.688 / 6.237 / 5.999 /
5.422 / 5.140. The text stays coherent to the cap; turn 8 closed the essay
calling back the yakhchāl, Tudor's ice ships and Midgley from up to ~5,000
tokens earlier. Footprint grows about 0.103 GB per 1,000 tokens of chat
(1.877 → 2.655 GB over 7,540 tokens; the 4,096 fill grew at the same rate,
0.106). That is about five times the KV cache and indexer keys per token
(20.4 KiB); what the rest is was not looked into.
