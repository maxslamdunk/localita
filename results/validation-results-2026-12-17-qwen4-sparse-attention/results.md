# Qwen4 sparse attention: results

Scored against [predictions.md](predictions.md). iPhone 17 (8 GB, iOS 26.6,
23G71), Release build of `35c418a`, installed over the app; every Qwen4 default,
`--slots 25` (the app's 16-slot setting on IQ3_XXS experts). Runs go through
[run.sh](run.sh); logs are in [logs/](logs/).

## Verdict

| Prediction | Result |
| --- | --- |
| 1. Selected blocks overlap the reference's: mean ≥ 0.90, none < 0.75 | **Held**: mean 0.949, min 0.779 (random ≈ 0.43–0.49) |
| 2. Sparse-region top-1 within 2 points of the dense-region baseline, and not below phone-dense vs reference-sparse | **Missed**: 98.33% against a 97.40% baseline holds; phone-dense agrees with reference-sparse on 98.50%, one position more. The test had no power (below) |
| 3. Sparse-region NLL gap ≤ dense-region gap + 0.03 | **Held**: 0.0005 against a bound of 0.0494 |
| 4. ≥ 90% top-1 on the copied solution | **Held**: 98.4% (62 of 63) on all four arms |
| 5. Controls: same text at 2,048 and 8,192; phone arms identical below 2,051; device suites pass | **Held**, all three |
| 6. Footprint +0.17 to +0.19 GB at 8,192 | **Missed low** by 8 MB: +0.162 GB |

The selection is the model's: the phone picks 95% of the blocks the
reference picks. At this length the model's output cannot tell sparse
attention from dense, on the phone or in the reference, so predictions 2–4
check that nothing broke rather than that sparsity is right.

## The teacher-forced check

The text: 22 GSM8K test problems with solutions, then problem 1 again (4,760
tokens; the repeat at 4,626, its solution at 4,696). Scored: positions
1,500–1,999, dense everywhere, and the last 600 predictions (4,159–4,758),
sparse. Phone: `--qwen4-teacher teacher.json --qwen4-context 8192 --slots 25`,
sparse and `--qwen4-dense`, battery 100% on the charger, thermal nominal;
245 s and 244 s, peak footprint 1.964 and 1.939 GB. Reference: transformers
5.27.0.dev0 on one H100, BF16 with the app's IQ3_XXS experts dequantized, sparse
(budget 2,048 tokens) and dense (a budget over every block);
[jobs/long_reference.py](jobs/long_reference.py),
[logs/reference-job.log](logs/reference-job.log). Scored by
[score.py](score.py) ([logs/score.txt](logs/score.txt)).

**Selected blocks** (|phone ∩ reference| / 512, per full layer 3 … 39):

| Position | Complete blocks | Random | Overlap per layer |
| --- | --- | --- | --- |
| 4,159 | 1,040 | 0.492 | 0.990 0.986 0.988 0.975 0.973 0.955 0.945 0.936 0.939 0.975 |
| 4,626 | 1,156 | 0.443 | 0.982 0.980 0.973 0.963 0.953 0.939 0.891 0.779 0.861 0.916 |
| 4,696 | 1,174 | 0.436 | 0.992 0.986 0.980 0.975 0.949 0.955 0.936 0.930 0.936 0.955 |
| 4,758 | 1,189 | 0.431 | 0.986 0.979 0.977 0.967 0.918 0.941 0.947 0.920 0.898 0.939 |

Overlap falls with depth, probably because deeper layers' indexer inputs carry more of the
phone's quantization and FP16 differences, which reorder blocks scored near
the 512th.

**Top-1 agreement and NLL:**

| | Dense region | Sparse region |
| --- | --- | --- |
| Phone-sparse vs reference-sparse, top-1 | 97.40% | 98.33% |
| Phone-dense vs reference-dense, top-1 | 97.40% | 98.00% |
| Phone-dense vs reference-sparse, top-1 | — | 98.50% |
| Reference-sparse vs reference-dense, top-1 | 100% | 99.17% |
| Phone-sparse vs phone-dense, top-1 | 100% (top-1 and NLL identical as logged) | 99.17% |
| Mean NLL: phone-sparse / phone-dense | 0.3306 / 0.3306 | 0.3161 / 0.3170 |
| Mean NLL: reference-sparse / reference-dense | 0.3112 / 0.3112 | 0.3166 / 0.3045 |

**Why prediction 2 could not discriminate.** The reference's two arms
disagree on top-1 at only 5 of 600 positions (4,174, 4,258, 4,400, 4,428,
4,587). At all five the phone's two arms pick the same token, and it is
reference-sparse's at four and reference-dense's at none. Per position, the
sparse-minus-dense NLL shift has standard deviation 0.10 nats on the phone and
0.17 in the reference, and the two do not correlate (r = 0.04). So what dense
attention changes here is below the noise between the two implementations
(0.019 nats and 2.6 points of top-1 in the dense region), and the top-1 gap of
one position is that noise. Reference-dense is the outlier in NLL too (0.3045
against 0.316–0.317 for the other three). Its masked selections come back as
−1 (`select_topk_indices`), so it does not see future tokens that way; why it
differs was not looked into.

**The copied solution** (the 63 predictions from 4,696): every arm gets 62
right.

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
