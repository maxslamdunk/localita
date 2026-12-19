# Qwen4 `.gturbo` 2.0 and its install, 2026-12-18

Phases 3 and 6 of [the ISTA migration](../../docs/QWEN4_ISTA_MIGRATION.md):
the 2.0 format, a GGUF range installer for both of ISTA's splits, and the
upgrade of a 1.x install on the phone. Not a performance change, so there is
no prediction. Nothing here loads the model. The installer is behind a switch
that stays off until the runtime reads 2.0 (Phase 5).

## Source

- Weights: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at
  `44ffdcf79f095f919c39039aec829d7591813fe9`.
  - Split 1: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`,
    15,537,914,144 B, data offset 11,006,752.
  - Split 2: `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21,760,487,616 B, data
    offset 192, one tensor.
  - Split 1's header (bytes `0..<11,006,752`) has SHA-256
    `c6cae00e0cb7e9beeebf26ef4a2594c0a865d6f9049b4c458a2c7b61900a0645`.
    It becomes the manifest's `sourceSnapshotHash`.
- Small files: from `unsloth/Qwen4-35B-A3B-MLX-4bit` at
  `f8a506500fc92edbc677b9155bf561745b85d942`, as before (decision 1d).

## Format 2.0

The code is in `Sources/TurboFieldfareFormat/Qwen4FormatV2.swift`,
`Qwen4ResidentIndexV2.swift` and `Qwen4ManifestV2.swift`. Version 1 is
unchanged and still decodes.

- **Manifest.** It keeps the Gemma magic and `"format": "qwen4"`, with
  `versionMajor` 2. The shipped runtime's `Qwen4ManifestCodec` accepts major
  1 only, so it refuses a 2.0 folder as "unsupported version" and does not
  misread it (tested).
  - `modelID` is ISTA's repo, with its `sourceRevision` and
    `sourceSnapshotHash`.
  - `sources`: both splits, with sizes and data offsets.
  - `smallFileSource`: the unsloth repo and revision.
  - `text`: the 1.x text config, parsed from unsloth's `config.json`.
  - `embedding` and `ngram`: described below.
  - `files`: size and SHA-256 of every file except the manifest, the
    receipt and `packed_experts_iq/`.
- **`model_weights.bin`.** It holds every tensor of split 1 except
  `token_embd.weight`, the routed experts (`*_exps`), `blk.40.*` (MTP) and
  `nextn.*`.
  - Tensors go in ascending source offset, which makes the file layer-major.
  - Each tensor starts on a 16 KB boundary. Gaps are zero, and the file is
    padded to 16 KB.
  - Tensors are copied byte for byte at ISTA's own types, except three
    families: the F32 `ffn_gate_inp` (router), `ffn_gate_inp_shexp` and
    `ssm_conv1d`. These are stored as BF16, the high half of each value. The
    installer fails if any low half is not zero (decision 1c). Norms, `ssm_a`
    and `ssm_dt.bias` stay F32.
  - Fused tensors stay fused. Names are the GGUF names.
- **`resident_index.json`.** Each tensor has `name`, `type` (the GGUF block
  type: F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K or IQ4_XS), `shape` ([out, in], the
  reverse of GGUF's dims), `offset`, `size`, and `sourceType: "F32"` on a
  narrowed tensor.
  - The decoder checks that size = rows × blocks per row × block bytes, and
    that offsets are aligned, sorted and do not overlap.
  - For the shipped model: 760 tensors, 1,873,690,624 B. By type: 280 Q8_0,
    214 F32, 110 BF16 narrowed from F32, 75 BF16, 37 Q5_K, 20 IQ4_XS,
    14 Q4_K and 10 Q6_K.
- **`token_embd.bin`.** `token_embd.weight` byte for byte: BF16
  [248320, 2048], 1,017,118,720 B, no header. It is meant for `pread`, one
  row per token.
- **`ngram.bin`.** Split 2's tensor byte for byte: Q8_0, 160,003,584 rows of
  128 values at 136 B per row, 21,760,487,424 B. Its SHA-256 is the SHA-256
  of the tensor's byte range in the GGUF.
  - **The 16 tables are packed back to back from row 0.** Their row counts
    are the 16 primes from 10,000,000 (10,000,019 … 10,000,339, which sum
    to 160,003,086). Table h starts at row Σ_{j<h} prime_j.
  - **The tensor has 498 more rows than its tables: 160,003,584, the total
    rounded up to a multiple of 512.** Those rows are not zero, and no table
    addresses them. They are copied with the rest.
  - The manifest lists each table's `rows`, `rowOffset`, `fileOffset` and
    `size`. `layer` is 1, the PLE layer index from `ple_layer_ids` [2].
  - The installer refuses a tensor whose row count is not the primes'
    total rounded up to 512.
  - **How the layout was found.** It was first derived as "each table padded
    to 64 rows", because those padded counts also sum to exactly 160,003,584.
    `ngram-check` refuted that. It compares rows of ISTA's Q8_0 tables with
    the same rows of unsloth's 4-bit tables, where matching rows differ only
    by 4-bit rounding (relative RMS about 0.1).
    - At the 64-padded offsets, table 0 matched (0.08) and tables 1–15 did
      not (1.23–1.84, the level of unrelated rows), and the supposed padding
      rows were not zero (`ngram-check-pad64-refuted.log`).
    - At the packed offsets, all 16 tables match at rows 0, 1, the middle
      and the last, worst 0.106 over 64 rows (`ngram-check.log`). Unsloth's
      row counts equal the primes for every table.
- **`packed_experts_iq/`.** Unchanged, and not in the manifest, as in 1.1.
- **`tokenizer/`.** All five small files are required in 2.0.

Size of a 2.0 install: weight files 24,651,296,768 B, plus small files
20,154,646 B, plus the i-quant experts 12,192,841,728 B.

## Pinned hashes, and how they were made

`qwen4_ista_reference.py` (standard library only) relays out the same spec
independently. It reads the GGUF headers by range and streams each output's
source ranges in order through SHA-256, keeping nothing on disk. The runs
were `layout`, `small`, `hash model_weights.bin token_embd.bin` and
`hash ngram.bin`. The logs and JSON are in this folder.

| File | Size, B | SHA-256 | Python run |
| --- | --- | --- | --- |
| `model_weights.bin` | 1,873,690,624 | `e78bd805cd7e196daeff3552440d4cc86c66f643fb4bcbe9942148c100f2b6d2` | 3,069 s |
| `token_embd.bin` | 1,017,118,720 | `41b6777e2a8fa54ce5ba8b9884b61841a76184cc5d9e5c68cbc62f4036f53bb2` | 326 s |
| `ngram.bin` | 21,760,487,424 | `3d2a20b504be4f7fe9369e7b22da6a1634496acac504553609aeea327a0d9fa7` | 6,740 s |

The small-file pins are in `hash-small-files.json`. All of these are in
`Qwen4ISTASource.pinned` (`Sources/TurboFieldfareRepack/Core/Qwen4/Qwen4ISTASource.swift`).

The Swift installer reproduces both resident pins on the Mac (below).

## The installer

The installer is `Qwen4ISTAInstall` (`Sources/TurboFieldfareRepack/Core/Qwen4/`),
with `Qwen4GGUFHeader` (a header parser that reads through a 1 MiB window)
and `Qwen4ISTAPlan` (the layout above, worked out from the two headers and
the config). It runs one way for both a fresh install and an upgrade, all in
`<model>.partial` under the install lock that every model install uses:

1. **Disk check, before anything is written.** It needs the weight files
   still to write, plus the small files, the split-1 header and two job
   windows, plus the i-quant experts. The experts count only when there is
   no 1.x set to hard-link, and their staging always counts. The default
   reserve is on top. If the disk is short, it throws
   `diskSpaceInsufficient` and changes nothing (tested).
2. **Small files.** They are cloned from a 1.x install when they match
   their pins, and fetched otherwise. Each one is checked against its pin.
3. **Both headers, by range.** Split 1's must hash to its pin. Then the
   plan, which checks the data offsets, each tensor's bytes against its
   type and shape, the embedding against the config, and the 64-row-padded
   primes against the n-gram tensor's row count.
4. **The three weight files.** Each is written start to end in jobs of at
   most 64 MiB of source. A job's ranges are staged by
   `Qwen4RemoteSourceReader`, 16 requests at a time. Each file is hashed as
   it is written. After every job the file is fsynced and
   `.ista-install.json` records the job. At the end the hash must equal the
   pin before the file is renamed into place.
   - A resumed run truncates to the last recorded job and rehashes what is
     kept.
   - Memory stays bounded: one 1 MiB buffer, plus the parser window.
5. **`resident_index.json`.**
6. **The i-quant experts.** A 1.x install's layer files are hard-linked
   into the partial expert folder, falling back to a clone. Then
   `Qwen4IQExpertInstall` runs: it finds every layer done, writes the
   layout and renames. On a fresh install it fetches them.
7. **The receipt, then the manifest.**
8. **Promotion.** `.ista-install.json` is removed, the partial folder is
   swapped with the model folder in one `renamex_np(RENAME_SWAP)` (a plain
   rename when there is no model folder), and the parent is fsynced. Then
   the old folder, now at the partial path, is deleted. Its old
   `model_weights.bin` and `ngram.bin` go with it. The linked experts
   survive, because the new folder holds the other link.

### Why a stop anywhere is safe

- **Before step 8's swap, the model folder is never written.** The old
  install stays byte-for-byte what it was (tested by snapshot at every
  stop), and stays usable by a runtime that reads it.
- **A rerun does one of four things, depending on what it finds:**
  - The model folder is a bound 2.0 install with its experts: it deletes
    any leftover partial folder (the old install, if the stop came after
    the swap).
  - The partial folder holds a bound 2.0 install (manifest, receipt bound
    to it, experts): it swaps.
  - The partial folder holds `.ista-install.json`: it resumes.
  - Any other partial folder (a stopped 1.x repack, which shares the path):
    it discards that folder and the 1.x checkpoint.
- **The receipt is written before the manifest, and is bound to it.** Until
  the manifest is in place, the folder holds no 2.0 install, so a stop
  between the two resumes.
- **The swap is one syscall.** The app sees the old model or the new one,
  never neither.
- The app reads the install as part-downloaded while the partial folder
  exists (`hasPartialModelDownload`). Discarding it removes only the partial
  folder and the checkpoint, never the model.

`Qwen4ISTAInstallTests.aStopAtEveryStepLeavesTheOldModelOrTheNewOne`
collects every named point of a real upgrade run on the synthetic fixture:
small files, headers, each job of each file, each file, the index, the expert link
and install, the receipt, the manifest, the checkpoint removal and the swap.
For each point the test stops a fresh copy of a 1.x install there, checks the
old model is untouched (or, after the swap, that the new one is in place),
reruns, and checks the finished 2.0 folder file by file. A stop inside or
after `ngram.bin` resumes without refetching the jobs already done.

### The switch

**`AppModelInstallDescriptor.qwen4InstallsFormatV2`**
(`Sources/TurboFieldfareApp/Core/Installation/AppModelInstallDescriptor.swift`)
was `false` here. It is `true` since 2026-12-19 (Phase 6), with one change
to the first point below: a complete 1.x install reads as `.complete` and
stays loadable, and `AppModelInstallationProbe.pendingUpgrade` offers the
update beside it. With it on:

- The probe counts a bound 2.0 folder from the pinned source, with its
  experts, as installed, and a complete 1.x install until its update. A 1.x
  install that is not complete reads as `.partial` with `qwen4UpgradeReason`,
  which the iOS download note shows.
- The install card runs `Qwen4ISTAInstall`, with progress in bytes over the
  weight files and the experts as one total. The card's ETA works from that.
- The disk check (`checkInstallRequirement`) asks for what is left to
  write. When the disk is short, the card says "Free X more storage to
  download it."
- The descriptor's sizes become 2.0's.

The probe and installer take the switch as a parameter defaulting to the
constant, so the tests drive both branches.

## Mac cross-check: the Swift installer against the reference

Run on 2026-12-19 on the M1 MacBook Air (8 GB, macOS 26.6.1), at `cd91a90`,
release build, with nothing model-owning running and 13 GiB free. The command
wrote into a folder outside the repo:

```
TurboFieldfareRepack --qwen4-ista ~/ml_projects/ista-crosscheck/qwen4.gturbo \
  --ista-files model_weights.bin,token_embd.bin
```

The output is in `swift-crosscheck.log`. Its last lines read:

```
Qwen4 2.0: wrote model_weights.bin, token_embd.bin, 2890809344 bytes, 411.3 s; each matched its pinned SHA-256
Partial folder kept; the install is not finished
```

- **Both files matched the Python reference's SHA-256 byte for byte.** The
  installer refuses to keep a file whose hash differs from its pin, so that
  is the check.
- **`resident_index.json` agrees with `layout.json` on every tensor:** name,
  type, shape, offset, size and `sourceType`, 760 of 760. File size
  1,873,690,624 B, alignment 16,384.
- The run downloaded 2.89 GB in 411 s, about 7 MB/s, against
  for the single-stream Python runs (0.6–3.2 MB/s).
- `ngram.bin` was not written on the Mac, for disk space: it is 21.76 GB
  against 13 GiB free. Its pin rests on the Python run alone. The synthetic
  tests check the Swift path over split 2.
- The folder was deleted after the comparison.

## What was run

- **Python, against the live repos:** `layout`, `small`, `hash` for each
  output, and `ngram-check`. The check ran twice: once refuting the 64-row
  padding, once confirming the packed layout.
- **The Swift cross-check** above.
- **Tests:**
  - `Scripts/test.sh --filter 'TurboFieldfareFormatTests|Qwen4ISTAInstallTests|Qwen4IQExpertInstallTests|Qwen4AffineExpertRemovalTests'`:
    74 tests in 11 suites pass, after the n-gram fix.
  - `Scripts/test.sh --filter 'TurboFieldfareAppCoreTests|TurboFieldfareMacPresentationTests'`:
    1,145 tests in 129 suites pass.
  - Full `Scripts/test.sh` at `81c8b5b`: 2,307 tests in 322 suites pass.
    It also passed at `cd91a90`, before the n-gram fix.
- **The iOS app builds** at `cd91a90` for `generic/platform=iOS` in Release
  (`-derivedDataPath build-ios`, inside the worktree). The fix after that
  commit touches only the format and repack modules.

## The real upgrade on the phone (pending Phase 5)

Do this only once the runtime reads 2.0 and the switch is on. Never delete
the app; the model lives in its container. The upgrade needs about 24.7 GB
free on top of the 1.x install.

1. Take the phone lock:
   `mkdir "<side-session-notes>/phone.lock"`.
2. Build:
   `xcodebuild -project iOS/TurboFieldfareiOS.xcodeproj -scheme TurboFieldfareiOS -configuration Release -destination 'generic/platform=iOS' -derivedDataPath build-ios -allowProvisioningUpdates build`
3. Install over the existing app:
   `xcrun devicectl device install app --device <devicectl id> build-ios/Build/Products/Release-iphoneos/TurboFieldfareiOS.app`
4. Open Settings in the app. Qwen4 should read "A one-time update to Qwen4's
   new format is ready. It downloads about 24.7 GB." Start it from the
   install card.
5. Stop it partway at least once, by leaving the app or killing it with
   `xcrun devicectl device process terminate`, and check three things:
   - the old model still loads;
   - the card still reads part-downloaded;
   - the restart resumes without refetching finished jobs.
6. When it finishes, check that the folder holds a 2.0 manifest, that the
   old `ngram.bin` (11.52 GB) is gone, that free space grew back, and that
   chat works.
7. Release the lock: `rm -r "<side-session-notes>/phone.lock"`.

## Proposed doc edits (for the coordinator)

- `docs/QWEN4_PORT.md`, on-disk layout: add the 2.0 layout above beside 1.1.
  Point to `Qwen4FormatV2.swift` as the contract.
- `docs/QWEN4_ISTA_MIGRATION.md`:
  - Mark Phases 3 and 6 as implemented behind `qwen4InstallsFormatV2`, with
    the real-phone upgrade pending Phase 5.
  - Record that the n-gram tables are packed from row 0 (head offsets
    Σ prime), with 498 trailing non-zero rows that no table addresses.
    Phase 5 should read each table's `rowOffset` from the manifest, not
    work it out.
  - Record `model_weights.bin` at 1,873,690,624 B (the plan's 1.92 GB was
    an estimate) and split 2's data offset of 192.
- `docs/RUNTIME_CONTROLS.md`: add `qwen4InstallsFormatV2` (app install
  control, default off) and the repack CLI's `--qwen4-ista` /
  `--ista-files`.
- `AGENTS.md`, "Defaults that differ by platform": nothing until the switch
  flips.
