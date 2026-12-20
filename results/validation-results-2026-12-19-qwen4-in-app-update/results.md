# Validation: Qwen4's in-app update from format 1.x to 2.0, on the phone

2026-12-19, iPhone 17, 8 GB, iOS 26.6, Release build `0ce1e03`: main after
the Phase 6 merge (72b872e), plus the `--model-update-check` launch hook.
This is Phase 6's real-device test (`docs/QWEN4_ISTA_MIGRATION.md`): the
update ran over the real 1.x install in the app's container, through the
path Settings takes (`AppModel.installModel()`).

## The run

`devicectl device process launch … --model-update-check`. The hook selects
Qwen4, unloads it, checks readiness and calls `installModel()`. Its log is
`logs/model-update.log`. The phone was on Wi-Fi and charging, with the
screen on.

| Step | Logged |
| --- | --- |
| Launch | `status=complete`, with the update offered: "A one-time update to Qwen4's new format is ready. It downloads about 24.7 GB." Readiness `ready`: required 26,236,447,798 B, available 34,883,904,418 B |
| Download | 24.43 GB fetched in 2,410 s, about 10 MB/s and steady (one progress line per 30 s) |
| End | `installed`; afterwards `status=complete upgrade=none`; free space 24.93 GB |
| Load | Qwen4 loaded from the updated folder in 1.7 s |

The folder afterwards (`devicectl device info files`) held:
- `manifest.json`, `verified-install.json` and `resident_index.json`;
- `model_weights.bin` 1.75 GiB, `token_embd.bin` 970 MiB and `ngram.bin` 20.27 GiB;
- `packed_experts_iq/` (its files kept from the 1.x install) and `tokenizer/`.

The old 1.x `model_weights.bin` (2.82 GB) and 4-bit `ngram.bin` were gone,
and there was no `.partial`, `.ista-staging` or `.part` file. The zero-byte
`qwen4.gturbo.install.lock` beside the folder dates from 2026-12-04 and is
the install lock's own file.

## The control: same text as the side-by-side 2.0 model

One short-explanation run on the updated model, with the Phase 7 arguments
(`--autorun --qwen4 --qwen4-generate --case short-explanation
--qwen4-context 8192 --slots 25 --max-new 1024`, no `--qwen4-folder`):

- `model-format=2.0`, with the same source hash as the side-by-side model
  (`sha256:c6cae00e…`);
- warm bytes 1,873,690,624;
- text SHA **`613c43db67b4f6fe`**, 533 tokens, hit rate 0.7208. This is
  byte-identical to both 2.0 runs of the Phase 7 A/B on the side-by-side
  model (`results/benchmark-results-2026-12-19-ios-qwen4-ista-resident/`).

So the in-app update produced the same model as the installer run that
Phase 5 and Phase 7 measured. Battery 100%, charging; thermal `nominal`
throughout. tok/s 8.332 is from one run and not an A/B.

## Not covered here

- **An interrupted update on the phone.** Stops at every step are covered
  by the Mac tests on synthetic folders (`Qwen4ISTAInstallTests`,
  `Qwen4UpgradeAppModelTests`); the phone run was uninterrupted.
- **The progress total.** This build still counted the linked experts in
  it (36.84 GB). Main fixed that afterwards (9f2b969), so the bar runs over
  the ~24.7 GB the update announces.
- **A fresh install of 2.0 on a phone without Qwen4,** which Phase 9's
  checks include.

## After Phase 8 (2026-12-20)

Main at `b856cce` (the 1.x runtime and the unsloth install removed), plus
`d368f18`, a hook fix, built Release and installed over the same app:

- **The updated model still reads as installed.** Phase 8 changed Qwen4's
  descriptor to name ISTA's source, and the updated folder's manifest
  carries that same source hash. The hook logged `status=complete
  upgrade=none` (`logs/model-update-after-phase8.log`), so nothing is
  re-downloaded. That run timed out waiting for an install readiness that is
  never computed when nothing is owed; `d368f18` makes the hook stop at
  "nothing-to-do" instead.
- **Same text with 1.x removed.** short-explanation, same arguments:
  `model-format=2.0`, warm bytes 1,873,690,624, text SHA
  **`613c43db67b4f6fe`**, 533 tokens, hit rate 0.7208. That is
  byte-identical to the runs above and to Phase 7's 2.0 runs
  (`logs/short-after-phase8.log`). Battery 100%/full, thermal `nominal`;
  8.688 tok/s from one run.
- **Device kernel suites on the iPhone 17:** **266 tests in 74 suites
  passed** (`logs/device-kernel-suites-phase8.log`). There were 284 in 76
  before Phase 8; the difference is the 1.x-only kernel tests deleted with
  their kernels. The Release build was reinstalled afterwards.

## The side-by-side test copy removed (2026-12-20, the user's decision)

The user approved deleting the test copy, `Documents/qwen4-v2`. That is the
format 2.0 model installed beside the real one on 2026-12-19 for Phases 5
and 7. Build `20da3ed`, Release.

- **Before:** the real install read `status=complete upgrade=none`
  (`logs/model-update-before-removal.log`). Nothing in the app's settings
  refers to the side folder: only a harness launch with `--qwen4-folder`
  opens it, and it is not remembered.
- **How:** `--autorun --qwen4 --qwen4-remove-folder --qwen4-folder qwen4-v2`,
  a harness mode added for this. It refuses anything that is not a direct
  child of Documents holding a `qwen4.gturbo` manifest, and the model's own
  folder or anything inside it. Its expert files were hard links shared with
  the real install, so removing them dropped one link each.
- **Result** (`logs/remove-test-copy.log`): free space **24,797,392,742 →
  49,451,896,678 B** (+24.65 GB). The folder was gone afterwards, the real
  install's manifest was in place, and the Documents listing showed no
  `qwen4-v2` entry.
- **After:** short-explanation on the real install, with the Phase 7
  arguments: `model-format=2.0`, warm bytes 1,873,690,624, text SHA
  **`613c43db67b4f6fe`**, 533 tokens, hit rate 0.7208. That is identical to
  the 2.0 reference (`logs/short-after-removal.log`). Battery 100%/full,
  thermal `nominal`; 8.918 tok/s from one run.
