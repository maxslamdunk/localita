# Qwen4 i-quant expert install: checked against the real source

2026-12-13. Not a performance run: a correctness check of `Qwen4IQExpertInstall`,
the app's install path for ISTA's IQ3_XXS routed experts (the Qwen4 default
since today), without downloading the whole 11.36 GiB.

## What was checked

The installer reads a pinned table (`Qwen4IQExpertTable`, written by
`Scripts/generate_qwen4_iq_install_table.py`). It lists where each text
layer's three expert tensors sit in
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@44ffdcf79f095f919c39039aec829d7591813fe9`,
shard 1, which holds all 123 expert tensors. It also lists the SHA-256 that
`gguf_experts_relayout.py` recorded for each layer file
(`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/raw/iq_layout.json`).
A layer file that hashes differently fails the install. So one real layer
that passes checks three things against the files the quality and speed runs
used: the table's offsets, the relayout, and the fetch.

Layer 1, the smallest (stride 737,280 B, 188,743,680 B):

| Where | Result | Time |
| --- | --- | --- |
| Mac, `TurboFieldfareRepack --qwen4-iq-experts <dir> --iq-layers 1` | written, SHA-256 matched | 111.5 s |
| Mac, same again | kept, 0 bytes fetched | 0.2 s |
| iPhone 17, harness `--qwen4-iq-install --qwen4-iq-layers 1 --qwen4-iq-check-folder iq-install-check` | written, SHA-256 matched (`phone-layer1-fetch.log`) | 105 s |
| iPhone 17, same again | kept, 0 bytes fetched; check folder removed (`phone-layer1-resume.log`) | 0.2 s |

Both links ran at about 1.7–1.8 MB/s with 16 concurrent range requests. At
that rate the whole set takes about 1.9 hours. The rate is likely set by the
link and Hugging Face rather than by the installer, but that was not measured.

The rest is covered by `Qwen4IQExpertInstallTests`, against a fake Hugging
Face server:

- a full install writes the relayout byte for byte and the layout file last,
  then renames the folder into place;
- a subset of layers stays in the partial folder, and a later full run keeps
  those layers;
- a layer that hashes wrong fails and is not kept;
- a different commit is refused;
- the ISTA table is consistent, with strides summing to 47,628,288 B.

## Not checked

- **The app's own install flow on the phone.** That flow probes the
  installed model, then runs the repack (skipped when complete) and the
  i-quant experts in turn. This phone already has the experts, so the app
  sees Qwen4 as complete and offers no download. A model installed before
  2026-12-13 shows as part-downloaded, and its download fetches only the
  experts. The code path is the same `Qwen4IQExpertInstall.run` the harness
  ran.
- **All 40 layers end to end.** Only layer 1 was fetched for real. The
  other 39 are trusted to the same table, generated from the GGUF header and
  checked layer by layer against the recorded layout.

## Later the same day: the i-quant experts are the only ones

The user chose ISTA's experts as Qwen4's only experts, for simplicity. The
repack no longer downloads or writes the source's affine routed experts, and
the manifest is version 1.1, without `experts` or `packed_experts/`. The
runtime loads only `packed_experts_iq/` and fails without it. A fresh install
is now about 26.8 GB: the repack without the affine experts, 14.57 GB
(13.57 GiB; with them it was 34.06 GB, of which they were 19.49 GB, the free
space their removal gave back below), plus 12.19 GB (11.36 GiB) of i-quant
experts. *(Corrected 2026-12-18: this sentence first read "14.57 GB repacked,
less the 19.49 GB of affine experts", which subtracted the experts twice.)*

An install made before then is cleaned up once its i-quant experts are in
place (`Qwen4AffineExpertRemoval`). The receipt is rewritten for the new
manifest, then the manifest, then `packed_experts/` is deleted. A stop
between the first two is finished by the next run, which the installer makes
before it checks the repack.

| Where | Result |
| --- | --- |
| Mac, on copies of the iPhone's real `manifest.json` and `verified-install.json` | 1.1 manifest, no affine entries, receipt bound to it, file set matching |
| iPhone 17, harness `--qwen4-iq-install` on the installed model (`phone-affine-removal.log`) | `packed_experts/` gone in 2.5 s; free space 45.29 → 64.78 GB; manifest 1.1, receipt bound, every other file entry unchanged |
| iPhone 17, `--qwen4-generate --case short-explanation --slots 25` afterwards (`phone-after-removal-short.log`) | loads from `packed_experts_iq/` alone; 559 tokens of coherent text, 6.071 tok/s, one run, not a speed figure |

The app runs the same removal when it loads Qwen4 and when it installs the
i-quant experts. Its own install screen was not exercised here.
