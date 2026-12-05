# Third-party software and model terms

TurboFieldfare repository source is licensed under the
[Apache License 2.0](LICENSE). That license applies to TurboFieldfare's own source
and documentation. It does not relicense model weights or third-party
packages.

This file records the dependency review performed on 2026-07-15. It is an
attribution aid, not legal advice. Anyone distributing a compiled product must
also preserve the license and NOTICE material required by the exact dependency
versions included in that product.

## Code adapted from other projects

Prefill's matrix-unit routed-expert kernels, `prefill_routed_gate_up_tensorops`
and `prefill_routed_down_tensorops` in
`Sources/TurboFieldfare/Metal/Prefill/prefill.metal`, and the same-expert tile
builder and microbatch dispatch in
`Sources/TurboFieldfare/Kernels/Prefill/MoE/PrefillGroupedRoutedMoE.swift`, are
adapted from [zw5/ane-fieldfare](https://github.com/zw5/ane-fieldfare) commit
`587953b` ("Prefill: routed experts on the tensor units, 2048-pair
microbatches"), by zw5, licensed under the Apache License 2.0. That commit
says it was itself ported from the Flint fork. ane-fieldfare is a fork of
upstream Turbo Fieldfare. Changes here: gate and up weights are read with
2-byte loads (this repository's load-width rule), the old kernels remain as a
fallback behind `TURBO_FIELDFARE_PREFILL_ROUTED_TENSOROPS`, and the
microbatch is capped by what a chunk can route. The FP32-reference kernel
test in `Tests/TurboFieldfare/Core/Kernels/Prefill/PrefillGroupedRoutedMoETests+TensorOps.swift`
follows that commit's test.

Layer-at-a-time prefill across chunks (`PrefillLayerMajorPolicy` and
`RealForwardRunner.prefillLayerMajor`) takes its idea from zw5/ane-fieldfare
commit `c17d0c2`, which runs prefill's layers outside its chunks. No code is
taken from it. Here the routed experts also run once over the whole prompt
per layer, because this runtime's expert cache is per layer, and the order
applies only to a prompt that starts an empty KV.

## Model weights

Model weights are not included in this repository. The installer downloads
the pinned revision
`0d77464eeb233a2da68ebf9d7dc4edaac7db956d` of
[`mlx-community/gemma-4-26b-a4b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit)
and repacks it locally. Its model card describes it as an Apache-2.0
quantization of Google's Gemma 4 26B-A4B instruction checkpoint.
Google publishes Gemma 4 under the
[Apache License 2.0](https://ai.google.dev/gemma/apache_2).

The installer can also download, on request (`--source supergemma4`, or the
iPhone app's model menu), the pinned revision
`1ecb7582718b813fc4c7b5c3131b2b7053787f00` of
[`Jiunsong/supergemma4-26b-uncensored-mlx-4bit-v2`](https://huggingface.co/Jiunsong/supergemma4-26b-uncensored-mlx-4bit-v2),
a community modification of the same checkpoint in the same MLX 4-bit format.
Its repository is tagged `license:gemma` rather than Apache-2.0; check its terms
before relying on it.

The iPhone app can also download, from its model menu, the pinned revision
`f8a506500fc92edbc677b9155bf561745b85d942` of
[`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit),
an MLX quantization of Alibaba's
[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Its
repository is tagged `license:apache-2.0`.

Downloaded weights remain a separate work governed by their source terms. Do
not redistribute weights as part of TurboFieldfare releases.

## Swift package graph

The following table covers the complete graph reported by
`swift package show-dependencies` from the checked-in
[`Package.resolved`](Package.resolved). Exact revisions are recorded there.

| Package | Version | License in locked checkout |
| --- | --- | --- |
| [swift-transformers](https://github.com/huggingface/swift-transformers) | 1.3.3 | Apache-2.0 |
| [swift-jinja](https://github.com/huggingface/swift-jinja) | 2.3.6 | Apache-2.0 |
| [swift-huggingface](https://github.com/huggingface/swift-huggingface) | 0.9.0 | Apache-2.0 |
| [EventSource](https://github.com/mattt/EventSource) | 1.4.1 | MIT |
| [swift-nio](https://github.com/apple/swift-nio) | 2.101.3 | Apache-2.0; upstream NOTICE applies |
| [swift-atomics](https://github.com/apple/swift-atomics) | 1.3.0 | Apache-2.0 with Runtime Library Exception |
| [swift-collections](https://github.com/apple/swift-collections) | 1.5.1 | Apache-2.0 with Runtime Library Exception |
| [swift-system](https://github.com/apple/swift-system) | 1.6.4 | Apache-2.0 with Runtime Library Exception |
| [swift-crypto](https://github.com/apple/swift-crypto) | 4.5.0 | Apache-2.0; upstream NOTICE applies |
| [swift-asn1](https://github.com/apple/swift-asn1) | 1.7.0 | Apache-2.0; upstream NOTICE applies |
| [yyjson](https://github.com/ibireme/yyjson) | 0.12.0 | MIT |
| [SwiftMath](https://github.com/mgriebling/SwiftMath) | revision `1d2c908` | MIT; bundled math fonts are GUST and OFL |

No copyleft or custom non-commercial license was found in this resolved graph.
The dependency license files remain authoritative. For binary distribution,
collect their license and NOTICE files from the exact revisions in
`Package.resolved`; do not treat this summary as a substitute for that bundle.

## In the iPhone app

The iPhone app shows that bundle itself, under Settings → Generation →
Acknowledgements. [`Scripts/generate_acknowledgements.rb`](Scripts/generate_acknowledgements.rb)
writes it to `iOS/TurboFieldfareiOS/Acknowledgements.json` from the checkouts
at the `Package.resolved` revisions. It covers the packages compiled into the
iOS binary and the math fonts SwiftMath bundles (SIL OFL 1.1 and GUST Font
License). swift-nio, swift-asn1, swift-atomics and swift-system are resolved
but not in the app. Rerun the script after any dependency change; with
`--check` it fails while the JSON is stale, and it fails on any new package
until it is marked as linked or not.
