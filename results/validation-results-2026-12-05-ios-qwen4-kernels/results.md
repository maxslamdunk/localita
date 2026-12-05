# Device kernel suites with the Qwen4 kernels on the iPhone 17

The Qwen4 port's kernels run on the phone's Apple10 GPU. The device test bundle compiles
`Tests/TurboFieldfare/Core/Kernels/**`, so the Qwen4 kernel tests run there beside Gemma's.

This run covers the two new `.metal` kernels of 2026-12-05:
- the one-token int8 GEMV (`qwen4_linear.metal`);
- the prefill matrix-unit kernel `qwen4_mpp_int8_affine_f16` (`tensorops.metal`).

Each is tested against the CPU reference in `Qwen4LinearTests`.

## Run

- iPhone 17 (8 GB), iOS 26.6, Debug.
- Branch `qwen4` at `23df7ce` plus uncommitted work.
- `xcodebuild test -project iOS/TurboFieldfareiOS.xcodeproj -scheme TurboFieldfareiOS -destination
  'id=<udid>'`.

## Result

**218 tests in 61 suites passed in 297 s.** The bundle had 179 tests in 51 suites on 2026-10-01.

The 9 Qwen4 suites all passed:
- `Qwen4LinearTests`;
- `Qwen4RouterTests`;
- `Qwen4RoutedExpertsTests`;
- `Qwen4RoutedExpertsPrefillTests`;
- `Qwen4GatedDeltaNetTests`;
- `Qwen4FullAttentionTests`;
- `Qwen4HyperConnectionTests`;
- `Qwen4PLETests`;
- `Qwen4Int5PackingTests`.

`Qwen4LinearTests` also checks that the linear layer picks the matrix-unit path exactly where the
device builds the tensor pipelines. So on the phone its prefill shapes ran the matrix-unit kernel.

Log: `device-tests.log` (the test lines of the run).
