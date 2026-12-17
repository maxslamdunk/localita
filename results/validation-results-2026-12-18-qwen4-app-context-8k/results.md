# Smoke test: Qwen4 at 8,192 tokens in the app

The user chose 8,192 as the app's Qwen4 context on 2026-12-18
(`AppModelSettingsProfile.qwen4ContextTokens`, 2,048 before). The evidence
for the choice is in `results/validation-results-2026-12-17-qwen4-sparse-attention/`
and `results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`.

This folder is one **smoke test**, not a measurement: the app's own chat path
(`AppModel`, the app's stored Qwen4 settings) grown past 2,048 tokens.

- iPhone 17, 8 GB, iOS 26.6; Release; the app as installed, on Qwen4 with its
  settings (16 slots).
- Launch: `xcrun devicectl device process launch --terminate-existing
  io.github.maxslamdunk.Localita --context-fill-check`
  (`iOS/TurboFieldfareiOS/ContextFillCheck.swift`), 2026-12-17T23:13:46Z.
- The app loaded Qwen4 at `context=8192 effective=8192`. One chat, three
  ~700-word requests: **1,049 → 2,078 → 3,184 tokens**, no refusal, no error,
  the chat `continuable` after each turn. Under the old 2,048 cap the third
  message would have been refused. The check then deleted its chat.

Log: `logs/context-fill-smoke.log`.
