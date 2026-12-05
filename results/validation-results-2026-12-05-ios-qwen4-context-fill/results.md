# A Qwen4 chat filled to its 2,048-token context, on the iPhone 17

A check of what a full chat does, not a speed measurement: no prediction file. Script: `run.sh`, with
the harness's `--qwen4-fill` mode (`iOS/TurboFieldfareiOS/Qwen4Harness.swift`). Both runs: iPhone 17
(8 GB), Release, branch `qwen4` (uncommitted), 16 slots, every other default. Sampling was the app's
Qwen4 default: temperature 0.7, top-k 20, top-p 0.80, seed 1. Thinking off.

## What a full chat does, from the code

- **Nothing drops out.** A turn needs its prompt plus 256 tokens of room
  (`Qwen4Conversation.generationReserve`, the same reserve as Gemma's). A message that would not fit is
  refused before any work, and the chat is left as it was.
- **A reply stops at the cap.** The reply's budget is the smaller of max-new and the room left. At
  2,048 it stops with `contextFull`, which the app reports as `maxTokens`, as for Gemma.
- **A stored chat that is too full is not replayed.** The history row says what context it needs, and
  the conversation refuses to restore it.

## Run 1: three long answers fill it (`fill-1.log`, 20:07–20:15 UTC)

| turn | max-new | prompt | generated | KV after | stop | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 700 | 52 | 700 | 751 | max-new | 4.093 |
| 1 | 700 | 32 | 700 | 1,482 | max-new | 3.798 |
| 2 | 400 | 30 | 400 | 1,911 | max-new | 3.725 |
| 3 | — | — | — | 1,911 | **refused**: needs 1,954 + 256 | — |

- The refusal left the chat unchanged (`stale=false`). The record matched the state token for token
  (`lineage-match=true`, 1,911 tokens).
- Restoring the full chat was refused too, as the app's history would show it.
- The text stayed coherent to the last token at 1,911.
- Footprint peak was 1.857 GB, and phone-wide wired memory 5.33–5.38 GB. No `JetsamEvent` after 17:15.
- Nothing decoded near 2,048, because the fourth message did not fit, so this run did not test the
  cap itself.

## Run 2: a reply runs into the cap (`fill.log`, 20:16–20:25 UTC)

| turn | max-new | prompt | generated | KV after | stop | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 600 | 52 | 600 | 651 | max-new | 3.965 |
| 1 | 500 | 32 | 500 | 1,182 | max-new | 3.614 |
| 2 | 1,024 | 62 | **804**, the room left | **2,047** | budget = room to 2,048 | 3.602 |
| 3 | — | — | — | 2,047 | **refused**: needs 2,063 + 256 | — |

- **The cap works.** Turn 2's budget was the 804 tokens left. It wrote all of them and stopped with
  2,047 tokens in the KV, plus the last sampled token outside it (2,048). The next message was
  refused, the chat was unchanged, and the record matched the state (`lineage-match=true`, 2,047).
- **The model still sees the whole chat at the cap.** Turn 2 opened by answering where the chat
  started, about 1,200 tokens back. It named the first question and all four parts it asked for, then
  wrote the essay. The essay stayed fluent to the last token at position 2,047, where the budget cut
  it off mid-sentence. Attention is dense up to 2,051 tokens (`docs/RUNTIME_CONTROLS.md`, Qwen4
  context row), so nothing at this length tests the sparse path.
- Restoring the full chat was refused, as in run 1.
- Peak footprint 1.867 GB, wired 5.32–5.37 GB, thermal `nominal` → `fair`, no new `JetsamEvent`.

## What it means for the app

- **A Qwen4 chat holds about three long answers.** A message is accepted only while the chat plus the
  message leaves 256 tokens free, so a new message fits only while the chat is under about 1,770
  tokens. The reply to it may then run on to 2,048. Run 1 was refused at 1,911, run 2 at 2,047.
- **The refusal is clean.** No crash, no kill, no garbled text, and the chat is left exactly as it was.
- **Three messages told the user something untrue, fixed in this change:**
  - The refusal said "Raise the context length or start a new chat". Qwen4 has no longer context. It
    now says to start a new chat, or to choose a longer context in Settings if the model offers one
    (`AppInferenceError.userMessage`).
  - On the phone, a stored chat longer than the model can hold offered to raise the context to a size
    the phone or the model does not have. It now says the chat is full and to start a new one
    (`ConversationStateNotice.content`, `largestContext`).
  - Settings said that, past the context, "earliest turns drop out of the model's view". Neither model
    does that. The descriptions now say a full chat needs a new one, for Gemma too.
- Not done: dropping the oldest turns to keep a chat going. That would be a new feature, and for Qwen4
  every dropped turn costs a full replay of what is kept.
