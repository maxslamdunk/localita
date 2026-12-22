# App Store Connect: what to enter

The text and answers for Localita's TestFlight and App Store pages. Copy them
into App Store Connect, and change them here first when they change, so the
listing, the app and the privacy policy keep saying the same thing.

The privacy answers must agree with `iOS/TurboFieldfareiOS/PrivacyInfo.xcprivacy`
and the policy at <https://localita.maxslamdunk.workers.dev/privacy>
(`server/benchmark-worker/src/privacy.ts`).

## The app record

| Field | Value |
| --- | --- |
| Platform | iOS |
| Name | Localita |
| Primary language | English (U.S.) |
| Bundle ID | `io.github.maxslamdunk.Localita` |
| SKU | `localita-ios` (internal, never shown) |
| User access | Full access |

## TestFlight

These are needed before external testers can join, and they go to Beta App
Review. Internal testers need none of them.

**Public link:** <https://testflight.apple.com/join/2CPVFQuU>, no tester
limit. Build 1.0 (2) passed Beta App Review by 2026-10-30.

**Beta App Description**

> Localita runs Google's Gemma 4 26B-A4B, a 26-billion-parameter AI model,
> entirely on your iPhone. Chats and photos never leave the phone, and once
> the model is downloaded the app works offline.
>
> It has been tested on an iPhone with 8 GB of memory (iPhone 15 Pro or
> later). It may also work, more slowly, on a 6 GB iPhone with fewer expert
> slots in Settings; if you try one, please tell us how it went. It needs
> about 16 GB of free storage for a one-time download of about 15 GB.
>
> It can also run Alibaba's Qwen4 35B-A3B, an optional second model of about
> 37 GB. Qwen4 reads text only, and one chat holds about 8,000 tokens.

**Feedback Email:** maximvoronin8@gmail.com

**Privacy Policy URL:** <https://localita.maxslamdunk.workers.dev/privacy>

**Marketing URL:** <https://github.com/maxslamdunk/localita>

**What to Test** (first build)

> Thanks for trying Localita. Please try:
>
> - The download: about 15 GB, on Wi-Fi. Leave the app and come back; it
>   should keep going and resume if it stops.
> - Chatting, including long replies and a photo (after installing image
>   support in Settings → Models).
> - Switching apps mid-reply: the reply should continue in a small Picture in
>   Picture window. This needs Start PiP Automatically on in the iPhone's
>   Settings → General → Picture in Picture (it is on unless you turned it off).
> - Settings → Models → Benchmark, if you have 15 minutes with the phone on a
>   table. Sending the result is optional.
> - On an iPhone with 12 GB of memory, such as an iPhone 17 Pro: Run Settings
>   Sweep on the same screen, about 80 minutes on a charger. It shows which
>   memory settings suit that iPhone.
>
> If the app closes by itself, please say what you were doing and which
> iPhone you have.

**What to Test** (build 12)

> This build changes how Qwen4's files are stored.
>
> - If Qwen4 is already on your iPhone, it needs a one-time update before it
>   can be used again. In Settings → Models, Qwen4's row reads "Update
>   needed"; tap its download button. It downloads about 24.7 GB, about 33
>   minutes at 100 Mbit/s, and needs about 26.2 GB free. Until it finishes,
>   Qwen4 cannot be used; Gemma 4 works as before. You can leave the app and
>   come back; it resumes.
> - A new download of Qwen4 is about 37 GB, about 50 minutes at
>   100 Mbit/s, and needs about 38 GB free.
> - Qwen4 chats now hold about 8,000 tokens, four times as much as before.
>   Please try a long chat.
> - In Settings you can now pick any number, within the range shown, for
>   Qwen4's expert slots and context and for Gemma 4's expert slots. High
>   values can make iOS close the app.
> - Each finished reply now shows its speed, time to first token (TTFT) and
>   token count.
> - The speed shown while a reply is written no longer counts the time the
>   iPhone was locked or the app was in the background.
>
> If the app closes by itself, please say what you were doing and which
> iPhone you have. If you can, also send the file app-memory.log from the
> Files app (On My iPhone → Localita). It records times,
> the model and its settings, reply lengths, memory, battery and temperature
> state, and when the app was in the background or the iPhone was locked. It
> holds no chat text.

**What to Test** (build 9, the first Qwen4 build; its figures are that build's)

> This build adds a second model, Alibaba's Qwen4 35B-A3B. Please try:
>
> - Settings → Models → Qwen4: a one-time download of about 27 GB, about 40
>   minutes at 100 Mbit/s. It needs about 29 GB free.
> - Chatting with Qwen4. It reads text only, and one chat holds about three
>   long answers; after that the app asks you to start a new chat.
> - Settings → Generation: each model now keeps its own settings. Pick a
>   model at the top to change its settings.
> - Switching between Gemma 4 and Qwen4 from the chat menu.
>
> If the app closes by itself, please say what you were doing and which
> iPhone you have.

Build 12's Qwen4 figures: the fresh install is 36,864,293,142 B: the three
weight files (24,651,296,768 B) and five small files (20,154,646 B) in
`Qwen4ISTASource.pinned`, plus the i-quant experts (12,192,841,728 B) in
`Qwen4IQExpertTable`. The app asks for that plus 128 MiB of range staging
and a 1 GiB reserve, 38.07 GB. The update downloads the weight and small
files, 24,671,451,414 B, and hard-links the experts it already has; on the
iPhone 17 it asked for 26,236,447,798 B free and
fetched 24.43 GB in 2,410 s
(`results/validation-results-2026-12-19-qwen4-in-app-update/results.md`).
The context is 8,192 tokens (`AppModelSettingsProfile.qwen4ContextTokens`).
Minutes at 100 Mbit/s are bytes × 8 / 10⁸.

**Notes for the reviewer** (Beta App Review Information, and later App Review)

> Localita is an offline chat app. The AI model runs on the device.
>
> On first launch the app downloads the model from Hugging Face, a one-time
> download of about 15 GB, about 20 minutes at 100 Mbit/s, and
> needs about 16 GB of free storage. Please review it on an iPhone with 8 GB
> of memory (iPhone 15 Pro, iPhone 16 or iPhone 17 families), where it has
> been tested. On a 6 GB iPhone it warns that it is untested there and
> suggests fewer expert slots. The increased-memory-limit
> entitlement is needed because the model's resident weights and cache take
> about 3.3 GB.
>
> No account or sign-in is needed. The only data that can leave the phone is
> an optional benchmark result (speed and memory figures, no chat text), sent
> only when the user taps Send after seeing it.
>
> An optional second model, Qwen4 35B-A3B (about 37 GB, text only), can be
> downloaded from Settings → Models. It is not needed to review the app.
>
> The model weights are data read by the app's own Metal code. The app does
> not download or run executable code.

Sign-in required: no. Contact details: your name, phone number and email, which
only Apple sees.

## The App Store page

| Field | Limit | Value |
| --- | --- | --- |
| Subtitle | 30 | Offline AI chat on your iPhone |
| Primary category | | Productivity |
| Secondary category | | Utilities |
| Price | | Free |
| Copyright | | 2026 Maxim Voronin |
| Support URL | | <https://github.com/maxslamdunk/localita> |
| Keywords | 100 | `offline,private,local,llm,ai chat,chatbot,on-device,no internet,assistant,ai model` |

Keywords leave out "Gemma" and "Google": Apple rejects other companies'
trademarks in keywords. The description may name the model, as below.

**Promotional text** (170, can change without a new build)

> A 26-billion-parameter AI model that runs entirely on your iPhone. No
> account, no cloud, no tracking.

**Description** (4,000)

> Localita is an offline AI chat app. It runs Google's Gemma 4 26B-A4B, a
> 26-billion-parameter model, on the iPhone itself. What you type and the
> photos you share never leave the phone, and once the model is downloaded
> the app works without a connection.
>
> PRIVATE BY DESIGN
> • Chats, photos and the model stay on your iPhone.
> • No account, no analytics, no tracking.
> • The only thing that can be sent is an optional benchmark result, and only
>   after you have seen exactly what it holds.
>
> WHAT IT DOES
> • Chat with Gemma 4. Replies render Markdown, code, tables and math.
> • Ask about photos, with an optional image pack of about 1.1 GB.
> • Keep a reply going when you switch apps, in a small Picture in Picture
>   window.
> • Install other builds of the same model from Hugging Face.
> • Adjust temperature, top-K and top-P.
> • Run the built-in benchmark to see how fast your iPhone runs the model.
>
> WHAT TO EXPECT
> Replies come at roughly reading pace, about four to five words a second
> on an iPhone 17. That is slower than a cloud chatbot, and it is the trade for
> keeping everything on the phone.
>
> REQUIREMENTS
> • Tested on an iPhone with 8 GB of memory: iPhone 15 Pro or later.
> • On a 6 GB iPhone it is untested. It may work, more slowly, with fewer
>   expert slots in Settings.
> • About 16 GB of free storage for the one-time download of about 15 GB.
>
> OPEN SOURCE
> Localita is open source under the Apache 2.0 license, and derived from
> TurboFieldfare by drumih. Gemma is a trademark of Google LLC. Localita is not
> affiliated with or endorsed by Google.

"Four to five words a second" is the README's 5.2–6.3 tokens/s
(`results/validation-results-2026-10-13-ios-in-app-benchmark/`) at about
0.75 English words per token. Change it if the numbers move. Drop the
"open source" paragraph if the repository is not public by submission.

**Screenshots:** App Store Connect wants the 6.9-inch iPhone size,
1320 × 2868, and scales it down for smaller phones. The iPhone 17 takes
1206 × 2622, the same shape within 0.1%, so its screenshots can be scaled up
to 1320 × 2868. The simulator cannot run the model.

## App Privacy

**Data collection:** Yes, the app collects data.

| Data type | Linked to the user | Used for tracking | Purpose |
| --- | --- | --- | --- |
| Diagnostics → Performance Data | No | No | App Functionality |
| Diagnostics → Other Diagnostic Data | No | No | App Functionality |

What a sent report holds: speed and memory figures per prompt, the run's
settings, the phone model, total memory, iOS and app versions, battery and
thermal state, and hashes of the prompts and outputs. It holds no chat text
and no identifier. The purpose is App Functionality rather than Analytics,
because Apple's definition of App Functionality includes improving
performance, and Analytics is about user behavior, which a report does not
contain.

The resulting label reads "Data Not Linked to You: Diagnostics".

## Other answers

- **Export compliance:** `ITSAppUsesNonExemptEncryption` is `NO` in the
  build, so App Store Connect does not ask. The app's only encryption is
  HTTPS through the system.
- **Age rating:** answer as a general-purpose chat model that can write about
  any topic. Expect a high rating; that is normal for open chat apps.
- **Availability:** leave out China mainland, where generative AI apps need a
  government licence.
- **EU Digital Services Act:** App Store Connect asks whether you are a
  trader. A trader's address and phone number are shown on the EU store page.
  A free, open-source app from an individual is usually not a trader, but this
  is your call.
- **Content rights:** the app downloads third-party content (the model).
  Gemma 4 is Apache 2.0; see `THIRD_PARTY_NOTICES.md`.
