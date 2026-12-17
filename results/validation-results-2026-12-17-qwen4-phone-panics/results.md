# iPhone 17 kernel panics since the Qwen4 port: what the panic logs show

The iPhone 17 (8 GB, iOS 26.6 23G71) panicked and rebooted four times between
2026-12-05 and 2026-12-17, each time with the same panic string. This note reads
the four `panic-full-*.ips` files and the phone's Jetsam reports, and matches
them against our runs. Nothing was run on the phone for it. Every device call
was a read-only `devicectl` listing or copy.

The raw `.ips` files are not committed, because they hold device identifiers.
[`summarize.py`](summarize.py) prints everything quoted below from a folder of
them. All times are the phone's local time (UTC+1). Harness log stamps are UTC,
because `ISO8601DateFormatter` writes UTC.

## Verdict

- **What panics:** the storage stack. `watchdogd`'s IOKit monitor found the APFS
  media and volume BSD-client nubs held busy for 60 s and panicked the kernel.
  It is a driver or kernel fault. An app using `pread`, `mmap` and Metal cannot
  legally cause it, and **our app was not in the kernel at any of the four
  panics**.
- **The trigger in every case is a system sleep/wake transition.** The panic
  header records a sleep and a wake 0–60 s before each panic. This exact panic
  string is a known macOS problem after wake from sleep on Apple Silicon
  (Apple Community threads, below). I found no iPhone report.
- **Qwen4 most likely raises the odds; it is not shown to be the cause.**
  Qwen4's memory profile drives the whole phone into **system-wide file-backed
  thrashing**, which Gemma's never did:
  - In the Jetsam reports since 2026-11-18, the Gemma app at 3.3 GB was the
    largest process 7 times, and no process was ever killed for `proc-thrashing`.
  - The Qwen4 app at 1.7–2.9 GB was the largest process 12 times. In 8 of them,
    36–175 processes were killed for `proc-thrashing`.
  - Three panics followed such a storm in the same boot. The fourth came during
    a Qwen4 run with 60–90 MB of free memory.

  n = 4, the kernel stacks cannot be symbolicated, and many storms passed
  without a panic. Treat this as a correlation with a plausible mechanism, not a
  proof.

## The four panics

From [`summarize.py`](summarize.py). "Sleep" and "wake" are the panic header's
epoch fields.

| Panic | Sleep → wake | App at the panic | Our activity before it |
| --- | --- | --- | --- |
| 12-05 01:04:22 | 01:03:22 → 01:03:22 | A suspended 1-thread stub (0.26 MB resident, 2 ms of CPU). Not doing I/O. | Qwen4 slots-32 run, launched 00:58:11. Jetsam at **00:59:02** killed it for `proc-thrashing` at 2.62 GB, with 112 processes killed for `proc-thrashing`. Panic 5 min later. |
| 12-05 11:36:12 | 11:35:10 → 11:35:11 | Suspended 1-thread stub. | No run since 07:19. Jetsam at 07:20 killed the app for `proc-thrashing` (94 processes). Panic 4 h later, in the same boot. |
| 12-13 20:58:13 | 20:57:13 → 20:57:13 | Suspended 1-thread stub. | Run `182538Z` started 19:25. Jetsam at **19:28:47** killed the app for `proc-thrashing` (175 processes). Panic 90 min later. The next run started 21:04. |
| 12-17 16:30:17 | 16:30:05 → 16:30:16 | **Not running.** | 8K fill (`150307Z`), last log line turn 6 at 16:23:51: sys-free 58–92 MB and **sys-wired 5.48–5.75 GB** every turn (1.88 GB before load). The app died after 16:23:51 and left no Jetsam or crash report. |

In all four, the panicked task is `watchdogd` (pid 61), and the panicked thread
is its `monitoring_iokit` queue.

On the 12-17 panic, the 60 s busy window opened at or before 16:29:17, **before**
the sleep at 16:30:05. So that time storage was wedged before the sleep, which
does not fit a purely wake-triggered bug. The other three fit one: sleep and
wake in the same second, then exactly 60 s to the panic.

### Threads blocked uninterruptibly

These are the threads not waiting on a continuation. They are named by thread
and by kext UUID, which I could not symbolicate.

- **12-05 01:04:** `milod`'s SQLite queue is blocked inside the APFS kext, the
  same UUID as `apfs_transaction_flusher` on 12-17. File I/O from an unrelated
  daemon was stuck.
- **12-17:**
  - `IOPCIConfigurator`, plus a high-priority kernel thread call running through
    the same kext. That kext is most likely IOPCIFamily, judging from the thread
    name. Storage on the iPhone is NVMe over the SoC's PCIe link.
  - `wifid` and `aned` are blocked too.
- **The other two panics** show only the normal idle kernel waits.

No `TurboFieldfareiOS` thread appears in any of these lists.

## Was the app running Qwen4, and doing what?

- **12-05 01:04:** a Qwen4 harness run had been killed 5 min earlier, during
  load and prefill. It was thrashing the mmapped resident weights and had not
  produced a token.
- **12-05 11:36 and 12-13 20:58:** no run was in flight. The last one had been
  killed by Jetsam 4 h and 90 min earlier. The suspended stub does not
  run code.
- **12-17 16:30:** a Qwen4 decode run, turn 7 of the 8K fill. The app was gone
  before the panic.
- **First-load SHA-256 hashing:** not involved. Qwen4's load path has no
  per-layer-file hash (`Qwen4Model.swift` load, around lines 120–160).

## Qwen4's I/O against Gemma's

Located with the codebase search, then spot-read.

| Candidate | Gemma | Qwen4 | Fits all four panics? |
| --- | --- | --- | --- |
| `F_NOCACHE` `pread`, concurrent misses (`concurrentPerform`, `PreadExpertStreamer.swift` ~470–500) | same code | same code | No difference, and the app was not reading at any panic. |
| IQ3_XXS expert read sizes | n/a | since 2026-12-12/13 | No. The two 12-05 panics predate the IQ experts. |
| GPU keep-alive | n/a | on since 2026-12-14 | No. Three panics predate it. |
| First-load SHA-256 | per layer file | none | No. |
| Resident weights `mmap` (`ResidentBuffer.swift` 40–75: `MAP_PRIVATE`, `POSIX_MADV_RANDOM`, `bytesNoCopy` MTLBuffer) | 1.26 GiB | **3.03 GB** | **Yes, by the memory signature:** the 8 of 12 Qwen4 Jetsam events with `proc-thrashing` storms, against 0 of 7 for Gemma. |
| Warm-up `read` of the whole resident file on every load (`Qwen4Model.swift` 157–180, default since 12-05) | none | 3.03 GB in 8 MiB `pread`s | Adds load-time storage traffic. It runs before the GPU uses the pages, so it cannot explain the 12-17 panic, which came mid-run. |

The mechanism I'd bet on:

1. The GPU uses the 3.03 GB mapping, so it stays resident and most of it wired.
   sys-wired went from 1.9 to 5.5–5.75 GB on 12-17.
2. That leaves the rest of the system 400–600 MB of file-backed memory and under
   100 MB free.
3. Every other process then thrashes on its own pages, which Jetsam reports as
   `proc-thrashing`, and the storage stack serves a flood of page-ins with
   almost no free memory.
4. A wake transition under that load, or soon after it, hits a storage or PCIe
   wake bug in iOS 26.6 that is otherwise rare.

Gemma's 1.26 GiB mapping never produced this pattern.

## Proposed mitigations

None of these has been tried.

1. **Lower Qwen4's pressure on the iPhone 17:**
   - The 4-bit resident projections already listed in
     `benchmark-results-2026-12-05-ios-qwen4-slots/results.md`. They would cut
     the 3.03 GB mapping, but they are a quality trade to measure, and opt-in.
   - Or fewer slots for long-context runs.

   A run whose `mem` lines show sys-free under ~100 MB is in the regime where
   every panic so far happened.
2. **Treat a reboot as a result.**
   - The 12-05 slots-32 row in `MEASUREMENTS.md` reads "no token in ~30 min".
     The phone had in fact panicked 6 minutes into the run.
   - A/B scripts should compare the phone's boot time, or look for a new
     `panic-full-*.ips`, before calling a run stalled.
3. **Keep the phone on the charger and awake through runs.** On 12-17 the
   battery was at 20%, unplugged. Low Power Mode, which iOS offers at 20%,
   forces a short auto-lock, so the phone could sleep once the harness's
   idle-timer override died with the app. That is unverified.
4. **File a Feedback Assistant report with Apple.** Attach the four panic files
   and a sysdiagnose. The kernel stacks need Apple's symbols.

## Reproducing it (needs the phone, so not done)

Panics are rare: four in 13 days of heavy use. A targeted attempt is to:

1. drive a `proc-thrashing` storm on purpose (Qwen4 at 32 slots);
2. then let the phone sleep;
3. repeat N times;
4. compare against the same number of sleeps after a Gemma run at 32 slots.

This waits until the sparse-attention session has finished with the phone.

## A correction to `MEASUREMENTS.md` (not edited: append-only)

The 2026-12-04/05 Qwen4 slots rows matched UTC run stamps against Jetsam reports
named in local time:

- **Slots 32**, stamp `235811Z`, launched 00:58 local:
  - Jetsam killed it at 00:59:02, 51 s in, for `proc-thrashing` at 2.62 GB
    (`rpages` 159,884).
  - The phone then panicked at 01:04.
  - The figure the row quotes, 2.12 GB / `rpages` 129,682, is from the
    23:58:53 event, which belongs to the 22:58Z run.
- **Slots 40**, stamp `003153Z`, launched 01:31 local:
  - It was killed at 01:32:19, about 26 s in, for `vm-pageshortage` at
    2.88 GB.
  - It did not run 27 min.

Neither changes the conclusion that more than 24 slots does not fit.

## Limits

- The phone keeps crash logs only from 2026-11-18. It ran no harness runs
  between 11-18 and 12-03, so the logs cannot confirm "Gemma never panicked".
  That rests on the user's memory and the absence of reboots in November.
- The kernel frames cannot be symbolicated. Kext identities are inferred from
  thread names.
- How the 12-17 app died (Jetsam, crash or watchdog) is unknown, because no
  report was written. With storage hung, none could have been.

Sources on the macOS reports:
[Apple Community 253547001](https://discussions.apple.com/thread/253547001),
[Apple Community 254719355](https://discussions.apple.com/thread/254719355).
