import CryptoKit
import Foundation
import Metal
import UIKit
import os
import TurboFieldfare
import TurboFieldfareAppCore

// Track A step 3: the smallest thing that can load the real model on the phone
// and generate from it. No optimization, 16 expert-cache slots, Mac parity —
// the point is a zero-loss reference on the device, which is the instrument
// Track B cannot work without.

/// Where `devicectl` pushes the model. This is the path
/// `AppModelLocation.resolve` already falls through to for a standalone app —
/// inside a bundle the package-root probe cannot match, so it lands here.
enum ModelLocation {
    static var directory: URL {
        directory(named: folderName)
    }

    /// Where the model folders live. Everything the model owns is under here;
    /// so are the conversations and the settings file.
    static var root: URL {
        FileManager.default.urls(for: .applicationSupportDirectory,
                                 in: .userDomainMask)[0]
            .appendingPathComponent("TurboFieldfare", isDirectory: true)
    }

    /// One model folder beside the others. Every text model installs into its
    /// own, so they share the conversations and the settings file.
    static func directory(named name: String) -> URL {
        root.appendingPathComponent(name, isDirectory: true)
    }

    /// The folder picked in the chat's model menu, remembered across launches.
    static let selectedFolderDefaultsKey = "selectedModelFolder"

    /// Whether `--model-dir` pinned the folder, in which case the menu's
    /// choice is not remembered over it.
    static var isFolderPinnedByLaunchArgument: Bool {
        launchArgumentFolderName != nil
    }

    static func rememberSelectedFolder(_ name: String) {
        guard isValidFolderName(name) else { return }
        UserDefaults.standard.set(name, forKey: selectedFolderDefaultsKey)
    }

    /// `--select-model-dir <name>` makes a folder the remembered choice, as if
    /// it had been picked in the model menu, so it stays after the app is
    /// killed and reopened from the home screen. Test-only: it is how a
    /// download into a test folder is resumed by a plain relaunch. Picking a
    /// model in the menu replaces it, as any choice does.
    ///
    /// `--remove-test-model-dir <name>` deletes such a test download, with
    /// its partial download, checkpoint and lock, before anything opens it.
    /// Only a name containing `-bgtest` is accepted, so it can never reach a
    /// real model; the app has no Delete for models yet. Applied before
    /// `--select-model-dir`, so the two together start a test afresh.
    static func applyLaunchArguments() {
        let arguments = LaunchArguments.all
        if let flag = arguments.firstIndex(of: "--remove-test-model-dir"),
           arguments.indices.contains(flag + 1) {
            removeTestFolder(arguments[flag + 1])
        }
        if let flag = arguments.firstIndex(of: "--select-model-dir"),
           arguments.indices.contains(flag + 1) {
            rememberSelectedFolder(arguments[flag + 1])
        }
    }

    private static func removeTestFolder(_ name: String) {
        guard isValidFolderName(name), name.contains("-bgtest") else { return }
        for suffix in ["", ".partial", ".install.lock", ".resume.json"] {
            try? FileManager.default.removeItem(
                at: root.appendingPathComponent(name + suffix))
        }
        if UserDefaults.standard.string(forKey: selectedFolderDefaultsKey) == name {
            UserDefaults.standard.removeObject(forKey: selectedFolderDefaultsKey)
        }
    }

    /// `--model-dir <name>` points the app at a different folder beside the
    /// usual one. Test-only: it lets the in-app download run for real on a
    /// phone that already holds the side-loaded model, without touching it,
    /// and lets the harness benchmark the downloaded copy. A name with a path
    /// separator is ignored rather than allowed to escape the folder.
    private static var launchArgumentFolderName: String? {
        let arguments = LaunchArguments.all
        if let flag = arguments.firstIndex(of: "--model-dir"),
           arguments.indices.contains(flag + 1),
           isValidFolderName(arguments[flag + 1]) {
            return arguments[flag + 1]
        }
        return nil
    }

    static var folderName: String {
        if let pinned = launchArgumentFolderName { return pinned }
        if let saved = UserDefaults.standard.string(forKey: selectedFolderDefaultsKey),
           isValidFolderName(saved) {
            return saved
        }
        return defaultFolderName
    }

    static let defaultFolderName = "gemma4.gturbo"

    /// The folder the Gemma harness benchmarks. The menu's remembered choice
    /// can be the Qwen4 folder, which the Gemma path cannot read (its
    /// tokenizer is not Gemma's), so a plain `--autorun` failed after the user
    /// had picked Qwen4 in the chat. It now benchmarks the Gemma folder in
    /// that case, as it did before Qwen4 had a menu entry. `--model-dir` still
    /// wins, and Qwen4 runs take `--qwen4`.
    static var gemmaHarnessDirectory: URL {
        if let pinned = launchArgumentFolderName { return directory(named: pinned) }
        let name = folderName
        return directory(named: name == Qwen4DeviceInstall.folderName ? defaultFolderName : name)
    }

    private static func isValidFolderName(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && name.hasSuffix(".gturbo")
    }
}

/// `phys_footprint` and the jetsam headroom, the two numbers A1 was measured in.
enum Mem {
    static func footprint() -> UInt64 { vmInfo()?.phys_footprint ?? 0 }

    /// The kernel's own high-water mark for `phys_footprint` over the process's
    /// life. Jetsam acts on the peak. A footprint sampled every 16 tokens can
    /// miss a spike inside prefill, where nothing is sampled at all.
    static func peak() -> UInt64 { UInt64(max(0, vmInfo()?.ledger_phys_footprint_peak ?? 0)) }

    private static func vmInfo() -> task_vm_info_data_t? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info : nil
    }

    static func available() -> Int { os_proc_available_memory() }

    /// ⚠️ With the increased-memory-limit entitlement this overstates the real
    /// kill point by ~841 MB (measured 2026-09-16). Log it, never size against it.
    static func line() -> String {
        "footprint=\(footprint()) peak=\(peak()) available=\(available())"
            + system()
    }

    /// Phone-wide VM counters, in MB, plus cumulative compressor traffic.
    ///
    /// Added 2026-09-24, after the app was killed for `proc-thrashing` at
    /// 4.44 GB, 1.2 GB under its own ceiling. The kill report showed 49 MB
    /// free, 3.29 GB wired, and a compressor with 14M compressions. These are
    /// the counters that separate "the app is too big" from "the app's pages
    /// are cycling through the compressor". Other processes' memory cannot be
    /// read from inside the sandbox; these host-wide totals can.
    private static func system() -> String {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return " sys=unavailable" }
        let page = UInt64(vm_kernel_page_size)
        func mb(_ pages: natural_t) -> UInt64 { UInt64(pages) * page / 1_000_000 }
        return " sys-free=\(mb(stats.free_count))"
            + " sys-wired=\(mb(stats.wire_count))"
            + " sys-compressor=\(mb(stats.compressor_page_count))"
            + " sys-filebacked=\(mb(stats.external_page_count))"
            + " compressions=\(stats.compressions)"
            + " decompressions=\(stats.decompressions)"
            + AppMemoryLog.counterFields()
    }
}

/// One case of the frozen `real-generation-v1` set. The app bundles the
/// canonical files from `docs/benchmark-prompts/` itself (the Xcode project
/// points at that folder, so there is no second copy to drift), and a file
/// pushed to `Documents/prompts` with `devicectl` still takes precedence. The
/// protocol's whole point is that everyone generates from the same bytes, so
/// the file's SHA-256 is logged, making the run self-verifying against
/// `docs/COMMUNITY_BENCHMARKS.md`.
enum PromptCase {
    struct MessageJSON: Decodable {
        let role: String
        let content: String
    }

    static func directory() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("prompts", isDirectory: true)
    }

    /// Returns the decoded messages and the file's SHA-256, so the log records
    /// which frozen bytes produced the number.
    static func load(_ caseID: String) throws -> (messages: [GFTokenizer.Message], sha256: String) {
        let pushed = directory().appendingPathComponent("\(caseID).json")
        guard let url = FileManager.default.fileExists(atPath: pushed.path) ? pushed
                : Bundle.main.url(forResource: caseID, withExtension: "json") else {
            throw HarnessError.badPromptCase("no \(caseID).json pushed or bundled")
        }
        let data = try Data(contentsOf: url)
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let decoded = try JSONDecoder().decode([MessageJSON].self, from: data)
        let messages: [GFTokenizer.Message] = try decoded.map {
            guard let role = GFTokenizer.Role(rawValue: $0.role) else {
                throw HarnessError.badPromptCase("unknown role \($0.role) in \(caseID).json")
            }
            return GFTokenizer.Message(role: role, content: $0.content)
        }
        return (messages, digest)
    }
}

/// The device conditions that make one run incomparable with another. The A1
/// and B1 probes logged thermal state and battery beside every point for this
/// reason; a decode run needs them on the same grounds. Free space is here
/// because `devicectl` reports total capacity only, and the model is ~14.3 GB.
enum DeviceState {
    /// Queried against `Documents`, which exists from first launch. Asking
    /// `Application Support` returned nil in a fresh container — the directory
    /// is not created until something writes there — and the harness logged a
    /// useless `free=-1`. The figure is volume-wide, so any existing URL on it
    /// gives the same answer.
    static func freeSpaceBytes() -> Int64 {
        let url = FileManager.default.urls(for: .documentDirectory,
                                           in: .userDomainMask)[0]
        let values = try? url.resourceValues(
            forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? -1
    }

    static func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    /// Low Power Mode caps CPU/GPU clocks, so a run taken with it on is not
    /// comparable with one taken without it — and nothing else in the log
    /// would show why.
    static func lowPower() -> String {
        ProcessInfo.processInfo.isLowPowerModeEnabled ? "on" : "off"
    }

    /// Seconds since boot. The entitled jetsam point was highest right after a
    /// reboot (2026-09-16), so memory-sensitive runs are not comparable across
    /// a restart without knowing this.
    static func uptime() -> Int { Int(ProcessInfo.processInfo.systemUptime) }

    static func battery() -> String {
        UIDevice.current.isBatteryMonitoringEnabled = true
        let level = Int((UIDevice.current.batteryLevel * 100).rounded())
        switch UIDevice.current.batteryState {
        case .charging: return "\(level)%/charging"
        case .full: return "\(level)%/full"
        case .unplugged: return "\(level)%/unplugged"
        default: return "\(level)%/unknown"
        }
    }
}

struct HarnessSettings {
    /// The benchmark protocol passes `--max-context 4096` explicitly, so the
    /// measured rows are 4K regardless of the 8K CLI default.
    var maxContext = 4096
    var maxNewTokens = 128
    /// The platform's production default, **not** a literal. On iOS that was
    /// 32 from 2026-09-16 and is 24 since 2026-09-24, so a run comparable with
    /// the 32-slot rows passes `--slots 32`. Hardcoding 16
    /// here would silently override the shared constant and hold every device
    /// run at the old value while the runtime claimed otherwise — which is
    /// exactly the drift the constant exists to prevent.
    var expertCacheSlots = RuntimeConfiguration.productionExpertCacheSlots
    /// The `miss:<t>` expert-skip threshold, nil for off; the production
    /// default unless the in-app sweep sets it. `--expert-skip` still
    /// overrides it, through the environment.
    var expertSkipMissThreshold = RuntimeConfiguration.productionExpertSkipMissThreshold
    /// Early expert reads per layer, 0 for off. `--early-expert-read` and
    /// `--early-expert-reads` still override it, through the environment.
    var earlyExpertReads = 1
    var temperature: Float = 0.2
    var topK = 64
    var topP: Float = 0.95
    var seed: UInt64 = 1
    var label = "run"
    /// The model to run. Unset means `ModelLocation.directory`, the folder the
    /// launch arguments or the chat's menu picked.
    var modelDirectory: URL?
    /// A `real-generation-v1` case id — `short-explanation`, `medium-review` or
    /// `long-synthesis`. When set, the prompt comes from the pushed file and
    /// `prompt` is ignored, which is the only way to produce a row that can sit
    /// beside a Mac row.
    var caseID: String?
    /// `--session a,b,c`: these cases in order on one loaded model, each from
    /// an empty KV, as the app runs one chat after another. Only a session
    /// shows state that outlives a chat, such as the expert cache's LFU
    /// counts; every single-case run starts a fresh process. Each case logs
    /// its own `done`, footers and `generated` lines, tagged `case=`, and the
    /// run ends with `session-done`.
    var sessionCases: [String]?
    var prompt = "Explain what a mixture-of-experts language model is, and why "
        + "streaming experts from storage changes the engineering problem."
    /// Prompt tokens per chunked-prefill step; allowed values are 32, 64, 128,
    /// 256. Chunks loop *outside* layers, so each one re-reads that layer's
    /// routed experts, which is why prefill runs at a 0.0% cache hit rate and
    /// why halving the chunk count helps.
    ///
    /// ⚠️ Chunk count is the **dominant** term, not the only one: per-chunk
    /// read volume also grows with chunk size (6,341 → 7,659 MiB/chunk on the
    /// medium case), because a wider chunk routes to more distinct experts. So
    /// doubling the size does not halve the bytes — measured −39.6% and −43.2%,
    /// not −50%. An earlier version of this comment said read volume "tracks
    /// chunk count and nothing else"; that was falsified on 2026-09-16.
    ///
    /// Unset means `auto`, resolved against the prompt length once it is known.
    var prefillChunkTokens = 128
    /// Whether `--prefill-chunk-tokens` was actually passed. Needed because the
    /// default is indistinguishable from an explicit `128` otherwise, and
    /// `--prefill-chunk-tokens 128` must pin 128 rather than silently becoming
    /// `auto`.
    var prefillChunkExplicit = false
    /// `--trust-install`: load with `.sizeCheckTrustedReceipt` even though
    /// the receipt's path cannot match on iOS, so no layer file is hashed on
    /// first touch. For measuring what that hashing costs; the model must be
    /// one already verified on this device.
    var trustInstall = false
    /// `--score-endpoints <n>`: instead of generating, prefill each case's
    /// prompt to `n` endpoints from an empty KV and log every endpoint's NLL
    /// of the prompt's own next token and its top 5. A quality gate for
    /// prefill kernels that reorder floating-point work
    /// (`PrefillEndpointScoring`); two arms are compared offline.
    var scoreEndpoints: Int?
    /// `--score-continuation`, with `--score-endpoints`: append
    /// `Documents/<case>-continuation.txt`, a reference reply, to each case's
    /// prompt and place the endpoints in the reply alone. Inside a user turn
    /// this instruction-tuned model's next-token distribution is near
    /// degenerate (the NLL of the prompt's own next word runs 10–30 nats, in
    /// prefill and token-by-token decode alike), so rounding-sized changes
    /// move it by nats; its own reply is where it is in distribution.
    var scoreContinuation = false
    /// The next-layer early read is on by default (`RuntimeConfiguration`).
    /// `--early-expert-read` forces it on and `--no-early-expert-read` turns
    /// it off, through this environment variable, which the runtime reads
    /// when the runner is built. See `NextLayerExpertPrefetcher`.
    static let earlyExpertReadEnvironmentKey = "TURBO_FIELDFARE_EARLY_EXPERT_READ"
    /// `--early-expert-guess router` scores with the next layer's router
    /// instead of the fitted guess the runtime ships; `--early-expert-guess
    /// <file>` uses a guess file in `Documents`. The log records which guess
    /// ran, from the runner itself. See `NextLayerGuessWeights`.
    static let earlyExpertGuessEnvironmentKey = "TURBO_FIELDFARE_EARLY_EXPERT_GUESS"
    /// `--early-expert-reads <n>` reads the `n` likeliest experts per layer
    /// early instead of one (1–8). The log records the count the runner used.
    static let earlyExpertReadsEnvironmentKey = "TURBO_FIELDFARE_EARLY_EXPERT_READS"

    static func fromLaunchArguments() -> HarnessSettings {
        var settings = HarnessSettings()
        let args = LaunchArguments.all
        func value(_ flag: String) -> String? {
            guard let index = args.firstIndex(of: flag), index + 1 < args.count else { return nil }
            return args[index + 1]
        }
        if let v = value("--label") { settings.label = v }
        if let v = value("--case") { settings.caseID = v }
        if let v = value("--session") {
            settings.sessionCases = v.split(separator: ",").map(String.init)
        }
        if let v = value("--prompt") { settings.prompt = v }
        if let v = value("--max-new").flatMap(Int.init) { settings.maxNewTokens = v }
        if let v = value("--max-context").flatMap(Int.init) { settings.maxContext = v }
        if let v = value("--slots").flatMap(Int.init) { settings.expertCacheSlots = v }
        if let v = value("--prefill-chunk-tokens").flatMap(Int.init) {
            settings.prefillChunkTokens = v
            settings.prefillChunkExplicit = true
        }
        if args.contains("--trust-install") { settings.trustInstall = true }
        if let v = value("--score-endpoints").flatMap(Int.init), v > 0 {
            settings.scoreEndpoints = v
        }
        if args.contains("--score-continuation") { settings.scoreContinuation = true }
        if args.contains("--early-expert-read") {
            setenv(earlyExpertReadEnvironmentKey, "next-layer", 1)
        }
        if args.contains("--no-early-expert-read") {
            setenv(earlyExpertReadEnvironmentKey, "off", 1)
        }
        // Expert reads skip the OS file cache (`F_NOCACHE`) by default on
        // iOS; these force it either way. See `PreadExpertStreamer`.
        if args.contains("--expert-read-nocache") {
            setenv(PreadExpertStreamer.readNoCacheEnvironmentKey, "1", 1)
        }
        if args.contains("--expert-read-cached") {
            setenv(PreadExpertStreamer.readNoCacheEnvironmentKey, "0", 1)
        }
        // LFU count aging in the expert cache; see
        // `PreadExpertStreamer.usesCountAging(environment:)`.
        if args.contains("--expert-cache-aging") {
            setenv(PreadExpertStreamer.countAgingEnvironmentKey, "1", 1)
        }
        if args.contains("--no-expert-cache-aging") {
            setenv(PreadExpertStreamer.countAgingEnvironmentKey, "0", 1)
        }
        if let v = value("--early-expert-guess") {
            let guess = v == "router" ? v
                : FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                    .appendingPathComponent(v).path
            setenv(earlyExpertGuessEnvironmentKey, guess, 1)
        }
        if let v = value("--early-expert-reads") {
            setenv(earlyExpertReadsEnvironmentKey, v, 1)
        }
        // Splits prefill's attention block for timing; a profiling run. See
        // `RealForwardRunner.prefillProfileEnvironmentKey`.
        if args.contains("--prefill-profile") {
            setenv(RealForwardRunner.prefillProfileEnvironmentKey, "1", 1)
        }
        // Keeps prefill's routed experts on the thread-per-row kernels. See
        // `PrefillGroupedRoutedMoE.tensorOpsEnvironmentKey`.
        if args.contains("--no-routed-tensorops") {
            setenv("TURBO_FIELDFARE_PREFILL_ROUTED_TENSOROPS", "0", 1)
        }
        // Keeps every prompt chunk by chunk. See `PrefillLayerMajorPolicy`.
        if args.contains("--no-layer-major-prefill") {
            setenv("TURBO_FIELDFARE_PREFILL_LAYER_MAJOR", "0", 1)
        }
        // `--expert-skip <spec>` replaces the default expert skipping
        // (`miss:0.08` on iOS), and `--expert-skip off` turns it off. Either
        // changes the output. The spec grammar is `ExpertSkipPolicy`'s; an
        // invalid one fails the runner's load.
        if let v = value("--expert-skip") {
            setenv("TURBO_FIELDFARE_EXPERT_SKIP", v, 1)
        }
        return settings
    }
}

/// One fsynced line per event. A run that ends in a jetsam kill leaves no
/// return value and no console, so the log has to be durable at every step —
/// the same reason the A1 probe fsynced. The last line written is the evidence.
///
/// Container paths are taken out of every line (`BenchmarkRedaction`): they
/// name the install, and the benchmark's logs are shared as they are.
final class RunLog {
    private let handle: FileHandle?
    private let started = DispatchTime.now().uptimeNanoseconds
    private var seq = 0

    let url: URL

    /// `directory` defaults to `Documents`, where `devicectl` pulls logs from.
    init(label: String, directory: URL? = nil) {
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
        let folder = directory ?? FileManager.default.urls(for: .documentDirectory,
                                                           in: .userDomainMask)[0]
        url = folder.appendingPathComponent("decode-\(label)-\(stamp).log")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try? FileHandle(forWritingTo: url)
    }

    @discardableResult
    func write(_ event: String, _ detail: String = "") -> String {
        seq += 1
        let ms = (DispatchTime.now().uptimeNanoseconds - started) / 1_000_000
        let line = "\(seq), \(ms), \(event), \(Mem.line())"
            + (detail.isEmpty ? "" : ", " + BenchmarkRedaction.redact(detail))
        if let handle, let data = (line + "\n").data(using: .utf8) {
            handle.write(data)
            fsync(handle.fileDescriptor)
        }
        return line
    }
}

enum HarnessError: LocalizedError {
    case noMetalDevice
    case modelMissing(String)
    case tokenizerMissing(String)
    case badPromptCase(String)
    case badSetting(String)

    var errorDescription: String? {
        switch self {
        case .noMetalDevice:
            return "no Metal device"
        case .modelMissing(let path):
            return "no model at \(path) — push one with `devicectl device copy to`"
        case .tokenizerMissing(let path):
            return "no tokenizer sidecar under \(path)"
        case .badPromptCase(let detail):
            return "prompt case unusable: \(detail)"
        case .badSetting(let detail):
            return "unsupported setting: \(detail)"
        }
    }
}

/// What one case of a run produced, for the in-app benchmark's report. The
/// log has the same figures and more; this saves parsing them back.
struct HarnessCaseOutcome {
    let caseID: String?
    let promptSHA256: String?
    let promptTokens: Int
    let stats: RawDecodeResult
    let generatedSHA256: String
    let thermalAtStart: String
    let thermalAtEnd: String
    /// `Mem` when the case ended, with the model still loaded.
    let footprintBytes: UInt64
    let peakFootprintBytes: UInt64
    let availableMemoryBytes: Int
    /// What the runner actually ran, which the launch environment can make
    /// differ from what `HarnessSettings` asked for.
    let expertCacheSlots: Int
    /// `ExpertSkipPolicy`'s description, such as `miss:0.08`; nil for off.
    let expertSkip: String?
    /// Per layer, 0 when the early read is off.
    let earlyExpertReads: Int
}

/// Where a run is, for a screen that shows it.
enum HarnessProgress: Equatable {
    case idle
    case loading
    case prefill(done: Int, total: Int)
    case generating(tokens: Int)
}

@MainActor
final class Harness: ObservableObject {
    @Published private(set) var lines: [String] = []
    @Published private(set) var running = false
    @Published private(set) var progress = HarnessProgress.idle

    private var log: RunLog?

    /// `runRawCompletion` calls its progress closure on whatever thread the
    /// runtime is on, not the main thread, so the published value is set from
    /// there by hopping over. Setting it in place crashed the first in-app
    /// benchmark (2026-10-13): its subscriber asserts the main actor.
    nonisolated private func show(_ progress: HarnessProgress) {
        Task { @MainActor in self.progress = progress }
    }

    private func emit(_ event: String, _ detail: String = "") {
        let line = log?.write(event, detail) ?? "\(event) \(detail)"
        lines.append(line)
    }

    func run(settings: HarnessSettings = .fromLaunchArguments()) async {
        guard !running else { return }
        running = true
        defer { running = false }
        _ = await logged(settings: settings, logDirectory: nil)
    }

    /// One run with a log of its own: the log's URL and each case's outcome,
    /// or the error the log ends with. The in-app benchmark calls this once
    /// per case, so each case starts from a freshly loaded model, as a
    /// `devicectl` run starts from a fresh process.
    func logged(settings: HarnessSettings,
                logDirectory: URL?) async -> Result<(log: URL, cases: [HarnessCaseOutcome]), Error> {
        let log = RunLog(label: settings.label, directory: logDirectory)
        self.log = log
        defer { progress = .idle }
        emit("start", "os=\(UIDevice.current.systemName) \(UIDevice.current.systemVersion)"
            + " free=\(DeviceState.freeSpaceBytes())"
            + " thermal=\(DeviceState.thermal()) battery=\(DeviceState.battery())"
            + " lowPower=\(DeviceState.lowPower()) uptime=\(DeviceState.uptime())s")

        do {
            return .success((log.url, try await generate(settings: settings)))
        } catch {
            // `ModelError` is `CustomStringConvertible` but not `LocalizedError`,
            // so `localizedDescription` renders it as an opaque
            // "ModelError error 11" and discards the detail the enum already
            // carries. Log the real description first; keep the localized one
            // for error types that do supply a useful string.
            emit("failed", "\(String(describing: error)) | \(error.localizedDescription)")
            return .failure(error)
        }
    }

    private func generate(settings: HarnessSettings) async throws -> [HarnessCaseOutcome] {
        progress = .loading
        // Metal comes first, deliberately, and before any check that can fail.
        // `MetalContext.init` compiles all 14 shader modules from source at
        // startup via `Bundle.module`, and whether that resolves inside an app
        // bundle is the one runtime risk that can be retired without the model
        // being present. Ordering the model check ahead of it meant a phone
        // with no model told us nothing at all.
        guard let device = MetalContext.makeSystemDefaultDevice() else {
            throw HarnessError.noMetalDevice
        }
        emit("metal-device", "name=\(device.name) apple10=\(device.supportsFamily(.apple10))")
        let shaderStart = DispatchTime.now().uptimeNanoseconds
        let context = try MetalContext()
        emit("shaders-compiled",
             "ms=\((DispatchTime.now().uptimeNanoseconds - shaderStart) / 1_000_000)")

        if Qwen4Harness.requested {
            // The Qwen4 port's harness writes its own log (`qwen4-*.log`).
            try await Qwen4Harness.run(context: context) { line in
                Task { @MainActor in self.lines.append(line) }
            }
            return []
        }

        let modelURL = settings.modelDirectory ?? ModelLocation.gemmaHarnessDirectory
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw HarnessError.modelMissing(modelURL.path)
        }
        emit("model-found", modelURL.path)

        // Resolved explicitly rather than through `load(forModelDirectory:)`,
        // whose fallback is a network fetch from the Hub. On a phone that would
        // turn a missing sidecar into a silent download instead of an error.
        guard let tokenizerFolder = GFTokenizer.tokenizerFolder(forModelDirectory: modelURL) else {
            throw HarnessError.tokenizerMissing(modelURL.path)
        }
        let tokenizer = try await GFTokenizer.load(from: tokenizerFolder)
        emit("tokenizer-loaded")

        // Hoisted above the runtime configuration, because that is what `auto`
        // needs: `autoChunkTokens` picks the smallest allowed chunk covering the
        // prompt, so the token count must exist before the config is built.
        // `Run.swift` orders the CLI the same way. Encoding depends only on the
        // tokenizer, so moving it up is safe. The one visible consequence is
        // that `prompt-encoded` now precedes `model-loaded`, so its footprint
        // reading no longer includes the model; the run-matrix script greps
        // events by name rather than by order, so parsing is unaffected.
        //
        // A `real-generation-v1` case when one is named, so the row can sit
        // beside a Mac row; the ad-hoc prompt otherwise, which cannot. The
        // SHA-256 goes in the log so the run proves which frozen bytes it used.
        //
        // A session encodes all its cases up front, so a missing prompt file
        // fails the run before the model loads rather than halfway through.
        let session = settings.sessionCases
        // Session lines name their case; single-case lines stay as they were.
        func tag(_ caseID: String?) -> String {
            session == nil ? "" : " case=\(caseID ?? "ad-hoc")"
        }
        var cases: [(caseID: String?, promptSHA256: String?, promptIds: [Int32],
                     chunkTokens: Int)] = []
        let caseIDs: [String?] = session?.map { $0 } ?? [settings.caseID]
        for caseID in caseIDs {
            let promptIds: [Int32]
            var promptSHA256: String?
            if let caseID {
                let loaded = try PromptCase.load(caseID)
                promptSHA256 = loaded.sha256
                promptIds = tokenizer.encode(
                    try tokenizer.applyChatTemplate(loaded.messages), addBOS: false)
                emit("prompt-encoded", "case=\(caseID) sha256=\(loaded.sha256) "
                    + "messages=\(loaded.messages.count) tokens=\(promptIds.count)")
            } else {
                promptIds = tokenizer.encode(
                    try tokenizer.applyChatTemplate([.init(role: .user, content: settings.prompt)]),
                    addBOS: false)
                emit("prompt-encoded", "case=ad-hoc-NOT-COMPARABLE tokens=\(promptIds.count)")
            }

            // `settings` is a `let` parameter, so the resolved size is a local
            // rather than a mutation.
            let resolvedChunkTokens = settings.prefillChunkExplicit
                ? settings.prefillChunkTokens
                : PrefillRuntimeConfig.autoChunkTokens(promptTokens: promptIds.count)
            if !settings.prefillChunkExplicit {
                emit("prefill-chunk-auto",
                     "resolved=\(resolvedChunkTokens) for \(promptIds.count) prompt tokens"
                        + tag(caseID))
            }
            // `RuntimeConfiguration.init` enforces this with a `precondition`,
            // which **traps** rather than throwing — and a trap writes no log
            // line at all, so the run would simply vanish with no evidence of
            // why. Refuse an unsupported value here instead, where the failure
            // can be logged.
            guard RuntimeConfiguration.allowedPrefillChunkTokens
                .contains(resolvedChunkTokens) else {
                throw HarnessError.badSetting("prefill chunk \(resolvedChunkTokens) "
                    + "not in \(RuntimeConfiguration.allowedPrefillChunkTokens)")
            }
            cases.append((caseID, promptSHA256, promptIds, resolvedChunkTokens))
        }

        let config = GenerationConfig(
            maxNewTokens: settings.maxNewTokens,
            temperature: settings.temperature,
            topK: settings.topK,
            topP: settings.topP,
            seed: settings.seed)
        // The same trap as the chunk size above.
        guard RuntimeConfiguration.allowedExpertCacheSlots
            .contains(settings.expertCacheSlots) else {
            throw HarnessError.badSetting("slots \(settings.expertCacheSlots) not in "
                + "\(RuntimeConfiguration.allowedExpertCacheSlots)")
        }
        // One per case: only the prefill config differs, and the runner
        // sizes nothing from the chunk (the KV ring follows the static cap).
        func runtimeConfiguration(chunkTokens: Int) -> RuntimeConfiguration {
            RuntimeConfiguration(
                expertCacheSlots: settings.expertCacheSlots,
                prefillChunkTokens: chunkTokens,
                // A sampling config cannot use the fused head's GPU argmax.
                forceLogitsHead: !config.isPureGreedy,
                earlyExpertRead: settings.earlyExpertReads > 0,
                earlyExpertReadsPerLayer: max(1, settings.earlyExpertReads),
                expertSkipMissThreshold: settings.expertSkipMissThreshold)
        }
        let runtime = runtimeConfiguration(chunkTokens: cases[0].chunkTokens)

        // `.fullSha256` verifies each 410 MiB layer file on its first routed
        // touch, landing that cost inside the `io` phase it is meant to
        // measure, so the receipt is preferred wherever it is usable.
        //
        // On iOS it currently never is. `validateManifestBinding` compares
        // `receipt.modelDirectoryPath` against the live directory, and a
        // side-loaded artifact still carries the Mac path it was verified at.
        // The deeper problem is that an app's container UUID changes on every
        // install — observed across three installs on 2026-09-16 — so even a
        // receipt regenerated on the device would be void after the next one.
        // An absolute-path binding cannot hold on iOS.
        //
        // Detect that instead of hashing silently, and say what it costs: a run
        // that falls back here has SHA-256 of 12.01 GiB smeared through its
        // `io` figures, so its timings are NOT comparable with MEASUREMENTS.md.
        var integrityPolicy: ModelIntegrityPolicy = .fullSha256
        if settings.trustInstall {
            integrityPolicy = .sizeCheckTrustedReceipt
            emit("trust-install", "skipping SHA-256 of the layer files (--trust-install)")
        } else {
            do {
                let receipt = try VerifiedInstallReceiptReader.load(directoryURL: modelURL)
                let actualPath = modelURL.standardizedFileURL.path
                if receipt.modelDirectoryPath == actualPath {
                    integrityPolicy = .sizeCheckTrustedReceipt
                } else {
                    emit("receipt-path-mismatch",
                         "receipt names \(receipt.modelDirectoryPath) but the model is at "
                            + "\(actualPath) — falling back to fullSha256, so io timings "
                            + "from this run are contaminated")
                }
            } catch {
                emit("no-install-receipt", "\(String(describing: error)) — falling back to "
                    + "fullSha256, so io timings from this run are contaminated")
            }
        }
        let loadStarted = DispatchTime.now().uptimeNanoseconds
        let model = try Model.load(
            directoryURL: modelURL,
            device: context.device,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: integrityPolicy,
            expertReadsBypassFileCache: runtime.expertReadsBypassFileCache,
            // The receipt's absolute path cannot match an app container
            // (see above); `--trust-install` binds it by content only.
            requiringReceiptDirectoryPath: !settings.trustInstall)
        emit("model-loaded",
             "policy=\(integrityPolicy == .fullSha256 ? "fullSha256" : "trustedReceipt") "
                + "ms=\((DispatchTime.now().uptimeNanoseconds - loadStarted) / 1_000_000)")

        let runner = try RealForwardRunner(
            model: model,
            context: context,
            maxContext: settings.maxContext,
            runtimeConfiguration: runtime)
        let scratch = try RawCompletionScratch(context: context, vocab: model.config.vocabSize)
        // Both knobs go in the log, not just the launch label. The slot matrix
        // relied on labels alone to tell configurations apart; with two knobs
        // varying, a log that does not state its own configuration is one
        // mislabelled run away from a wrong conclusion.
        // Both knobs plus where the chunk size came from. A log that does not
        // state its own configuration is one mislabelled run away from a wrong
        // conclusion, and with `auto` in play the size is no longer inferable
        // from the launch arguments alone.
        emit("runner-ready", "slots=\(runtime.expertCacheSlots) "
            + "prefillChunk=\(runtime.prefillChunkTokens) "
            + "prefillChunkSource=\(settings.prefillChunkExplicit ? "explicit" : "auto") "
            + "prefill=\(runtime.prefillPolicy.rawValue) "
            + "earlyExpertRead=\(runner.earlyExpertReadDescription == "off" ? "off" : "next-layer") "
            + "earlyExpertGuess=\(runner.earlyExpertReadDescription) "
            + "earlyExpertReads=\(runner.earlyExpertReadsPerLayer) "
            + "expertReadNoCache="
            + "\(PreadExpertStreamer.readsBypassFileCache(environment: ProcessInfo.processInfo.environment, enabledByDefault: runtime.expertReadsBypassFileCache)) "
            + "expertCacheAging="
            + "\(PreadExpertStreamer.usesCountAging(environment: ProcessInfo.processInfo.environment)) "
            + "expertSkip=\(runner.expertSkipDescription ?? "off")"
            + (session.map { " session=\($0.joined(separator: ","))" } ?? ""))

        if let endpointCount = settings.scoreEndpoints {
            let vocab = model.config.vocabSize
            guard let logits = context.device.makeBuffer(
                length: vocab * MemoryLayout<Float16>.stride, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            for encoded in cases {
                var tokens = encoded.promptIds
                var endpoints = PrefillEndpointScoring.endpoints(
                    tokenCount: tokens.count, count: endpointCount)
                if settings.scoreContinuation {
                    let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                        .appendingPathComponent("\(encoded.caseID ?? "ad-hoc")-continuation.txt")
                    let data = try Data(contentsOf: url)
                    let reply = tokenizer.encode(String(decoding: data, as: UTF8.self), addBOS: false)
                    let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                    emit("continuation", "tokens=\(reply.count) sha256=\(digest)" + tag(encoded.caseID))
                    // Each endpoint predicts a token of the reply; none at its end.
                    endpoints = PrefillEndpointScoring.endpoints(
                        tokenCount: reply.count - 1, count: endpointCount)
                        .map { $0 + tokens.count }
                    tokens += reply
                }
                let caseTag = tag(encoded.caseID)
                let started = DispatchTime.now().uptimeNanoseconds
                _ = try await PrefillEndpointScoring.run(
                    runner: runner,
                    tokens: tokens,
                    endpoints: endpoints,
                    config: runtimeConfiguration(chunkTokens: encoded.chunkTokens).prefillConfig,
                    logits: logits,
                    vocab: vocab) { score in
                    let top = zip(score.topIDs, score.topLogProbs)
                        .map { "\($0):\(String(format: "%.6f", $1))" }
                        .joined(separator: ",")
                    emit("endpoint", "endpoint=\(score.endpoint) "
                        + "target=\(score.target.map(String.init) ?? "end") "
                        + "nll=\(score.nll.map { String(format: "%.6f", $0) } ?? "n/a") "
                        + "top=\(top) thermal=\(DeviceState.thermal())" + caseTag)
                }
                emit("endpoints-done", "endpoints=\(endpoints.count) "
                    + "ms=\((DispatchTime.now().uptimeNanoseconds - started) / 1_000_000)"
                    + caseTag)
            }
            return []
        }

        var outcomes: [HarnessCaseOutcome] = []
        for (index, encoded) in cases.enumerated() {
            let thermalAtStart = DeviceState.thermal()
            if session != nil {
                emit("case-start", "case=\(encoded.caseID ?? "ad-hoc") index=\(index) "
                    + "thermal=\(thermalAtStart)")
            }
            let (stats, generatedSHA256) = try await generate(
                promptIds: encoded.promptIds,
                caseTag: tag(encoded.caseID),
                textSuffix: session == nil ? nil : encoded.caseID ?? "ad-hoc",
                runner: runner, tokenizer: tokenizer, config: config,
                context: context, scratch: scratch,
                prefillConfig: runtimeConfiguration(chunkTokens: encoded.chunkTokens)
                    .prefillConfig)
            outcomes.append(HarnessCaseOutcome(
                caseID: encoded.caseID, promptSHA256: encoded.promptSHA256,
                promptTokens: encoded.promptIds.count, stats: stats,
                generatedSHA256: generatedSHA256, thermalAtStart: thermalAtStart,
                thermalAtEnd: DeviceState.thermal(),
                footprintBytes: Mem.footprint(), peakFootprintBytes: Mem.peak(),
                availableMemoryBytes: Mem.available(),
                expertCacheSlots: runtime.expertCacheSlots,
                expertSkip: runner.expertSkipDescription,
                earlyExpertReads: runner.earlyExpertReadsPerLayer))
        }
        if let session {
            emit("session-done", "cases=\(session.count)")
        }
        return outcomes
    }

    /// One prompt from an empty KV: `runRawCompletion` resets the runner
    /// first, which is also when the expert cache hears a new context began.
    private func generate(promptIds: [Int32],
                          caseTag: String,
                          textSuffix: String?,
                          runner: RealForwardRunner,
                          tokenizer: GFTokenizer,
                          config: GenerationConfig,
                          context: MetalContext,
                          scratch: RawCompletionScratch,
                          prefillConfig: PrefillRuntimeConfig) async throws
        -> (stats: RawDecodeResult, generatedSHA256: String) {
        var text = ""
        let stats = try await runRawCompletion(
            producer: runner,
            tokenizer: tokenizer,
            promptIds: promptIds,
            config: config,
            context: context,
            scratch: scratch,
            prefillConfig: prefillConfig) { progress in
                switch progress {
                case .prefill(let done, let total):
                    self.show(.prefill(done: done, total: total))
                    // One line per chunk. A 14K-token prefill runs for many
                    // minutes. With nothing logged during it, a run in progress,
                    // a jetsam kill and an app the user restarted all left the
                    // same log. The peak field shows a prefill-time spike here.
                    _ = self.log?.write("prefill", "done=\(done) total=\(total) "
                        + "thermal=\(DeviceState.thermal())")
                case .token(let index, _, let delta):
                    text += delta
                    self.show(.generating(tokens: index + 1))
                    // Footprint every 16 tokens: the jetsam-survival evidence
                    // Track A's definition of done asks for. Thermal comes with
                    // it because a protocol run is minutes long and B1 reached
                    // `fair` — sampling only at start would hide a mid-run slide
                    // that makes the phases incomparable within the same run.
                    if index % 16 == 0 {
                        _ = self.log?.write("token", "index=\(index) "
                            + "thermal=\(DeviceState.thermal()) "
                            + "battery=\(DeviceState.battery()) "
                            + "lowPower=\(DeviceState.lowPower())")
                    }
                case .tail(let tail):
                    text += tail
                }
            }

        let tokensPerSecond = stats.decodeSeconds > 0
            ? Double(stats.newTokens) / stats.decodeSeconds
            : 0
        emit("done", "[stop=\(String(describing: stats.reason)) "
            + "prefill=\(stats.prefillTokens)tok new=\(stats.newTokens)tok "
            + "decode=\(String(format: "%.2f", stats.decodeSeconds))s "
            + "tok/s=\(String(format: "%.3f", tokensPerSecond))]" + caseTag)
        emit("expert-io", expertIOFooter(stats) + caseTag)
        // Cumulative since load, so in a `--session` it covers every case so far.
        if let skip = runner.expertSkipSummary {
            emit("expert-skip", skip + caseTag)
        }
        emit("phase-time", phaseTimeFooter(stats) + caseTag)
        emit("gpu-time", gpuTimeFooter(stats) + caseTag)
        emit("read-latency", readLatencyFooter(stats) + caseTag)
        emit("prefill-time", prefillTimeFooter(stats) + caseTag)
        // The text itself, beside the log, and its hash in it. Token counts and
        // byte counters match between two runs whose text differs late, so an
        // A/B that claims identical output needs the output. A session writes
        // one file per case, `<log>-<case>.txt`.
        let generated = Data(text.utf8)
        let textDigest = SHA256.hash(data: generated).map { String(format: "%02x", $0) }.joined()
        if let base = log?.url.deletingPathExtension() {
            let url = textSuffix.map {
                base.deletingLastPathComponent()
                    .appendingPathComponent("\(base.lastPathComponent)-\($0)")
            } ?? base
            try? generated.write(to: url.appendingPathExtension("txt"), options: .atomic)
        }
        emit("generated", "sha256=\(textDigest) bytes=\(generated.count)" + caseTag)
        lines.append("--- generated ---")
        lines.append(text)
        return (stats, textDigest)
    }
}
