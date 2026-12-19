import Foundation
import Metal
import TurboFieldfareFormat

/// Public entry to the Qwen4 runtime for the app and the harness: load an
/// installed Qwen4 `.gturbo`, generate, and check the layers against
/// reference dumps (`results/benchmark-results-2026-12-04-qwen4-port/reference_dump.py`).
public final class Qwen4Engine: @unchecked Sendable {
    public struct Stats: Sendable {
        public var promptTokens = 0
        public var generatedTokens = 0
        public var prefillSeconds = 0.0
        public var decodeSeconds = 0.0
        public var ioSeconds = 0.0
        public var cb1WaitSeconds = 0.0
        public var expertsRequested = 0
        public var expertsMissed = 0
        /// Prefill's own counters; the ones above are decode's.
        public var prefillIOSeconds = 0.0
        public var prefillGPUWaitSeconds = 0.0
        public var prefillExpertsRequested = 0
        public var prefillExpertsMissed = 0
        /// Decode's routed-expert reads, from the streamers' counters: bytes
        /// actually read, early reads issued, and early reads a plan adopted.
        public var bytesRead: UInt64 = 0
        public var prefillBytesRead: UInt64 = 0
        public var earlyReads: UInt64 = 0
        public var earlyReadsUsed: UInt64 = 0
        /// Decode's expert reads: how many completed, the sum of their own
        /// durations, and the time at least one was in flight (the union of
        /// their intervals). Storage reads one at a time, so the union over
        /// `decodeSeconds` is how busy storage was.
        public var reads: UInt64 = 0
        public var readSeconds = 0.0
        public var storageBusySeconds = 0.0
        /// Decode's GPU keep-alive: windows (one per layer), spins run in
        /// them, and windows whose last spin ran to its bound instead of
        /// seeing the release.
        public var keepAliveWindows = 0
        public var keepAliveLinks = 0
        public var keepAliveLastRanOut = 0
        /// Decode tokens the `thermal` keep-alive mode ran without it.
        public var keepAliveGatedTokens = 0
        public var bytesPerToken: Double {
            generatedTokens > 0 ? Double(bytesRead) / Double(generatedTokens) : 0
        }

        public var decodeTokensPerSecond: Double {
            decodeSeconds > 0 ? Double(generatedTokens) / decodeSeconds : 0
        }
        public var hitRate: Double {
            expertsRequested > 0 ? 1 - Double(expertsMissed) / Double(expertsRequested) : 0
        }
    }

    public struct Sampling: Sendable {
        public var temperature: Float
        public var topP: Float
        /// Candidates kept before top-p, at most 256.
        public var topK: Int
        public var seed: UInt64
        public static let greedy = Sampling(temperature: 0, topP: 1, seed: 0)
        public init(temperature: Float, topP: Float, topK: Int = 256, seed: UInt64) {
            self.temperature = temperature
            self.topP = topP
            self.topK = max(1, min(256, topK))
            self.seed = seed
        }
    }

    public static let defaultStopIDs: Set<Int32> = [248_044, 248_046]   // <|endoftext|>, <|im_end|>

    let model: Qwen4Model
    let runner: Qwen4ForwardRunner
    let logits: MTLBuffer
    public var vocabSize: Int { model.config.vocabSize }
    public var maxContext: Int { runner.maxContext }
    /// The longest context the runtime allocates. Past 2,051 tokens the
    /// full-attention layers attend sparsely, as the model defines.
    public static var maxContextLimit: Int { Qwen4ForwardRunner.maxContextCap }

    /// The prefill chunk cap. 1024 against 256 read 40.5% fewer experts on
    /// the 438-token medium prompt, one chunk instead of two, for +215 MB of
    /// scratch (iPhone 17, `results/benchmark-results-2026-12-05-ios-qwen4-prefill-chunk/`).
    public static let defaultMaxChunk = 1024

    /// `embeddingOnGPU` keeps the 508.6 MB embedding table in the GPU's
    /// (wired) resident buffer, as before 2026-12-05. Off by default: rows are
    /// read from the file per token (`Qwen4EmbeddingRows`).
    ///
    /// The routed experts are ISTA's i-quant ones in `packed_experts_iq/`
    /// (`Qwen4IQExpertSet`); the load fails without them. They replaced the
    /// affine experts on 2026-12-13, a recorded quality spend: +64–70% tok/s
    /// on the iPhone 17 in the same memory, for +0.169 mean KLD
    /// (docs/QWEN4_PORT.md).
    ///
    /// `slotsAsAffineMemory` reads `slots` as a memory budget counted in the
    /// former affine slots, so the experts get as many slots as fit in the
    /// same memory (16 → 25, 24 → 38). `slotCount` says what was taken.
    public init(modelDirectory: URL, context: MetalContext, slots: Int = 24,
                maxContext: Int = 2048, maxChunk: Int = Qwen4Engine.defaultMaxChunk,
                embeddingOnGPU: Bool = false, slotsAsAffineMemory: Bool = false) throws {
        model = try Qwen4Model(directory: modelDirectory, context: context, slotCount: slots,
                               embeddingOnGPU: embeddingOnGPU, slotsAsAffineMemory: slotsAsAffineMemory)
        runner = try Qwen4ForwardRunner(model: model, context: context, maxContext: maxContext, maxChunk: maxChunk)
        try runner.setEarlyReadsPerLayer(Self.defaultEarlyReadsPerLayer)
        runner.gpuKeepAliveMode = Self.defaultGPUKeepAlive
        runner.nextLayerGuess = try Self.bundledNextLayerGuess(model: model, runner: runner)
        guard let l = context.device.makeBuffer(length: model.config.vocabSize * 2, options: .storageModeShared) else {
            throw Qwen4ForwardRunner.RunnerError.allocation("logits")
        }
        logits = l
    }

    public func reset() { runner.reset() }

    /// Expert slots per layer, after `slotsAsAffineMemory`.
    public var slotCount: Int { model.slotCount }

    /// The loaded model's format and resident source, for logs: `1.x` (the
    /// MLX-derived resident tensors) or `2.0` (ISTA's GGUF ones).
    public var formatSummary: String {
        "\(model.format == .gguf ? "2.0" : "1.x") source=\(model.sourceSnapshotHash ?? "none")"
    }

    /// The experts' source and per-slot bytes.
    public var iqExpertsSummary: (source: String, strideSum: UInt64) {
        (model.iqExperts.source, model.iqExperts.strideSum)
    }

    /// How a load brings the resident weights into memory before the first
    /// prompt. Without it, the first prefill after a load waits ~3.3 s longer
    /// on the GPU than later ones (iPhone 17, 2026-12-05).
    public enum WeightWarmup: String, Sendable, CaseIterable {
        /// Nothing: the first prompt pays.
        case none
        /// Read `model_weights.bin` through once, sequentially, into the file cache.
        case read
        /// Run one throwaway token through every layer and the head, then reset.
        case forward
    }

    /// The warm-up a load runs: `read` took the first prefill from 8.78 to
    /// 5.97–6.25 s for 1.73–1.76 s of reading; `forward` took it to 5.5 s for
    /// about 4 s (iPhone 17, `results/benchmark-results-2026-12-05-ios-qwen4-warm/`).
    public static let defaultWarmup: WeightWarmup = .read

    /// Warms the resident weights as `mode` says. Returns the bytes read
    /// (`read`) or 0. Leaves the context empty.
    @discardableResult
    public func warmResidentWeights(_ mode: WeightWarmup,
                                    isCancelled: () -> Bool = { false }) throws -> Int {
        switch mode {
        case .none:
            return 0
        case .read:
            return try model.readResidentWeightsThrough(isCancelled: isCancelled)
        case .forward:
            runner.reset()
            try runner.prefill(tokens: [0], into: logits)
            runner.reset()
            runner.resetTimings()
            return 0
        }
    }

    /// Whether `directory` holds a Qwen4 install, judged by its manifest's
    /// format tag alone. A missing or unreadable manifest is not Qwen4.
    /// What the app needs from an installed Qwen4 manifest, read without
    /// loading the model.
    public struct InstalledManifest: Sendable, Equatable {
        public let modelID: String
        public let sourceSnapshotHash: String?
        /// The digest the manifest records for `tokenizer/tokenizer.json`.
        public let tokenizerSHA256: String?
    }

    /// Decodes and validates `manifest.json` in `directory`, format 1.x or 2.0.
    public static func installedManifest(in directory: URL) throws -> InstalledManifest {
        let url = directory.appendingPathComponent(Qwen4FormatV1.manifestFile)
        let data = try Qwen4Model.readSmallFile(url, maximumBytes: 16 * 1024 * 1024)
        guard try Qwen4FormatDetection.detect(manifestData: data) == .qwen4 else {
            throw Qwen4Model.LoadError.notQwen4("manifest has no qwen4 format tag")
        }
        let tokenizerPath = Qwen4FormatV1.tokenizerDirectory + "/tokenizer.json"
        if try Qwen4FormatDetection.versionMajor(manifestData: data) == Qwen4FormatV2.versionMajor {
            let manifest = try Qwen4ManifestCodecV2.decode(data)
            return InstalledManifest(modelID: manifest.modelID,
                                     sourceSnapshotHash: manifest.sourceSnapshotHash,
                                     tokenizerSHA256: manifest.files[tokenizerPath]?.sha256)
        }
        let manifest = try Qwen4ManifestCodec.decode(data)
        try Qwen4ManifestCodec.validate(manifest)
        return InstalledManifest(
            modelID: manifest.modelID,
            sourceSnapshotHash: manifest.sourceSnapshotHash,
            tokenizerSHA256: manifest.files[tokenizerPath]?.sha256)
    }

    public static func isQwen4Directory(_ directory: URL) -> Bool {
        let url = directory.appendingPathComponent(Qwen4FormatV1.manifestFile)
        guard let data = try? Qwen4Model.readSmallFile(url, maximumBytes: 16 * 1024 * 1024) else { return false }
        return (try? Qwen4FormatDetection.detect(manifestData: data)) == .qwen4
    }

    /// The model's sparse attention past position 2,051 (default), or dense
    /// attention over every key: a control for checks and measurements, not
    /// the model's attention. No effect when the context stays below 2,052.
    public var sparseAttention: Bool {
        get { runner.sparseAttention }
        set { runner.sparseAttention = newValue }
    }

    /// Decode attention on the grouped vector kernel, sparse rows read in
    /// place (default), or the per-Q-head kernel over a gathered copy, as
    /// before 2026-12-17. Bit-identical output: an A/B control.
    public var groupedDecodeAttention: Bool {
        get { runner.groupedDecodeAttention }
        set { runner.groupedDecodeAttention = newValue }
    }

    /// Profiling only: run each block in its own command buffer and time it
    /// on the GPU. Slows the run; never on in the app.
    public var gpuProfiling: Bool {
        get { runner.gpuProfile != nil }
        set { runner.gpuProfile = newValue ? Qwen4GPUProfile() : nil }
    }

    /// Decode's 8-bit projections on the one-token GEMV (default) or the
    /// T-token matmul, for A/B runs.
    public var oneTokenGEMV: Bool {
        get { runner.oneTokenGEMV }
        set { runner.oneTokenGEMV = newValue }
    }

    /// Prefill's 8-bit projections on the matrix units (default, where the
    /// device has them) or the T-token matmul, for A/B runs.
    public var prefillMatrixUnits: Bool {
        get { runner.prefillMatrixUnits }
        set { runner.prefillMatrixUnits = newValue }
    }

    /// Prefill's dense full attention on the TensorOps kernel at head_dim 256
    /// (default) or the scalar tiled kernel, for A/B runs.
    public var prefillTensorOpsAttention: Bool {
        get { runner.prefillTensorOpsAttention }
        set { runner.prefillTensorOpsAttention = newValue }
    }

    /// Prefill's routed tiles read while the previous tile runs (default),
    /// or one after another, for A/B runs.
    public var overlapPrefillReads: Bool {
        get { runner.overlapPrefillReads }
        set { runner.overlapPrefillReads = newValue }
    }

    /// Decode keeps the GPU busy while each layer's experts are read
    /// (`Qwen4ForwardRunner.gpuKeepAlive`). The default is
    /// `defaultGPUKeepAlive`.
    public var gpuKeepAlive: Bool {
        get { runner.gpuKeepAlive }
        set { runner.gpuKeepAlive = newValue }
    }

    /// When the keep-alive runs: `off`, `on`, or `thermal` (on below
    /// `serious`). Setting `gpuKeepAlive` sets `on` or `off`.
    public var gpuKeepAliveMode: Qwen4GPUKeepAlive {
        get { runner.gpuKeepAliveMode }
        set { runner.gpuKeepAliveMode = newValue }
    }

    /// Decode's expert skipping, as a spec of Gemma's `ExpertSkipPolicy`
    /// (`miss:0.10`, say), or nil or `off` for none, the default. **This
    /// changes the output.** See `Qwen4ForwardRunner.expertSkip`.
    public func setExpertSkip(_ spec: String?) throws {
        runner.expertSkip = try spec.flatMap {
            try ExpertSkipPolicy(environment: [ExpertSkipPolicy.environmentKey: $0])
        }
    }

    /// The app's setting: `miss:<threshold>`, or off when nil. A
    /// `TURBO_FIELDFARE_EXPERT_SKIP` spec in the environment wins, as it does
    /// for Gemma. **This changes the output.**
    public func setExpertSkip(missThreshold: Double?) throws {
        runner.expertSkip = try ExpertSkipPolicy(missThresholdByDefault: missThreshold)
    }

    /// The fitted guess the runtime ships for this model, the early read's
    /// default since 2026-12-14 (+7.5% short, +8.8% medium tok/s on the
    /// iPhone 17, output unchanged:
    /// `results/benchmark-results-2026-12-14-ios-qwen4-fitted-guess/`).
    private static func bundledNextLayerGuess(model: Qwen4Model,
                                              runner: Qwen4ForwardRunner) throws -> Qwen4NextLayerGuess? {
        try Qwen4NextLayerGuess.bundled(sourceSnapshotHash: model.sourceSnapshotHash,
                                        numLayers: runner.layerCount,
                                        numExperts: Qwen4ForwardRunner.numExperts,
                                        hidden: Qwen4ForwardRunner.hidden, device: runner.context.device)
    }

    /// Scores the early read with the shipped fitted guess, the default.
    public func useBundledNextLayerGuess() throws {
        try runner.earlyReads?.waitForPending()
        runner.nextLayerGuess = try Self.bundledNextLayerGuess(model: model, runner: runner)
    }

    /// Scores the early read with a fitted guess file (`Qwen4NextLayerGuess`)
    /// instead of the next layer's own router, or with the router when nil.
    /// The output does not change.
    public func setNextLayerGuess(fileURL: URL?) throws {
        try runner.earlyReads?.waitForPending()
        runner.nextLayerGuess = try fileURL.map {
            try Qwen4NextLayerGuess(fileURL: $0, numLayers: runner.layerCount,
                                    numExperts: Qwen4ForwardRunner.numExperts,
                                    hidden: Qwen4ForwardRunner.hidden, device: runner.context.device)
        }
    }

    /// The guess the early read scores with: `router`, or the file's name and SHA-256.
    public var nextLayerGuessDescription: String {
        runner.nextLayerGuess.map { "\($0.name) sha256=\($0.sha256)" } ?? "router"
    }

    /// The policy's spec, or nil when off.
    public var expertSkipPolicy: String? { runner.expertSkip?.description }

    /// The policy and what it did over the last `generate`, or nil when off.
    public var expertSkipSummary: String? {
        runner.expertSkip.map { "policy=\($0.description) \(runner.expertSkipCounts.summary)" }
    }

    /// Early expert reads per decode layer by default. On the iPhone 17, short
    /// case: 0 / 1 / 2 gave 4.00 / 4.27 / 4.58 tok/s at 165 / 202 / 252 MiB
    /// per token, with identical text
    /// (`results/benchmark-results-2026-12-05-ios-qwen4-early-read/`).
    public static let defaultEarlyReadsPerLayer = 2

    /// The keep-alive a new engine starts with: on for iOS since 2026-12-14,
    /// the user's decision, and off on macOS, where it is unmeasured. On the
    /// iPhone 17 with ISTA experts it was +16.8% (short) and +39.8% (medium)
    /// tok/s cool, with identical text
    /// (`results/benchmark-results-2026-12-13-ios-qwen4-keepalive-iq/`), and
    /// about 5% slower after 20+ minutes of back-to-back generation
    /// (`results/benchmark-results-2026-12-14-ios-qwen4-keepalive-drain/`).
    public static let defaultGPUKeepAlive = Qwen4GPUKeepAlive.platformDefault(isPhone: isIOS)

    #if os(iOS)
    static let isIOS = true
    #else
    static let isIOS = false
    #endif

    /// Early expert reads per decode layer; 0 is off. See
    /// `Qwen4ForwardRunner.earlyReads`.
    public var earlyExpertReadsPerLayer: Int {
        get { runner.earlyReads?.readsPerLayer ?? 0 }
        set { try? runner.setEarlyReadsPerLayer(newValue) }
    }

    /// The last `generate`'s GPU time per block, prefill and decode apart.
    public private(set) var prefillGPUProfile: [Qwen4GPUProfile.Entry] = []
    public var decodeGPUProfile: [Qwen4GPUProfile.Entry] { runner.gpuProfile?.entries ?? [] }

    /// Generates from `prompt` after a reset. `onToken` returns false to stop.
    public func generate(prompt: [Int32], maxNew: Int, sampling: Sampling = .greedy,
                         stopIDs: Set<Int32> = Qwen4Engine.defaultStopIDs,
                         onToken: (Int32) -> Bool) throws -> Stats {
        runner.reset()
        runner.gpuProfile?.reset()
        var stats = Stats()
        stats.promptTokens = prompt.count
        runner.resetTimings()
        runner.expertSkipCounts = ExpertSkipCounts()
        let io0 = model.ioCounters.snapshot()
        let p0 = DispatchTime.now().uptimeNanoseconds
        try runner.prefill(tokens: prompt, into: logits)
        stats.prefillSeconds = Double(DispatchTime.now().uptimeNanoseconds - p0) / 1e9
        let pt = runner.timings
        stats.prefillIOSeconds = Double(pt.ioNanos) / 1e9
        stats.prefillGPUWaitSeconds = Double(pt.cb1WaitNanos) / 1e9
        stats.prefillExpertsRequested = pt.expertsRequested
        stats.prefillExpertsMissed = pt.expertsMissed
        let io1 = model.ioCounters.snapshot()
        stats.prefillBytesRead = io1.delta(since: io0).bytesRead
        prefillGPUProfile = runner.gpuProfile?.entries ?? []
        runner.gpuProfile?.reset()
        var rng = SplitMixState(seed: sampling.seed)
        var next = sample(sampling, &rng)
        runner.resetTimings()
        model.ioCounters.beginReadIntervalLog()
        defer { _ = model.ioCounters.takeReadIntervals() }
        let d0 = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<maxNew {
            if stopIDs.contains(next) { break }
            guard onToken(next) else { break }
            if runner.position >= runner.maxContext { break }
            try runner.decode(token: next, into: logits)
            stats.generatedTokens += 1
            next = sample(sampling, &rng)
        }
        stats.decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - d0) / 1e9
        let t = runner.timings
        stats.ioSeconds = Double(t.ioNanos) / 1e9
        stats.cb1WaitSeconds = Double(t.cb1WaitNanos) / 1e9
        stats.expertsRequested = t.expertsRequested
        stats.expertsMissed = t.expertsMissed
        stats.keepAliveWindows = t.keepAliveWindows
        stats.keepAliveLinks = t.keepAliveLinks
        stats.keepAliveLastRanOut = t.keepAliveLastRanOut
        stats.keepAliveGatedTokens = t.keepAliveGatedTokens
        // A wasted early read may still be in flight; count it once it lands.
        try runner.earlyReads?.waitForPending()
        let io = model.ioCounters.snapshot().delta(since: io1)
        let intervals = model.ioCounters.takeReadIntervals()
        stats.reads = io.timedReads
        stats.readSeconds = Double(io.readLatencyNanos) / 1e9
        stats.storageBusySeconds = Double(DecodePhaseTimings.unionNanoseconds(
            of: intervals.map { (Double($0.start) / 1e9, Double($0.end) / 1e9) })) / 1e9
        stats.bytesRead = io.bytesRead
        stats.earlyReads = io.earlyReads
        stats.earlyReadsUsed = io.earlyReadsUsed
        return stats
    }

    // MARK: Sampling

    struct SplitMixState {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func uniform() -> Double { Double(next() >> 11) / Double(1 << 53) }
    }

    func readLogits() -> UnsafeBufferPointer<Float16> {
        UnsafeBufferPointer(start: logits.contents().bindMemory(to: Float16.self, capacity: vocabSize),
                            count: vocabSize)
    }

    /// Samples the next token from the logits the last forward wrote.
    ///
    /// One pass keeps the `topK` largest logits (no 248K-entry sort, which
    /// would cost tens of milliseconds a token on the phone's CPU), then
    /// applies temperature and top-p over them.
    func sample(_ s: Sampling, _ rng: inout SplitMixState) -> Int32 {
        let l = readLogits()
        if s.temperature <= 0 {
            var best = 0
            var bestV = -Float.infinity
            for i in 0..<l.count where Float(l[i]) > bestV { bestV = Float(l[i]); best = i }
            return Int32(best)
        }
        let k = min(s.topK, l.count)
        // Ascending by value: `top[0]` is the smallest kept.
        var top: [(id: Int, v: Float)] = []
        top.reserveCapacity(k + 1)
        for i in 0..<l.count {
            let v = Float(l[i])
            guard v.isFinite else { continue }
            if top.count == k {
                guard v > top[0].v else { continue }
                top.removeFirst()
            }
            var lo = 0, hi = top.count
            while lo < hi {
                let mid = (lo + hi) / 2
                if top[mid].v < v { lo = mid + 1 } else { hi = mid }
            }
            top.insert((i, v), at: lo)
        }
        guard !top.isEmpty else { return 0 }
        top.reverse()
        let m = top[0].v
        var probs = top.map { Double(exp(($0.v - m) / s.temperature)) }
        let total = probs.reduce(0, +)
        probs = probs.map { $0 / total }
        var cut = probs.count
        var acc = 0.0
        for (index, p) in probs.enumerated() {
            acc += p
            if acc >= Double(s.topP) { cut = index + 1; break }
        }
        let kept = probs.prefix(cut)
        let keptTotal = kept.reduce(0, +)
        var r = rng.uniform() * keptTotal
        for (index, p) in kept.enumerated() {
            r -= p
            if r <= 0 { return Int32(top[index].id) }
        }
        return Int32(top[cut - 1].id)
    }

    // MARK: Layer check

    public struct CheckSummary: Sendable {
        public var prompts = 0
        public var worstLayerRel: Float = 0
        public var worstLayer = -1
        public var routerAgreement: Double = 0
        public var prefillTop1Matches = 0
        public var decodeTop1Matches = 0
        public var decodeSteps = 0
    }

    /// Runs each prompt folder under `dumpDirectory` (one `manifest.json`
    /// each) and compares every tapped block against the reference.
    /// Teacher-forced decode feeds the reference's own generated tokens.
    public func layerCheck(dumpDirectory: URL, log: @escaping (String) -> Void) throws -> CheckSummary {
        var summary = CheckSummary()
        var routerSame = 0, routerTotal = 0
        let folders = try FileManager.default.contentsOfDirectory(at: dumpDirectory, includingPropertiesForKeys: nil)
            .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("manifest.json").path) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        for folder in folders {
            let ref = try Qwen4Dump(folder: folder)
            let ids = try ref.int32("input_ids")
            log("prompt \(folder.lastPathComponent) tokens=\(ids.count)")
            summary.prompts += 1
            runner.reset()

            var phase = "prefill"
            var lines: [Int: [String]] = [:]
            runner.debugTap = { key, layer, tokens, values in
                let name: String
                var reference: [Float]?
                switch key {
                case "ple_out":
                    name = "ple"
                    if let before = try? ref.float("\(phase).layer_out.\(layer - 1)"),
                       let add = try? ref.float("\(phase).ple_out.\(layer)") {
                        reference = zip(before, add).map { $0 + $1 }
                    }
                case "router_idx":
                    if let r = try? ref.float("\(phase).router_idx.\(layer)") {
                        var same = 0
                        for t in 0..<tokens {
                            let a = Set(values[(t * 8)..<(t * 8 + 8)].map { Int($0) })
                            let b = Set(r[(t * 8)..<(t * 8 + 8)].map { Int($0) })
                            same += a.intersection(b).count
                        }
                        routerSame += same
                        routerTotal += tokens * 8
                        lines[layer, default: []].append("router \(same)/\(tokens * 8)")
                    }
                    return
                case "final_hidden":
                    name = "final"
                    if let r = try? ref.float("\(phase).final_hidden") {
                        reference = Array(r.suffix(values.count))
                    }
                default:
                    name = key
                    reference = try? ref.float("\(phase).\(key).\(layer)")
                }
                guard let reference, reference.count == values.count else {
                    if layer >= 0 { lines[layer, default: []].append("\(name) n/a") }
                    return
                }
                let rel = Qwen4Dump.relError(values, reference)
                if key == "layer_out", rel > summary.worstLayerRel {
                    summary.worstLayerRel = rel
                    summary.worstLayer = layer
                }
                if layer >= 0 {
                    lines[layer, default: []].append("\(name) \(String(format: "%.2e", rel))")
                } else {
                    log("  \(phase) \(name) rel=\(String(format: "%.2e", rel))")
                }
            }
            defer { runner.debugTap = nil }

            try runner.prefill(tokens: ids, into: logits)
            for layer in lines.keys.sorted() {
                log("  prefill layer \(layer): " + lines[layer]!.joined(separator: " "))
            }
            lines = [:]
            let refLast = try ref.float("prefill.logits_last")
            let mine = readLogits().map { Float($0) }
            let top1 = argmax(mine), refTop1 = argmax(refLast)
            if top1 == refTop1 { summary.prefillTop1Matches += 1 }
            log("  prefill logits rel=\(String(format: "%.2e", Qwen4Dump.relError(mine, refLast))) top1=\(top1) ref=\(refTop1)")

            guard let generated = try? ref.int32("decode.generated_ids"),
                  let refTop = try? ref.int32("decode.top20_ids") else { continue }
            var matches = 0
            for (step, token) in generated.enumerated() {
                phase = "decode\(step)"
                if step >= 2 { runner.debugTap = nil }
                try runner.decode(token: token, into: logits)
                if step < 2 {
                    for layer in lines.keys.sorted() {
                        log("  decode\(step) layer \(layer): " + lines[layer]!.joined(separator: " "))
                    }
                    lines = [:]
                }
                let l = readLogits().map { Float($0) }
                let got = argmax(l)
                if Int32(got) == refTop[step * 20] { matches += 1 }
            }
            summary.decodeTop1Matches += matches
            summary.decodeSteps += generated.count
            log("  decode teacher-forced top1 \(matches)/\(generated.count)")
        }
        summary.routerAgreement = routerTotal > 0 ? Double(routerSame) / Double(routerTotal) : 0
        log("summary prompts=\(summary.prompts) worst-layer-rel=\(String(format: "%.2e", summary.worstLayerRel))@\(summary.worstLayer)"
            + " router=\(String(format: "%.4f", summary.routerAgreement))"
            + " prefill-top1=\(summary.prefillTop1Matches)/\(summary.prompts)"
            + " decode-top1=\(summary.decodeTop1Matches)/\(summary.decodeSteps)")
        return summary
    }

    // MARK: Teacher forcing

    /// The sparse-attention check's pass over a fixed text
    /// (`results/validation-results-2026-12-17-qwen4-sparse-attention/`):
    /// prefill up to each region, then feed the region's tokens one decode at
    /// a time. Each step logs `tf p=<position> top1=<id> nll=<nats>`, the NLL
    /// being that of the text's next token. At `selectPositions` each
    /// full-attention layer also logs `sel p= layer= <512 blocks>`.
    /// `sparse: false` runs dense attention throughout, the control.
    public func teacherForce(ids: [Int32], regions: [Range<Int>], selectPositions: Set<Int>,
                             sparse: Bool, emit: @escaping (String) -> Void) throws {
        precondition(ids.count <= maxContext, "text longer than the context")
        runner.reset()
        runner.sparseAttention = sparse
        defer {
            runner.sparseAttention = true
            runner.debugTap = nil
        }
        var position = 0
        for region in regions.sorted(by: { $0.lowerBound < $1.lowerBound }) {
            precondition(region.lowerBound >= position && region.upperBound < ids.count, "regions overlap or end the text")
            if region.lowerBound > position {
                try runner.prefill(tokens: Array(ids[position..<region.lowerBound]), into: nil)
            }
            for p in region {
                runner.debugTap = selectPositions.contains(p) ? { key, layer, _, values in
                    guard key == "indexer_sel" else { return }
                    emit("sel p=\(p) layer=\(layer) " + values.map { String(Int($0)) }.joined(separator: ","))
                } : nil
                try runner.decode(token: ids[p], into: logits)
                let l = readLogits()
                var best = 0
                for i in 1..<l.count where l[i] > l[best] { best = i }
                let top = Double(l[best])
                var sum = 0.0
                for v in l { sum += Foundation.exp(Double(v) - top) }
                let nll = top + Foundation.log(sum) - Double(l[Int(ids[p + 1])])
                emit(String(format: "tf p=%d top1=%d nll=%.5f", p, best, nll))
            }
            position = region.upperBound
        }
    }

    private func argmax(_ v: [Float]) -> Int {
        var best = 0
        for i in 1..<v.count where v[i] > v[best] { best = i }
        return best
    }
}

/// One prompt folder written by `reference_dump.py`: raw little-endian arrays
/// named in `manifest.json`.
struct Qwen4Dump {
    let folder: URL
    let arrays: [String: (file: String, dtype: String, count: Int)]

    init(folder: URL) throws {
        self.folder = folder
        let data = try Qwen4Model.readSmallFile(folder.appendingPathComponent("manifest.json"),
                                                maximumBytes: 8 * 1024 * 1024)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let arrays = root["arrays"] as? [String: [String: Any]] else {
            throw Qwen4Model.LoadError.unexpected("dump manifest malformed in \(folder.lastPathComponent)")
        }
        var out: [String: (String, String, Int)] = [:]
        for (name, a) in arrays {
            guard let file = a["file"] as? String, let dtype = a["dtype"] as? String,
                  let shape = a["shape"] as? [Int] else { continue }
            out[name] = (file, dtype, shape.reduce(1, *))
        }
        self.arrays = out
    }

    private func raw(_ name: String, dtype: String) throws -> Data {
        guard let a = arrays[name], a.dtype == dtype else {
            throw Qwen4Model.LoadError.missingTensor("dump array \(name)")
        }
        let data = try Qwen4Model.readSmallFile(folder.appendingPathComponent(a.file),
                                                maximumBytes: 256 * 1024 * 1024)
        guard data.count == a.count * 4 else {
            throw Qwen4Model.LoadError.unexpected("dump array \(name) has \(data.count) bytes")
        }
        return data
    }

    func float(_ name: String) throws -> [Float] {
        let d = try raw(name, dtype: "f32")
        return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    func int32(_ name: String) throws -> [Int32] {
        let d = try raw(name, dtype: "i32")
        return d.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
    }

    /// ‖a − b‖ / ‖b‖.
    static func relError(_ a: [Float], _ b: [Float]) -> Float {
        var num: Double = 0, den: Double = 0
        for i in 0..<min(a.count, b.count) {
            let d = Double(a[i]) - Double(b[i])
            num += d * d
            den += Double(b[i]) * Double(b[i])
        }
        return Float((num / max(den, 1e-30)).squareRoot())
    }
}
