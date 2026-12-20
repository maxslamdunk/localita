public enum RuntimeHeadPath: String, Codable, Sendable {
    case fusedRows = "fused-rows"
    case logits
}

public enum RuntimePrefillPolicy: String, Codable, Sendable {
    case off
    case chunked
}

public enum RuntimePrefillAttentionPath: String, Codable, Sendable {
    case causalTiled = "causal-tiled"
    case fullTensorOps2DPreferred = "full-tensorops-2d-preferred"
    case fullTensorOps2DValidityV2 = "full-tensorops-2d-validity-v2"
}

public enum RuntimeExpertCachePolicy: String, Codable, Sendable {
    case lfu
    case lru
}

public struct RuntimeConfiguration: Sendable, Equatable {
    /// The slot counts the Mac tools (CLI, server, the Mac app's inspector)
    /// offer. The runtime itself takes any count in `expertCacheSlotBounds`.
    public static let allowedExpertCacheSlots = [8, 16, 24, 32]
    /// Any slot count the runtime takes: nothing in the expert cache or the
    /// prefill tiles is sized by a fixed count. 8 is the experts one token
    /// routes to; 64 is above every app's cap (48, a 12 GB iPhone). Since
    /// 2026-12-20, when the iOS app's slots became a stepper.
    public static let expertCacheSlotBounds = 8...64
    public static let allowedPrefillChunkTokens = PrefillRuntimeConfig.allowedChunkTokens
    /// The `miss:<t>` thresholds the apps offer besides off.
    public static let allowedExpertSkipMissThresholds = [0.08, 0.10]
    public static let minimumExpertCacheSlotsForChunkedPrefill = 16

    /// The production slot count, which differs by platform because what it
    /// costs differs by platform. Slots are **per layer**: 30 × `slotCount`
    /// buffers of 3,358,720 B, so 16 → 32 is **+1.61 GB**, not +54 MB.
    ///
    /// **16 on macOS.** CACHE-03 measured 32 as actively harmful on the 8 GB
    /// validation host, where the cache thrashed and decode collapsed to
    /// 1.578 tok/s with `io` at 318.3 ms/token.
    ///
    /// **24 on iOS, since 2026-09-24 (32 from 2026-09-16).** 32 measured
    /// fastest on the iPhone 17, **+59 / +56 / +34%** over 16 slots, and 24
    /// measured +37 / +28 / +21% (2026-09-16). But at 32 the chat app rests at
    /// about 4.1 GB. That left no room for the system photo picker: the app was
    /// killed for `proc-thrashing` with it open, and iOS starts killing other
    /// processes from about 3.9 GB. At 24 the app rests at about 3.3 GB, and the
    /// same text-and-two-photos session completed with the compressor running
    /// at half the rate (`results/benchmark-results-2026-09-24-ios-vision-memory/`).
    /// 32 stays selectable in the iOS Settings sheet.
    ///
    /// This is memory-funded speed, not a free win — report it as such.
    ///
    /// Prefill chunk *size* deliberately gets **no** equivalent constant. The
    /// measured-best iOS policy is `auto`, which picks the smallest allowed
    /// size covering the prompt and so cannot be expressed as a fixed default;
    /// it is resolved where the prompt length is known, as `Run.swift` does for
    /// the CLI. The *ceiling* `auto` may reach is platform-split in the same
    /// spirit as this constant — see `PrefillRuntimeConfig.maxChunkTokens`,
    /// where the memory that ceiling costs is what differs between platforms.
    public static let productionExpertCacheSlots: Int = {
        #if os(iOS)
        return 24
        #else
        return 16
        #endif
    }()
    /// The one rendering shared by every help text and every rejection that
    /// names one of the arrays above, so neither can name a value the guard
    /// does not accept: the hardcoded "32, 64, or 128" outlived the widening of
    /// the allowed set and told users 256 was illegal while the guard accepted
    /// it. It lives here, beside the arrays, because the CLI's usage and the
    /// server's usage and rejections all render the same sets.
    ///
    /// `alsoAccepting` appends parse-level aliases after the integers, so
    /// `--prefill-chunk-tokens` renders "32, 64, 128, 256, or auto". They come
    /// last because they are not members of the array the guards test, and
    /// because the help line's integers are read back by
    /// `usageNamesExactlyTheAllowedValues`.
    public static func allowedValueList(_ values: [Int],
                                        alsoAccepting aliases: [String] = []) -> String {
        let words = values.map(String.init) + aliases
        switch words.count {
        case 0: return ""
        case 1: return words[0]
        case 2: return "\(words[0]) or \(words[1])"
        default:
            return words.dropLast().joined(separator: ", ") + ", or " + words[words.count - 1]
        }
    }

    public let expertCacheSlots: Int
    public let expertCachePolicy: RuntimeExpertCachePolicy
    public let rdadvisePolicy: RDAdvicePolicyMode
    public let prefillPolicy: RuntimePrefillPolicy
    public let prefillChunkTokens: Int
    public let prefillAttentionPath: RuntimePrefillAttentionPath
    public let headPath: RuntimeHeadPath
    /// Read one of the next layer's experts while storage is idle
    /// (`NextLayerExpertPrefetcher`). **On by default on both platforms since
    /// 2026-10-03.** Output is byte-identical either way; the trade is
    /// bytes/token for time. On the iPhone 17 at 24 slots, with the fitted
    /// guess, about **+17–20% tok/s for +11–18% bytes/token**, because the
    /// extra reads use storage time that was idle. On the Mac at 16 slots the
    /// short case gained +16.5% with the unfitted guess and a further +5.4%
    /// with the fitted one. Costs one 3.36 MB staging buffer plus the mapped
    /// 11.1 MB guess file. See
    /// `results/benchmark-results-2026-10-03-ios-fitted-guess/results.md`.
    public let earlyExpertRead: Bool
    /// How many of the next layer's likeliest uncached experts the early read
    /// fetches, 1 to `NextLayerExpertPrefetcher.maxReadsPerLayer`. **1 on both
    /// platforms.** On the M1 two beat one by +11.5 / +13.7 / +14.8%
    /// (`results/benchmark-results-2026-10-07-early-read-v3/`); on the iPhone 17
    /// two lost −25.9 / −14.6 / −20.7%, because the phone's storage serves one
    /// read at a time (`results/benchmark-results-2026-10-08-ios-early-read-x2/`).
    /// `TURBO_FIELDFARE_EARLY_EXPERT_READS` overrides it.
    public let earlyExpertReadsPerLayer: Int
    /// Whether routed-expert reads skip the OS file cache (`F_NOCACHE`). **On
    /// on iOS, off on macOS** (`PreadExpertStreamer.readsBypassFileCacheByDefault`).
    /// `TURBO_FIELDFARE_EXPERT_READ_NOCACHE` overrides it.
    public let expertReadsBypassFileCache: Bool
    /// In decode, drop a routed expert that would be a foreground read and
    /// that the router weighs under this (`ExpertSkipPolicy`, `miss:<t>`); nil
    /// is off. **This changes the output.** Default `productionExpertSkipMissThreshold`.
    /// `TURBO_FIELDFARE_EXPERT_SKIP` overrides it.
    public let expertSkipMissThreshold: Double?

    /// **0.10 on iOS since 2026-11-12 (0.08 from 2026-11-08), off on macOS.**
    /// The user's decision. On 3,321 graded questions in a GPU simulation of
    /// the app, 0.10 was no worse than 0.08 (+0.30 MMLU-Pro, +0.61 GSM8K
    /// points) and −0.25 / −0.45 against off, neither significant
    /// (`results/validation-results-2026-11-11-skip-accuracy/`). On an iPhone
    /// 18 Pro it was 13–15% faster than 0.08, one run per setting
    /// (`results/benchmark-results-2026-11-10-ios-settings-sweep/`). Its speed
    /// on the iPhone 17 is unmeasured; 0.08 gave +32.9 / +18.2 / +26.0% tok/s
    /// there (`results/benchmark-results-2026-11-08-ios-expert-skip/`). On the
    /// M1, 0.10 cost 0.94× the KL of one INT4 rounding, 0.08 0.55×
    /// (`results/research-results-2026-10-04-lossy-experts/`). The Mac has no
    /// speed A/B, so it stays off there.
    public static let productionExpertSkipMissThreshold: Double? = {
        #if os(iOS)
        return 0.10
        #else
        return nil
        #endif
    }()

    public init(expertCacheSlots: Int = RuntimeConfiguration.productionExpertCacheSlots,
                expertCachePolicy: RuntimeExpertCachePolicy = .lfu,
                rdadvisePolicy: RDAdvicePolicyMode = .off,
                prefillEnabled: Bool = true,
                prefillChunkTokens: Int = 128,
                prefillAttentionPath: RuntimePrefillAttentionPath = .fullTensorOps2DPreferred,
                forceLogitsHead: Bool = false,
                earlyExpertRead: Bool = true,
                earlyExpertReadsPerLayer: Int = 1,
                expertReadsBypassFileCache: Bool = PreadExpertStreamer.readsBypassFileCacheByDefault,
                expertSkipMissThreshold: Double? = RuntimeConfiguration.productionExpertSkipMissThreshold) {
        precondition(Self.expertCacheSlotBounds.contains(expertCacheSlots),
                     "unsupported expert-cache slot count")
        precondition(Self.allowedPrefillChunkTokens.contains(prefillChunkTokens),
                     "unsupported prefill chunk size")
        precondition((1...NextLayerExpertPrefetcher.maxReadsPerLayer).contains(earlyExpertReadsPerLayer),
                     "unsupported early expert read count")
        self.expertCacheSlots = expertCacheSlots
        self.expertCachePolicy = expertCachePolicy
        self.rdadvisePolicy = rdadvisePolicy
        self.prefillPolicy = prefillEnabled ? .chunked : .off
        self.prefillChunkTokens = prefillChunkTokens
        self.prefillAttentionPath = prefillAttentionPath
        self.headPath = forceLogitsHead ? .logits : .fusedRows
        self.earlyExpertRead = earlyExpertRead
        self.earlyExpertReadsPerLayer = earlyExpertReadsPerLayer
        self.expertReadsBypassFileCache = expertReadsBypassFileCache
        self.expertSkipMissThreshold = expertSkipMissThreshold
    }

    public static var production: RuntimeConfiguration {
        RuntimeConfiguration()
    }

    public var fp16RingEnabled: Bool { true }
    public var rdadviseEnabled: Bool { rdadvisePolicy != .off }
    public var prefillConfig: PrefillRuntimeConfig {
        switch prefillPolicy {
        case .off:
            return .off
        case .chunked:
            return .production(chunkTokens: prefillChunkTokens)
        }
    }
    public var modelExpertCachePolicy: ExpertCachePolicy {
        expertCachePolicy == .lru ? .lru : .lfu
    }
}
