import Foundation
import TurboFieldfare

/// The settings one model keeps for itself: what it runs with (context and
/// expert reads) and how it samples. Each model has its own, so moving to
/// another model and back finds each where it was left
/// (`MacAppSettings.modelSettings`).
public struct AppModelGenerationSettings: Codable, Equatable, Sendable {
    public var contextTokens: Int
    public var expertCacheSlots: Int
    public var temperature: Double
    public var topKEnabled: Bool
    public var topK: Int
    public var topPEnabled: Bool
    public var topP: Double
    public var earlyExpertReads: Int
    public var expertReadsBypassFileCache: Bool
    public var expertSkipThreshold: Double

    public init(contextTokens: Int, expertCacheSlots: Int, temperature: Double,
                topKEnabled: Bool, topK: Int, topPEnabled: Bool, topP: Double,
                earlyExpertReads: Int, expertReadsBypassFileCache: Bool,
                expertSkipThreshold: Double) {
        self.contextTokens = contextTokens
        self.expertCacheSlots = expertCacheSlots
        self.temperature = temperature
        self.topKEnabled = topKEnabled
        self.topK = topK
        self.topPEnabled = topPEnabled
        self.topP = topP
        self.earlyExpertReads = earlyExpertReads
        self.expertReadsBypassFileCache = expertReadsBypassFileCache
        self.expertSkipThreshold = expertSkipThreshold
    }
}

/// Which settings a model reads, which values it offers, and its defaults.
///
/// Gemma-architecture models read every setting. Qwen4 reads sampling, its
/// slot count and expert skipping. It runs at a fixed 8,192-token context and
/// with its own early-read and file-cache defaults (`Qwen4Engine`), so its
/// settings offer neither.
public enum AppModelSettingsProfile: Sendable, Equatable {
    case gemma
    case qwen4

    public static func forModelKey(_ key: String) -> AppModelSettingsProfile {
        key == AppModelInstallDescriptor.qwen4Key ? .qwen4 : .gemma
    }

    /// Qwen4's one context in the app: 8,192 since 2026-12-18, the user's
    /// decision, 2,048 before. Past 2,051 tokens the full-attention layers
    /// attend sparsely, as the model defines. Checked on the iPhone 17: a chat
    /// filled to 8,191 tokens, the sparse path against a reference, and short
    /// chats unchanged in speed, +0.17 GB peak
    /// (`results/validation-results-2026-12-17-qwen4-sparse-attention/`,
    /// `results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`).
    /// The runtime allows up to `Qwen4Engine.maxContextLimit`.
    public static let qwen4ContextTokens = 8_192

    /// The most context this model can be given, where it is fixed by the
    /// model rather than by the platform: Qwen4's 8,192. Nil for Gemma, whose
    /// limit is the platform's choice list.
    public var largestContextTokens: Int? { self == .qwen4 ? Self.qwen4ContextTokens : nil }

    /// Whether context, early reads and the file-cache bypass are this
    /// model's to set.
    public var offersRuntimeControls: Bool { self == .gemma }

    /// The slot counts a picker offers on a phone with this much memory:
    /// Gemma's. Qwen4's slots are a number in a range instead
    /// (`qwen4SlotRange`), so this is empty for it.
    public func slotOptions(physicalMemoryBytes: UInt64) -> [Int] {
        switch self {
        case .gemma:
            return [16, 24] + (BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes) ? [32] : [])
        case .qwen4:
            return []
        }
    }

    /// The Qwen4 slot counts the app takes: its i-quant experts per layer,
    /// each slot about 47.6 MB over the 40 layers. Since 2026-12-20 the user
    /// picks any number in `minimum...maximum`; above `safeMaximum` the app
    /// warns (`qwen4SlotWarning`).
    public struct Qwen4SlotRange: Equatable, Sendable {
        public var minimum: Int
        /// The default, and the most shown to hold up in everyday use.
        public var standard: Int
        public var safeMaximum: Int
        public var maximum: Int
    }

    /// Below 12 GB: 25 by default, the most that survived real use on the
    /// iPhone 17 (a chat filled to 8K with the phone locked and Photos open,
    /// `results/validation-results-2026-12-20-ios-qwen4-realuse-25/`); 37 was
    /// killed for `proc-thrashing` and the phone then restarted (54d2a88);
    /// 29 and 33 finished harness runs only
    /// (`results/benchmark-results-2026-12-20-ios-qwen4-slots-v2/`). The cap,
    /// 40, is above all of those, for the user to choose with the warning.
    /// 12 GB phones keep 38, what their old default of 24 setting units held,
    /// unmeasured; their cap of 64 leaves room on paper for 1.2 GB more.
    /// 16 is the floor: the fewest measured on the phone.
    public static func qwen4SlotRange(physicalMemoryBytes: UInt64) -> Qwen4SlotRange {
        BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes)
            ? Qwen4SlotRange(minimum: 16, standard: 38, safeMaximum: 38, maximum: 64)
            : Qwen4SlotRange(minimum: 16, standard: 25, safeMaximum: 25, maximum: 40)
    }

    /// Any Qwen4 slot count a stored entry may hold, on any phone. The load
    /// clamps it to the phone's range. 8 is the experts a token uses; 256 the
    /// experts in a layer.
    public static let qwen4SlotBounds = 8...256

    /// Memory one Qwen4 slot takes over all 40 layers: one IQ3_XXS expert's
    /// page-rounded buffer per layer, as the harness logs it
    /// (`slot-bytes-all-layers`).
    public static let qwen4BytesPerSlot: UInt64 = 47_628_288

    /// The warning shown for a Qwen4 slot count above the range this phone
    /// has shown to hold, or nil. Facts only: no speeds.
    public static func qwen4SlotWarning(slots: Int, physicalMemoryBytes: UInt64) -> String? {
        let range = qwen4SlotRange(physicalMemoryBytes: physicalMemoryBytes)
        guard slots > range.safeMaximum else { return nil }
        if BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes) {
            return "Above \(range.safeMaximum) is untested on iPhones with this much memory. "
                + "iOS may close the app, or other apps, while a reply is written."
        }
        return "Above \(range.safeMaximum) is untested in everyday use. On an iPhone 17, 29 and 33 "
            + "finished a benchmark, but at 37 iOS closed the app and the iPhone restarted. "
            + "iOS may close the app, or other apps, while a reply is written."
    }

    /// The Qwen4 slots an older settings file's value stood for. Before
    /// 2026-12-20 Qwen4's setting counted memory in units of the former
    /// affine expert (1,900,544 B per layer): 16 of them held 25 i-quant
    /// experts and 24 held 38, as the engine computed it.
    public static func qwen4Slots(fromSettingUnits units: Int) -> Int {
        switch units {
        case 16: return 25
        case 24: return 38
        default: return max(qwen4SlotBounds.lowerBound, min(qwen4SlotBounds.upperBound, units * 25 / 16))
        }
    }

    /// A fresh install's settings for this model.
    ///
    /// Gemma's are `MacAppSettings()`'s, as they always were. Qwen4's sampling
    /// is the model card's non-thinking setting (temperature 0.7, top-p 0.80,
    /// top-k 20), without its presence penalty of 1.5, which the sampler does
    /// not have. Expert skipping starts off: it changes the output, and its
    /// speed and quality cost on Qwen4 are unmeasured. Its early-read and
    /// file-cache fields are stored but not read.
    public func defaults(physicalMemoryBytes: UInt64) -> AppModelGenerationSettings {
        let gemma = MacAppSettings().generation
        switch self {
        case .gemma:
            return gemma
        case .qwen4:
            var settings = gemma
            settings.contextTokens = Self.qwen4ContextTokens
            settings.expertCacheSlots = Self.qwen4SlotRange(physicalMemoryBytes: physicalMemoryBytes).standard
            settings.temperature = 0.7
            settings.topKEnabled = true
            settings.topK = 20
            settings.topPEnabled = true
            settings.topP = 0.80
            settings.expertSkipThreshold = 0
            return settings
        }
    }

    /// Whether a stored entry is one this model can run. An entry that is not
    /// is dropped on load and the model starts from its defaults.
    public func isValid(_ settings: AppModelGenerationSettings) -> Bool {
        let context: Bool
        switch self {
        case .gemma: context = AppContextLengthOption.allCases.contains { $0.tokens == settings.contextTokens }
        case .qwen4: context = settings.contextTokens == Self.qwen4ContextTokens
        }
        let slots = self == .qwen4
            ? Self.qwen4SlotBounds.contains(settings.expertCacheSlots)
            : AppRuntimeOptions.allowedSlotCounts.contains(settings.expertCacheSlots)
        return context && slots
            && AppRuntimeOptions.allowedEarlyExpertReads.contains(settings.earlyExpertReads)
            && AppRuntimeOptions.allowedExpertSkipThresholds.contains(settings.expertSkipThreshold)
            && settings.temperature.isFinite && (0...2).contains(settings.temperature)
            && (1...256).contains(settings.topK)
            && settings.topP.isFinite && (0.01...1).contains(settings.topP)
    }
}
