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
/// slot count, context and expert skipping. It runs with its own early-read
/// and file-cache defaults (`Qwen4Engine`), so its settings offer neither.
public enum AppModelSettingsProfile: Sendable, Equatable {
    case gemma
    case qwen4

    public static func forModelKey(_ key: String) -> AppModelSettingsProfile {
        key == AppModelInstallDescriptor.qwen4Key ? .qwen4 : .gemma
    }

    /// Qwen4's default context in the app: 8,192 since 2026-12-18, the user's
    /// decision, 2,048 before. Past 2,051 tokens the full-attention layers
    /// attend sparsely, as the model defines. Checked on the iPhone 17: a chat
    /// filled to 8,191 tokens, the sparse path against a reference, and short
    /// chats unchanged in speed, +0.17 GB peak
    /// (`results/validation-results-2026-12-17-qwen4-sparse-attention/`,
    /// `results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`).
    public static let qwen4ContextTokens = 8_192

    /// The Qwen4 contexts the app takes, on every phone: any number of tokens
    /// from 2K to 32K (`Qwen4Engine.maxContextLimit`), the user's decision of
    /// 2026-12-20 (8K, 16K or 32K earlier that day). The runtime takes any
    /// length in that range: the indexer counts only whole 4-token blocks,
    /// and nothing else is sized by a multiple. The app warns when slots and
    /// context together pass the memory shown to hold (`qwen4MemoryWarning`).
    public static let qwen4ContextRange = 2_048...32_768

    /// The step Settings moves Qwen4's context by: 1K, the unit its labels
    /// count in. A stored value between steps is still valid.
    public static let qwen4ContextStep = 1_024

    /// The contexts this model takes, where the model rather than the
    /// platform sets them: Qwen4's range. Nil for Gemma, whose choices are
    /// the platform's list.
    public var contextTokenRange: ClosedRange<Int>? { self == .qwen4 ? Self.qwen4ContextRange : nil }

    /// The most context this model can be given, where the model sets it:
    /// Qwen4's 32,768. Nil for Gemma.
    public var largestContextTokens: Int? { contextTokenRange?.upperBound }

    /// Whether early reads and the file-cache bypass are this model's to
    /// set (and context, through the platform's list).
    public var offersRuntimeControls: Bool { self == .gemma }

    /// The slot counts Settings offers a model on one phone. Since
    /// 2026-12-20 the user picks any number in `minimum...maximum`, for
    /// Gemma as for Qwen4; above `safeMaximum` the app warns
    /// (`slotWarning`, `qwen4MemoryWarning`).
    public struct SlotRange: Equatable, Sendable {
        public var minimum: Int
        /// The default, and the most shown to hold up in everyday use.
        public var standard: Int
        public var safeMaximum: Int
        public var maximum: Int

        public init(minimum: Int, standard: Int, safeMaximum: Int, maximum: Int) {
            self.minimum = minimum
            self.standard = standard
            self.safeMaximum = safeMaximum
            self.maximum = maximum
        }

        /// `slots` brought into the range.
        public func clamped(_ slots: Int) -> Int { min(max(slots, minimum), maximum) }
    }

    public typealias Qwen4SlotRange = SlotRange

    /// This model's slot range on a phone with this much memory.
    public func slotRange(physicalMemoryBytes: UInt64) -> SlotRange {
        switch self {
        case .gemma: return Self.gemmaSlotRange(physicalMemoryBytes: physicalMemoryBytes)
        case .qwen4: return Self.qwen4SlotRange(physicalMemoryBytes: physicalMemoryBytes)
        }
    }

    /// Memory one slot of this model takes over all its layers: Gemma's 30
    /// layers of 3,358,720 B experts, Qwen4's 40 i-quant experts of about 1.19 MB.
    public var bytesPerSlot: UInt64 {
        self == .qwen4 ? Self.qwen4BytesPerSlot : Self.gemmaBytesPerSlot
    }

    /// Gemma's slots on the phone, any number in the range since 2026-12-20
    /// (16, 24 or 32 before), the user's decision. Below 12 GB: 24 by default
    /// and the most shown to hold; at 32 the iPhone 17 had no room left for
    /// the system photo picker (`results/benchmark-results-2026-09-24-ios-vision-memory/`),
    /// so 32 is the cap. 12 GB phones: 32 by default since 2026-11-12, and up
    /// to 48, untested. 16 is the floor: chunked prefill needs it
    /// (`RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill`).
    public static func gemmaSlotRange(physicalMemoryBytes: UInt64) -> SlotRange {
        BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes)
            ? SlotRange(minimum: 16, standard: 32, safeMaximum: 32, maximum: 48)
            : SlotRange(minimum: 16, standard: 24, safeMaximum: 24, maximum: 32)
    }

    /// Memory one Gemma slot takes over its 30 layers: one 3,358,720 B expert
    /// per layer.
    public static let gemmaBytesPerSlot: UInt64 = 30 * 3_358_720

    /// The warning for a Gemma slot count above what this phone has shown to
    /// hold, or nil. Facts only: no speeds.
    public static func gemmaSlotWarning(slots: Int, physicalMemoryBytes: UInt64) -> String? {
        let range = gemmaSlotRange(physicalMemoryBytes: physicalMemoryBytes)
        guard slots > range.safeMaximum else { return nil }
        if BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes) {
            return "Above \(range.safeMaximum) is untested on iPhones with this much memory. "
                + "iOS may close the app, or other apps, while a reply is written."
        }
        return "Above \(range.safeMaximum) is untested in everyday use. At 32, an iPhone 17 had "
            + "no memory left to open the photo picker. "
            + "iOS may close the app, or other apps, while a reply is written."
    }

    /// The warning Settings shows under this model's slots, or nil: Qwen4's
    /// covers slots and context together, Gemma's the slots alone.
    public func memoryWarning(slots: Int, contextTokens: Int, physicalMemoryBytes: UInt64) -> String? {
        switch self {
        case .gemma:
            return Self.gemmaSlotWarning(slots: slots, physicalMemoryBytes: physicalMemoryBytes)
        case .qwen4:
            return Self.qwen4MemoryWarning(slots: slots, contextTokens: contextTokens,
                                           physicalMemoryBytes: physicalMemoryBytes)
        }
    }

    /// Below 12 GB: 25 by default, the most that survived real use on the
    /// iPhone 17 (a chat filled to 8K with the phone locked and Photos open,
    /// `results/validation-results-2026-12-20-ios-qwen4-realuse-25/`); 37 was
    /// killed for `proc-thrashing` and the phone then restarted (54d2a88);
    /// 29 and 33 finished harness runs only
    /// (`results/benchmark-results-2026-12-20-ios-qwen4-slots-v2/`). The cap,
    /// 48, is above all of those, for the user to choose with the warning:
    /// about 43 slots match the GPU memory of Gemma at its default of 24
    /// (4,509 MiB against Qwen4's 3,664 MiB at 25), the user's choice of
    /// 2026-12-20. 12 GB phones keep 38, what their old default of 24 setting
    /// units held, unmeasured; their cap of 64 is about what matches Gemma at
    /// 32 there (about 60).
    /// 16 is the floor: the fewest measured on the phone.
    public static func qwen4SlotRange(physicalMemoryBytes: UInt64) -> Qwen4SlotRange {
        BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes)
            ? Qwen4SlotRange(minimum: 16, standard: 38, safeMaximum: 38, maximum: 64)
            : Qwen4SlotRange(minimum: 16, standard: 25, safeMaximum: 25, maximum: 48)
    }

    /// Any Qwen4 slot count a stored entry may hold, on any phone. The load
    /// clamps it to the phone's range. 8 is the experts a token uses; 256 the
    /// experts in a layer.
    public static let qwen4SlotBounds = 8...256

    /// Memory one Qwen4 slot takes over all 40 layers: one IQ3_XXS expert's
    /// page-rounded buffer per layer, as the harness logs it
    /// (`slot-bytes-all-layers`).
    public static let qwen4BytesPerSlot: UInt64 = 47_628_288

    /// Memory one token of Qwen4 context takes, allocated for the whole
    /// context at load: K and V over the 10 full-attention layers (20 KiB),
    /// the sparse-attention indexer's raw and block keys (3.75 KiB), and the
    /// indexer's score scratch for a 1,024-token chunk (1 KiB). On paper,
    /// 2K → 8K is +0.166 GB; the phone measured +0.162 to +0.168 GB of peak
    /// footprint (`results/validation-results-2026-12-17-qwen4-sparse-attention/`).
    public static let qwen4BytesPerContextToken: UInt64 = 25_344

    /// What a Qwen4 slot count and context allocate between them, the part
    /// of the GPU memory these two settings move.
    public static func qwen4SettingBytes(slots: Int, contextTokens: Int) -> UInt64 {
        UInt64(max(slots, 0)) * qwen4BytesPerSlot + UInt64(max(contextTokens, 0)) * qwen4BytesPerContextToken
    }

    /// The one warning Settings shows for Qwen4's memory, or nil: when slots
    /// and context together allocate more than this phone's tested level,
    /// the safe slot count at 8K (25 slots at 8K, about 3.66 GiB of GPU memory
    /// in all, on 8 GB phones; 38 at 8K on 12 GB phones). It names the cause.
    /// Facts only: no speeds.
    public static func qwen4MemoryWarning(slots: Int, contextTokens: Int,
                                          physicalMemoryBytes: UInt64) -> String? {
        let range = qwen4SlotRange(physicalMemoryBytes: physicalMemoryBytes)
        let tested = qwen4SettingBytes(slots: range.safeMaximum, contextTokens: qwen4ContextTokens)
        let asked = qwen4SettingBytes(slots: slots, contextTokens: contextTokens)
        guard asked > tested else { return nil }
        guard contextTokens != qwen4ContextTokens else {
            return qwen4SlotWarning(slots: slots, physicalMemoryBytes: physicalMemoryBytes)
        }
        let twelve = BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes)
        let extra = String(format: "%.1f", Double(asked - tested) / 1e9)
        let fits = Int((tested - qwen4SettingBytes(slots: 0, contextTokens: contextTokens)) / qwen4BytesPerSlot)
        let size = contextLabel(contextTokens)
        var text = "\(slots) slots with a \(size) context take about \(extra) GB more "
            + "memory than \(range.safeMaximum) slots at 8K, "
            + (twelve ? "this iPhone's default. " : "the most that held up in everyday use on an iPhone 17. ")
        if fits >= range.minimum {
            text += "At \(size), \(fits) slots or fewer stay within that. "
        }
        return text + "iOS may close the app, or other apps, while a reply is written."
    }

    /// A context size in the K its settings count in: "8K", or "8.5K"
    /// for a value between whole K.
    public static func contextLabel(_ tokens: Int) -> String {
        tokens % 1_024 == 0 ? "\(tokens / 1_024)K"
            : String(format: "%.1fK", Double(tokens) / 1_024)
    }

    /// The warning for a Qwen4 slot count above the range this phone has
    /// shown to hold, at the 8K context, or nil. Facts only: no speeds.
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
        case .qwen4: context = Self.qwen4ContextRange.contains(settings.contextTokens)
        }
        let slots = self == .qwen4
            ? Self.qwen4SlotBounds.contains(settings.expertCacheSlots)
            : AppRuntimeOptions.gemmaSlotBounds.contains(settings.expertCacheSlots)
        return context && slots
            && AppRuntimeOptions.allowedEarlyExpertReads.contains(settings.earlyExpertReads)
            && AppRuntimeOptions.allowedExpertSkipThresholds.contains(settings.expertSkipThreshold)
            && settings.temperature.isFinite && (0...2).contains(settings.temperature)
            && (1...256).contains(settings.topK)
            && settings.topP.isFinite && (0.01...1).contains(settings.topP)
    }
}
