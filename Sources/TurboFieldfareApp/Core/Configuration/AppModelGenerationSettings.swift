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

    /// The slot counts offered on a phone with this much memory.
    ///
    /// Qwen4: 16 under 12 GB, because iOS wires Qwen4's whole resident buffer
    /// and the iPhone 17 (8 GB) was killed at 24
    /// (`results/benchmark-results-2026-12-05-ios-qwen4-slots16/`). 12 GB
    /// phones also get 24, unmeasured, which leaves about 6 GB wired.
    public func slotOptions(physicalMemoryBytes: UInt64) -> [Int] {
        switch self {
        case .gemma:
            return [16, 24] + (BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes) ? [32] : [])
        case .qwen4:
            return BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes) ? [16, 24] : [16]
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
            settings.expertCacheSlots = slotOptions(physicalMemoryBytes: physicalMemoryBytes).last ?? 16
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
        return context
            && AppRuntimeOptions.allowedSlotCounts.contains(settings.expertCacheSlots)
            && AppRuntimeOptions.allowedEarlyExpertReads.contains(settings.earlyExpertReads)
            && AppRuntimeOptions.allowedExpertSkipThresholds.contains(settings.expertSkipThreshold)
            && settings.temperature.isFinite && (0...2).contains(settings.temperature)
            && (1...256).contains(settings.topK)
            && settings.topP.isFinite && (0.01...1).contains(settings.topP)
    }
}
