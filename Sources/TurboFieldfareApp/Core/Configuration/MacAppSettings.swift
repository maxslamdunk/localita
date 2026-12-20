import Foundation
import TurboFieldfare

struct MacAppSettings: Codable, Equatable, Sendable {
    static let fileName = "mac-app-settings.json"
    static let currentVersion = 3

    /// This build's number (`CFBundleVersion`) on iOS; nil on the Mac, which
    /// never resets on an update.
    static let currentAppBuild: String? = {
        #if os(iOS)
        return Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String
        #else
        return nil
        #endif
    }()

    var version: Int = currentVersion
    /// The iOS build that last opened this file. When another build opens it,
    /// the speed and generation settings go back to their defaults
    /// (`resetSpeedAndGeneration`), the user's decision of 2026-11-12 while
    /// the app is on TestFlight: someone who changed a setting without knowing
    /// what it does is back on the defaults with the next build. A key of its
    /// own, not the version, because upstream's version 4 already means
    /// something else, and an older build ignores a key it does not know.
    var lastAppBuild: String? = currentAppBuild
    var contextTokens: Int = AppContextLengthOption.eightK.tokens
    /// The platform's production default, **not** a literal: 16 on macOS, 24
    /// on iOS, and 32 on a 12 GB iPhone.
    /// A hardcoded 16 here is indistinguishable from a deliberate choice once
    /// it reaches `AppModel.runtimeOptions`, so it silently held the phone at
    /// the old value while the constant claimed otherwise — the same drift
    /// `HarnessSettings` was fixed for, reaching the app by a second route.
    /// No macOS behaviour change: the constant *is* 16 there.
    /// On a 12 GB iPhone, 32 (`AppRuntimeOptions.defaultExpertCacheSlots`).
    var expertCacheSlots: Int = AppRuntimeOptions.defaultExpertCacheSlots(
        physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory)
    var temperature: Double = 0.2
    var topKEnabled: Bool = true
    var topK: Int = 64
    var topPEnabled: Bool = true
    var topP: Double = 0.95
    var prefillEnabled: Bool = true
    var newlineShortcut: AppNewlineShortcut = .return
    var showPromptExamples: Bool = true
    var textSize: AppTextSize = .standard
    /// Whether the list of chats is showing. Remembered because hiding it is a
    /// choice about how the window looks, and a window that forgot it every
    /// launch would be making that choice again for the user each time.
    var sidebarVisible: Bool = true
    /// Whether the Inspector is showing. Remembered for the same reason the
    /// sidebar is: it is a choice about the window, not about one session.
    var inspectorVisible: Bool = true
    var visionResidencyPolicy: VisionResidencyPolicy = .onDemand
    var rdadvisePolicy: AppRDAdvicePolicy = .off
    var loadModelOnLaunch: Bool = false
    /// iOS only: whether a reply keeps generating after the user leaves the
    /// app, in a Picture in Picture window, and pauses on a lock rather than
    /// stopping. On by default since 2026-11-08. The Mac ignores it.
    var backgroundGeneration: Bool = true
    /// Early expert reads per layer: 0 (off), 1 (the default) or 2. Changing
    /// it needs a reload, like slots.
    var earlyExpertReads: Int = 1
    /// `F_NOCACHE` on expert reads; the platform default, on iOS only.
    var expertReadsBypassFileCache: Bool = PreadExpertStreamer.readsBypassFileCacheByDefault
    /// Expert skipping: 0 (off), 0.08 or 0.10; the platform default, 0.10 on
    /// iOS. A file from before the setting starts on the default.
    var expertSkipThreshold: Double = AppRuntimeOptions.defaultExpertSkipThreshold
    /// Each model's own settings, by `AppModelInstallDescriptor.key`.
    ///
    /// The top-level fields above stay what they were, the settings of a
    /// Gemma-architecture model, so an older build and the Mac read the file
    /// as before. They are also where a Gemma-architecture model without an
    /// entry starts. That is how a file from before per-model settings carries
    /// the user's choices over. A Qwen4 model without an entry starts from its
    /// own defaults (`AppModelSettingsProfile.defaults`). Additive: an older
    /// build ignores the key, and a file without it has no entries.
    var modelSettings: [String: AppModelGenerationSettings] = [:]
    /// Whether a Qwen4 entry's `expertSkipThreshold` is its own. Before
    /// 2026-12-14 Qwen4 stored Gemma's default there (0.10 on iOS) without
    /// reading it. A file without this key is from then, and its Qwen4 entries
    /// load with skipping off, Qwen4's default.
    var qwen4ExpertSkipIsOwn = true
    /// Whether a Qwen4 entry's `expertCacheSlots` counts i-quant experts.
    /// Before 2026-12-20 it counted memory in units of the former affine
    /// expert (16 held 25 experts). A file without this key is from then, and
    /// its Qwen4 entries are converted (`AppModelSettingsProfile.qwen4Slots(fromSettingUnits:)`).
    var qwen4SlotsAreExperts = true

    private enum CodingKeys: String, CodingKey {
        case version
        case lastAppBuild
        case contextTokens
        case expertCacheSlots
        case temperature
        case topKEnabled
        case topK
        case topPEnabled
        case topP
        case prefillEnabled
        case newlineShortcut
        case showPromptExamples
        case textSize
        case sidebarVisible
        case inspectorVisible
        case visionResidencyPolicy
        case rdadvisePolicy
        case loadModelOnLaunch
        /// Stored under a new name since it became on by default. Every file
        /// before then holds `backgroundGeneration: false`, written as the old
        /// default, not chosen, so it is left unread and everyone starts on.
        /// Renaming the key, not bumping the version, because upstream's
        /// version 4 already means something else.
        case backgroundGeneration = "keepGeneratingInBackground"
        case earlyExpertReads
        case expertReadsBypassFileCache
        case expertSkipThreshold
        case modelSettings
        case qwen4ExpertSkipIsOwn
        case qwen4SlotsAreExperts
    }

    init(version: Int = currentVersion,
         lastAppBuild: String? = currentAppBuild,
         contextTokens: Int = AppContextLengthOption.eightK.tokens,
         expertCacheSlots: Int = AppRuntimeOptions.defaultExpertCacheSlots(
             physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory),
         temperature: Double = 0.2,
         topKEnabled: Bool = true,
         topK: Int = 64,
         topPEnabled: Bool = true,
         topP: Double = 0.95,
         prefillEnabled: Bool = true,
         newlineShortcut: AppNewlineShortcut = .return,
         showPromptExamples: Bool = true,
         textSize: AppTextSize = .standard,
         sidebarVisible: Bool = true,
         inspectorVisible: Bool = true,
         visionResidencyPolicy: VisionResidencyPolicy = .onDemand,
         rdadvisePolicy: AppRDAdvicePolicy = .off,
         loadModelOnLaunch: Bool = false,
         backgroundGeneration: Bool = true,
         earlyExpertReads: Int = 1,
         expertReadsBypassFileCache: Bool = PreadExpertStreamer.readsBypassFileCacheByDefault,
         expertSkipThreshold: Double = AppRuntimeOptions.defaultExpertSkipThreshold,
         modelSettings: [String: AppModelGenerationSettings] = [:]) {
        self.version = version
        self.lastAppBuild = lastAppBuild
        self.contextTokens = contextTokens
        self.expertCacheSlots = expertCacheSlots
        self.temperature = temperature
        self.topKEnabled = topKEnabled
        self.topK = topK
        self.topPEnabled = topPEnabled
        self.topP = topP
        self.prefillEnabled = prefillEnabled
        self.newlineShortcut = newlineShortcut
        self.showPromptExamples = showPromptExamples
        self.textSize = textSize
        self.sidebarVisible = sidebarVisible
        self.inspectorVisible = inspectorVisible
        self.visionResidencyPolicy = visionResidencyPolicy
        self.rdadvisePolicy = rdadvisePolicy
        self.loadModelOnLaunch = loadModelOnLaunch
        self.backgroundGeneration = backgroundGeneration
        self.earlyExpertReads = earlyExpertReads
        self.expertReadsBypassFileCache = expertReadsBypassFileCache
        self.expertSkipThreshold = expertSkipThreshold
        self.modelSettings = modelSettings
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decode(Int.self, forKey: .version)
        // Absent in a file from before build 8, which then counts as another
        // build's and is reset once.
        lastAppBuild = try container.decodeIfPresent(String.self, forKey: .lastAppBuild)
        contextTokens = try container.decode(Int.self, forKey: .contextTokens)
        expertCacheSlots = try container.decode(Int.self, forKey: .expertCacheSlots)
        temperature = try container.decode(Double.self, forKey: .temperature)
        topKEnabled = try container.decode(Bool.self, forKey: .topKEnabled)
        topK = try container.decode(Int.self, forKey: .topK)
        topPEnabled = try container.decode(Bool.self, forKey: .topPEnabled)
        topP = try container.decode(Double.self, forKey: .topP)
        prefillEnabled = try container.decode(Bool.self, forKey: .prefillEnabled)
        newlineShortcut = try container.decodeIfPresent(
            AppNewlineShortcut.self,
            forKey: .newlineShortcut) ?? .return
        showPromptExamples = try container.decodeIfPresent(
            Bool.self,
            forKey: .showPromptExamples) ?? true
        // A damaged appearance preference must not reach settings-wide recovery,
        // which discards the file and would reset unrelated runtime choices.
        // Foundation can throw a non-DecodingError for a fractional integer.
        if container.contains(.textSize) {
            do {
                textSize = try container.decode(AppTextSize.self, forKey: .textSize)
            } catch {
                FileHandle.standardError.write(Data(
                    "Invalid Mac app setting textSize: unsupported value or type; using 100%.\n".utf8))
                textSize = .standard
            }
        }
        // Additive, like every field around it: absent means the default, so
        // no version bump and no rewrite of a file an older build can still
        // read.
        sidebarVisible = try container.decodeIfPresent(
            Bool.self,
            forKey: .sidebarVisible) ?? true
        inspectorVisible = try container.decodeIfPresent(
            Bool.self,
            forKey: .inspectorVisible) ?? true
        visionResidencyPolicy = try container.decodeIfPresent(
            VisionResidencyPolicy.self,
            forKey: .visionResidencyPolicy) ?? .onDemand
        rdadvisePolicy = try container.decodeIfPresent(
            AppRDAdvicePolicy.self,
            forKey: .rdadvisePolicy) ?? .off
        loadModelOnLaunch = try container.decodeIfPresent(
            Bool.self,
            forKey: .loadModelOnLaunch) ?? false
        backgroundGeneration = try container.decodeIfPresent(
            Bool.self,
            forKey: .backgroundGeneration) ?? true
        earlyExpertReads = try container.decodeIfPresent(
            Int.self,
            forKey: .earlyExpertReads) ?? 1
        expertReadsBypassFileCache = try container.decodeIfPresent(
            Bool.self,
            forKey: .expertReadsBypassFileCache) ?? PreadExpertStreamer.readsBypassFileCacheByDefault
        expertSkipThreshold = try container.decodeIfPresent(
            Double.self,
            forKey: .expertSkipThreshold) ?? AppRuntimeOptions.defaultExpertSkipThreshold
        // Entries this build cannot read or run are dropped, and the rest of
        // the file is kept: a bad entry costs that model its settings, not
        // every setting in the file.
        let entries = (try? container.decodeIfPresent(
            [String: AppModelGenerationSettings].self,
            forKey: .modelSettings)) ?? nil
        // A Qwen4 entry stored with a context this build does not offer
        // (2,048 before 2026-12-18) moves to the default rather than being
        // dropped with the rest of its settings.
        modelSettings = (entries ?? [:]).reduce(into: [:]) { kept, item in
            var entry = item.value
            let profile = AppModelSettingsProfile.forModelKey(item.key)
            if let offered = profile.contextTokenOptions, !offered.contains(entry.contextTokens) {
                entry.contextTokens = AppModelSettingsProfile.qwen4ContextTokens
            }
            if profile.isValid(entry) { kept[item.key] = entry }
        }
        if (try? container.decodeIfPresent(Bool.self, forKey: .qwen4SlotsAreExperts)) != true {
            for (key, entry) in modelSettings where AppModelSettingsProfile.forModelKey(key) == .qwen4 {
                var converted = entry
                converted.expertCacheSlots = AppModelSettingsProfile.qwen4Slots(fromSettingUnits: entry.expertCacheSlots)
                modelSettings[key] = converted
            }
        }
        if (try? container.decodeIfPresent(Bool.self, forKey: .qwen4ExpertSkipIsOwn)) != true {
            for (key, entry) in modelSettings where AppModelSettingsProfile.forModelKey(key) == .qwen4 {
                var own = entry
                own.expertSkipThreshold = 0
                modelSettings[key] = own
            }
        }
    }

    /// The top-level generation fields, as one model's settings.
    var generation: AppModelGenerationSettings {
        get {
            AppModelGenerationSettings(
                contextTokens: contextTokens, expertCacheSlots: expertCacheSlots,
                temperature: temperature, topKEnabled: topKEnabled, topK: topK,
                topPEnabled: topPEnabled, topP: topP,
                earlyExpertReads: earlyExpertReads,
                expertReadsBypassFileCache: expertReadsBypassFileCache,
                expertSkipThreshold: expertSkipThreshold)
        }
        set {
            contextTokens = newValue.contextTokens
            expertCacheSlots = newValue.expertCacheSlots
            temperature = newValue.temperature
            topKEnabled = newValue.topKEnabled
            topK = newValue.topK
            topPEnabled = newValue.topPEnabled
            topP = newValue.topP
            earlyExpertReads = newValue.earlyExpertReads
            expertReadsBypassFileCache = newValue.expertReadsBypassFileCache
            expertSkipThreshold = newValue.expertSkipThreshold
        }
    }

    /// The settings `key`'s model runs with: its own entry, or where a model
    /// without one starts.
    func generation(forModelKey key: String,
                    physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory)
        -> AppModelGenerationSettings {
        if let own = modelSettings[key] { return own }
        let profile = AppModelSettingsProfile.forModelKey(key)
        return profile == .gemma ? generation : profile.defaults(physicalMemoryBytes: physicalMemoryBytes)
    }

    /// Stores `key`'s settings. A Gemma-architecture model's also become the
    /// top-level fields, which older builds and models without an entry read.
    mutating func setGeneration(_ settings: AppModelGenerationSettings, forModelKey key: String) {
        modelSettings[key] = settings
        if AppModelSettingsProfile.forModelKey(key) == .gemma { generation = settings }
    }

    /// Puts the settings that change speed, memory or the replies back to a
    /// fresh install's: context, expert slots, early reads, the file-cache
    /// bypass, skipping and sampling. Display and behaviour preferences (text
    /// size, the Return key, Picture in Picture, the welcome examples, loading
    /// on launch, the window layout) stay, since their effect is visible.
    /// The same fields as `AppModel.resetSettingsToDefaults`, which a test holds.
    mutating func resetSpeedAndGeneration() {
        let defaults = MacAppSettings()
        contextTokens = defaults.contextTokens
        expertCacheSlots = defaults.expertCacheSlots
        temperature = defaults.temperature
        topKEnabled = defaults.topKEnabled
        topK = defaults.topK
        topPEnabled = defaults.topPEnabled
        topP = defaults.topP
        earlyExpertReads = defaults.earlyExpertReads
        expertReadsBypassFileCache = defaults.expertReadsBypassFileCache
        expertSkipThreshold = defaults.expertSkipThreshold
        // Every model's own settings go too: each is back on its defaults.
        modelSettings = [:]
    }

    func isValid() -> Bool {
        AppContextLengthOption.allCases.contains { $0.tokens == contextTokens }
            && AppRuntimeOptions.allowedSlotCounts.contains(expertCacheSlots)
            && AppRuntimeOptions.allowedEarlyExpertReads.contains(earlyExpertReads)
            && AppRuntimeOptions.allowedExpertSkipThresholds.contains(expertSkipThreshold)
            && temperature.isFinite && (0...2).contains(temperature)
            && (1...256).contains(topK)
            && topP.isFinite && (0.01...1).contains(topP)
    }
}

/// Just enough of the file to route on, so a newer build's schema cannot throw
/// before its version has been read.
private struct VersionStamp: Decodable {
    let version: Int
}

enum MacAppSettingsFileStore {
    static func fileURL(forModelDirectory modelDirectory: URL) -> URL {
        modelDirectory.standardizedFileURL
            .deletingLastPathComponent()
            .appendingPathComponent(MacAppSettings.fileName, isDirectory: false)
    }

    static func loadOrCreate(forModelDirectory modelDirectory: URL,
                             fileManager: FileManager = .default,
                             appBuild: String? = MacAppSettings.currentAppBuild) -> MacAppSettings {
        let fileURL = fileURL(forModelDirectory: modelDirectory)
        if fileManager.fileExists(atPath: fileURL.path) {
            do {
                let data = try Data(contentsOf: fileURL)
                // The version is read on its own, before the full decode, because
                // nine keys decode with a hard `decode` and a newer build is
                // entitled to have moved any of them. Decoding first threw on
                // exactly the files this branch exists to protect, and the throw
                // reached the `catch` below, which deletes the file - so an older
                // build silently replaced a newer one's settings with its own
                // defaults. A version gate that cannot survive a schema change
                // gates nothing.
                let stamp = try JSONDecoder().decode(VersionStamp.self, from: data)
                // This build does not know what a later version means, so it runs
                // on defaults and leaves the file exactly as its owner wrote it.
                guard stamp.version <= MacAppSettings.currentVersion else {
                    return MacAppSettings()
                }
                var settings = try JSONDecoder().decode(MacAppSettings.self, from: data)
                let needsMigration = settings.version < MacAppSettings.currentVersion
                if needsMigration {
                    // Version only: every existing value is still a deliberate
                    // choice, and rewriting one here would silently discard it.
                    settings.version = MacAppSettings.currentVersion
                }
                // Unlike the version above, this does rewrite values: on iOS,
                // a file another build last opened gets its speed and
                // generation settings reset (`lastAppBuild`).
                let isNewBuild = appBuild != nil && settings.lastAppBuild != appBuild
                if isNewBuild {
                    settings.resetSpeedAndGeneration()
                    settings.lastAppBuild = appBuild
                }
                guard settings.isValid() else { throw InvalidSettings() }
                if needsMigration || isNewBuild {
                    try? save(settings, forModelDirectory: modelDirectory,
                              fileManager: fileManager)
                }
                return settings
            } catch {
                try? fileManager.removeItem(at: fileURL)
            }
        }

        var settings = MacAppSettings()
        settings.lastAppBuild = appBuild
        try? save(settings, forModelDirectory: modelDirectory, fileManager: fileManager)
        return settings
    }

    static func save(_ settings: MacAppSettings,
                     forModelDirectory modelDirectory: URL,
                     fileManager: FileManager = .default) throws {
        guard settings.isValid() else { throw InvalidSettings() }
        let fileURL = fileURL(forModelDirectory: modelDirectory)
        try fileManager.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var data = try encoder.encode(settings)
        data.append(0x0A)
        try data.write(to: fileURL, options: .atomic)
    }

    private struct InvalidSettings: Error {}
}
