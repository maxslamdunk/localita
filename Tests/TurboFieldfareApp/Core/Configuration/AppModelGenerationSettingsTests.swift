import Foundation
import Testing
@testable import TurboFieldfareAppCore

@Suite struct AppModelGenerationSettingsTests {
    private let eightGB: UInt64 = 8 * 1_073_741_824
    private let twelveGB: UInt64 = 12 * 1_073_741_824

    // MARK: - Profiles

    @Test func qwen4StartsOnItsOwnSamplingAndFixedContext() {
        let defaults = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        #expect(defaults.contextTokens == 8_192)
        #expect(defaults.temperature == 0.7)
        #expect(defaults.topKEnabled && defaults.topK == 20)
        #expect(defaults.topPEnabled && defaults.topP == 0.80)
        #expect(defaults.expertCacheSlots == 25, "i-quant experts per layer")
        #expect(AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: twelveGB).expertCacheSlots == 38)
        #expect(defaults.expertSkipThreshold == 0, "Qwen4's skipping is opt-in: it changes the output")
    }

    @Test func gemmaDefaultsAreTheSettingsFilesDefaults() {
        #expect(AppModelSettingsProfile.gemma.defaults(physicalMemoryBytes: eightGB)
                == MacAppSettings().generation)
    }

    @Test func eachModelOffersASlotRange() {
        #expect(AppModelSettingsProfile.gemma.slotRange(physicalMemoryBytes: eightGB)
                == .init(minimum: 16, standard: 24, safeMaximum: 24, maximum: 32))
        #expect(AppModelSettingsProfile.gemma.slotRange(physicalMemoryBytes: twelveGB)
                == .init(minimum: 16, standard: 32, safeMaximum: 32, maximum: 48))
        for memory in [eightGB, twelveGB] {
            let range = AppModelSettingsProfile.gemma.slotRange(physicalMemoryBytes: memory)
            #expect(range.clamped(64) == range.maximum && range.clamped(8) == 16 && range.clamped(28) == 28)
            #expect(AppRuntimeOptions.gemmaSlotBounds.contains(range.maximum))
        }
        // The app's own default on a 12 GB iPhone is the range's.
        #expect(AppRuntimeOptions.defaultExpertCacheSlots(physicalMemoryBytes: twelveGB, onIOS: true) == 32)
        #expect(AppModelSettingsProfile.qwen4.slotRange(physicalMemoryBytes: eightGB)
                == AppModelSettingsProfile.qwen4SlotRange(physicalMemoryBytes: eightGB))
        #expect(AppModelSettingsProfile.gemma.bytesPerSlot == 100_761_600)
        let small = AppModelSettingsProfile.qwen4SlotRange(physicalMemoryBytes: eightGB)
        #expect(small == .init(minimum: 16, standard: 25, safeMaximum: 25, maximum: 48))
        let large = AppModelSettingsProfile.qwen4SlotRange(physicalMemoryBytes: twelveGB)
        #expect(large == .init(minimum: 16, standard: 38, safeMaximum: 38, maximum: 64))
    }

    /// Gemma warns above 24 slots below 12 GB and above 32 on 12 GB phones.
    @Test func gemmaWarnsAboveTheSafeRange() throws {
        let warn = AppModelSettingsProfile.gemmaSlotWarning
        #expect(warn(24, eightGB) == nil && warn(16, eightGB) == nil && warn(32, twelveGB) == nil)
        let small = try #require(warn(25, eightGB))
        #expect(small.contains("Above 24") && small.contains("photo picker"))
        let large = try #require(warn(33, twelveGB))
        #expect(large.contains("Above 32") && !large.contains("photo picker"))
        for text in [small, large] {
            #expect(!text.contains("tok/s") && !text.lowercased().contains("faster"))
        }
        #expect(AppModelSettingsProfile.gemma.memoryWarning(slots: 25, contextTokens: 8_192,
                                                            physicalMemoryBytes: eightGB) == small)
        #expect(AppModelSettingsProfile.qwen4.memoryWarning(slots: 25, contextTokens: 16_384,
                                                            physicalMemoryBytes: eightGB)
                == AppModelSettingsProfile.qwen4MemoryWarning(slots: 25, contextTokens: 16_384,
                                                              physicalMemoryBytes: eightGB))
    }

    /// Above the range shown to hold, a plain warning; none at or below it.
    @Test func qwen4WarnsAboveTheSafeRange() throws {
        #expect(AppModelSettingsProfile.qwen4SlotWarning(slots: 25, physicalMemoryBytes: eightGB) == nil)
        #expect(AppModelSettingsProfile.qwen4SlotWarning(slots: 16, physicalMemoryBytes: eightGB) == nil)
        let warning = try #require(AppModelSettingsProfile.qwen4SlotWarning(slots: 26, physicalMemoryBytes: eightGB))
        #expect(warning.contains("37") && warning.contains("restarted"))
        #expect(!warning.contains("tok/s") && !warning.lowercased().contains("faster"))
        #expect(AppModelSettingsProfile.qwen4SlotWarning(slots: 38, physicalMemoryBytes: twelveGB) == nil)
        #expect(AppModelSettingsProfile.qwen4SlotWarning(slots: 39, physicalMemoryBytes: twelveGB) != nil)
    }

    /// One warning, by total memory: slots plus context against the safe
    /// slot count at 8K (25 on 8 GB phones, 38 on 12 GB).
    @Test func qwen4WarnsWhenSlotsAndContextTogetherPassTheTestedMemory() throws {
        let warn = AppModelSettingsProfile.qwen4MemoryWarning
        #expect(warn(25, 8_192, eightGB) == nil)
        #expect(warn(16, 16_384, eightGB) == nil)
        #expect(warn(20, 16_384, eightGB) == nil, "16K adds about 4.4 slots")
        let sixteen = try #require(warn(25, 16_384, eightGB))
        #expect(sixteen.contains("25 slots with a 16K context") && sixteen.contains("0.2 GB"))
        #expect(sixteen.contains("20 slots or fewer"))
        let thirtyTwo = try #require(warn(16, 32_768, eightGB), "32K always passes 25 slots at 8K")
        #expect(!thirtyTwo.contains("or fewer"), "no slot count in range fits 32K")
        #expect(warn(26, 8_192, eightGB) == AppModelSettingsProfile.qwen4SlotWarning(slots: 26,
                                                                                    physicalMemoryBytes: eightGB))
        #expect(warn(38, 8_192, twelveGB) == nil)
        #expect(warn(24, 32_768, twelveGB) == nil)
        let large = try #require(warn(38, 32_768, twelveGB))
        #expect(large.contains("this iPhone's default") && large.contains("24 slots or fewer"))
        // Below 8K, the same rule: 27 slots at 4K stay under 25 at 8K, 30 do not.
        #expect(warn(27, 4_096, eightGB) == nil)
        let small = try #require(warn(30, 4_096, eightGB))
        #expect(small.contains("30 slots with a 4K context") && small.contains("27 slots or fewer"))
        let between = try #require(warn(25, 12_800, eightGB))
        #expect(between.contains("12.5K context"))
        for text in [sixteen, thirtyTwo, large, small] {
            #expect(!text.contains("tok/s") && !text.lowercased().contains("faster"))
        }
        #expect(AppModelSettingsProfile.qwen4SettingBytes(slots: 25, contextTokens: 8_192)
            == 25 * 47_628_288 + 8_192 * 25_344)
    }

    /// Qwen4 entries take any slot count in its bounds; Gemma's any in the runtime's.
    @Test func qwen4TakesAnySlotCountInItsBounds() {
        var qwen4 = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        for slots in [8, 25, 33, 256] {
            qwen4.expertCacheSlots = slots
            #expect(AppModelSettingsProfile.qwen4.isValid(qwen4), "\(slots)")
        }
        for slots in [7, 257] {
            qwen4.expertCacheSlots = slots
            #expect(!AppModelSettingsProfile.qwen4.isValid(qwen4), "\(slots)")
        }
        var gemma = MacAppSettings().generation
        for slots in [8, 25, 40, 64] {
            gemma.expertCacheSlots = slots
            #expect(AppModelSettingsProfile.gemma.isValid(gemma), "Gemma at \(slots)")
        }
        for slots in [7, 65] {
            gemma.expertCacheSlots = slots
            #expect(!AppModelSettingsProfile.gemma.isValid(gemma), "Gemma at \(slots)")
        }
    }

    @Test func requestValidationTakesQwen4SlotsOnlyWhenAsked() throws {
        try AppRuntimeOptions(expertCacheSlots: 25).validate()
        let options = AppRuntimeOptions(expertCacheSlots: 65)
        #expect(throws: AppInferenceError.self) { try options.validate() }
        try options.validate(qwen4ExpertSlots: true)
        #expect(throws: AppInferenceError.self) {
            try AppRuntimeOptions(expertCacheSlots: 300).validate(qwen4ExpertSlots: true)
        }
    }

    @Test func profileFollowsTheModelKey() {
        #expect(AppModelSettingsProfile.forModelKey(AppModelInstallDescriptor.qwen4Key) == .qwen4)
        #expect(AppModelSettingsProfile.forModelKey(AppModelInstallDescriptor.default.key) == .gemma)
        #expect(AppModelSettingsProfile.forModelKey(AppModelInstallDescriptor.supergemma4.key) == .gemma)
        #expect(!AppModelSettingsProfile.qwen4.offersRuntimeControls)
        #expect(AppModelSettingsProfile.gemma.offersRuntimeControls)
    }

    /// Qwen4 runs any context from 2K to 32K; Gemma only its listed options.
    @Test func eachProfileRefusesAContextItDoesNotRun() {
        let qwen4 = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        #expect(AppModelSettingsProfile.qwen4.isValid(qwen4))
        for taken in [2_048, 4_096, 8_192, 12_800, 16_384, 20_000, 32_768] {
            var entry = qwen4
            entry.contextTokens = taken
            #expect(AppModelSettingsProfile.qwen4.isValid(entry), "Qwen4 at \(taken)")
        }
        #expect(AppModelSettingsProfile.qwen4.contextTokenRange == 2_048...32_768)
        #expect(AppModelSettingsProfile.gemma.contextTokenRange == nil)
        #expect(AppModelSettingsProfile.qwen4ContextStep == 1_024)
        for other in [1_024, 2_047, 32_769, 65_536] {
            var entry = qwen4
            entry.contextTokens = other
            #expect(!AppModelSettingsProfile.qwen4.isValid(entry), "Qwen4 at \(other)")
        }
        var oldQwen4 = qwen4
        oldQwen4.contextTokens = 12_800
        #expect(!AppModelSettingsProfile.gemma.isValid(oldQwen4), "12,800 is not a Gemma option")
        var gemmaSlots = qwen4
        gemmaSlots.expertCacheSlots = 16
        #expect(AppModelSettingsProfile.gemma.isValid(gemmaSlots), "8,192 is a Gemma option")
    }

    // MARK: - The settings file

    @Test func aModelWithoutAnEntryStartsWhereItsProfileSays() {
        var file = MacAppSettings()
        file.temperature = 0.35
        #expect(file.generation(forModelKey: "gemma4", physicalMemoryBytes: eightGB).temperature == 0.35)
        #expect(file.generation(forModelKey: "qwen4", physicalMemoryBytes: eightGB)
                == AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB))
    }

    @Test func onlyAGemmaModelsSettingsBecomeTheTopLevelFields() {
        var file = MacAppSettings()
        var qwen4 = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        qwen4.temperature = 1.1
        file.setGeneration(qwen4, forModelKey: "qwen4")
        #expect(file.temperature == MacAppSettings().temperature)
        #expect(file.modelSettings["qwen4"] == qwen4)

        var gemma = file.generation
        gemma.temperature = 0.5
        file.setGeneration(gemma, forModelKey: "gemma4")
        #expect(file.temperature == 0.5)
        #expect(file.modelSettings["gemma4"] == gemma)
    }

    @Test func entriesRoundTripAndAFileWithoutThemHasNone() throws {
        var file = MacAppSettings()
        file.setGeneration(AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB),
                           forModelKey: "qwen4")
        let decoded = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(file))
        #expect(decoded == file)

        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(MacAppSettings())) as! [String: Any]
        json.removeValue(forKey: "modelSettings")
        let older = try JSONDecoder().decode(MacAppSettings.self,
                                             from: JSONSerialization.data(withJSONObject: json))
        #expect(older.modelSettings.isEmpty)
    }

    @Test func anEntryItsModelCannotRunIsDroppedAndTheRestKept() throws {
        var file = MacAppSettings()
        file.temperature = 0.45
        var bad = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        bad.topK = 0
        let good = file.generation
        file.modelSettings = ["qwen4": bad, "gemma4": good]
        let decoded = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(file))
        #expect(decoded.modelSettings == ["gemma4": good])
        #expect(decoded.temperature == 0.45)
    }

    /// An entry with a context this build does not take loads at the default
    /// 8,192 with its other settings kept, rather than being dropped. One in
    /// the range keeps it.
    @Test func aQwen4EntryOutsideTheContextRangeMovesTo8192() throws {
        var older = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        older.contextTokens = 65_536
        older.temperature = 0.9
        older.topK = 40
        var file = MacAppSettings()
        file.modelSettings = ["qwen4": older]
        let decoded = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(file))
        var expected = older
        expected.contextTokens = 8_192
        #expect(decoded.modelSettings["qwen4"] == expected)
        #expect(AppModelSettingsProfile.qwen4.largestContextTokens == 32_768)

        var picked = older
        picked.contextTokens = 32_768
        file.modelSettings = ["qwen4": picked]
        let kept = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(file))
        #expect(kept.modelSettings["qwen4"] == picked)
    }

    /// Before 2026-12-14 Qwen4's entry held Gemma's skip default without
    /// reading it. A file from then loads Qwen4 with skipping off; one written
    /// since keeps the threshold the user picked.
    @Test func aQwen4SkipThresholdFromBeforeItWasReadLoadsOff() throws {
        var qwen4 = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        qwen4.expertSkipThreshold = 0.10
        var gemma = MacAppSettings().generation
        gemma.expertSkipThreshold = 0.08
        var file = MacAppSettings()
        file.modelSettings = ["qwen4": qwen4, "gemma4": gemma]

        let kept = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(file))
        #expect(kept.modelSettings["qwen4"]?.expertSkipThreshold == 0.10)

        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(file)) as! [String: Any]
        #expect(json["qwen4ExpertSkipIsOwn"] as? Bool == true)
        json.removeValue(forKey: "qwen4ExpertSkipIsOwn")
        let older = try JSONDecoder().decode(MacAppSettings.self,
                                             from: JSONSerialization.data(withJSONObject: json))
        #expect(older.modelSettings["qwen4"]?.expertSkipThreshold == 0)
        #expect(older.modelSettings["qwen4"]?.temperature == qwen4.temperature)
        #expect(older.modelSettings["gemma4"] == gemma)
    }

    /// Before 2026-12-20 Qwen4's slots counted memory in units of the former
    /// affine expert: 16 held 25 experts, 24 held 38. A file from then is
    /// converted once; one written since keeps the count as it is.
    @Test func qwen4SlotsFromBeforeTheyCountedExpertsAreConverted() throws {
        var qwen4 = AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB)
        qwen4.expertCacheSlots = 16
        let gemma = MacAppSettings().generation
        var file = MacAppSettings()
        file.modelSettings = ["qwen4": qwen4, "gemma4": gemma]

        let kept = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(file))
        #expect(kept.modelSettings["qwen4"]?.expertCacheSlots == 16, "written since: already experts")

        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(file)) as! [String: Any]
        #expect(json["qwen4SlotsAreExperts"] as? Bool == true)
        json.removeValue(forKey: "qwen4SlotsAreExperts")
        let older = try JSONDecoder().decode(MacAppSettings.self,
                                             from: JSONSerialization.data(withJSONObject: json))
        #expect(older.modelSettings["qwen4"]?.expertCacheSlots == 25)
        #expect(older.modelSettings["gemma4"] == gemma)
        let again = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(older))
        #expect(again.modelSettings["qwen4"]?.expertCacheSlots == 25, "converted once only")

        #expect(AppModelSettingsProfile.qwen4Slots(fromSettingUnits: 16) == 25)
        #expect(AppModelSettingsProfile.qwen4Slots(fromSettingUnits: 24) == 38)
        #expect(AppModelSettingsProfile.qwen4Slots(fromSettingUnits: 8) == 12)
    }

    @Test func aNewBuildPutsEveryModelBackOnItsDefaults() {
        var file = MacAppSettings()
        file.setGeneration(AppModelSettingsProfile.qwen4.defaults(physicalMemoryBytes: eightGB),
                           forModelKey: "qwen4")
        file.resetSpeedAndGeneration()
        #expect(file.modelSettings.isEmpty)
    }

    // MARK: - The app

    @MainActor
    /// The app's own request check takes Qwen4's slot counts on Qwen4 (25 is
    /// none of Gemma's former counts) and its 32K context, and still refuses
    /// 65 on Gemma, past the runtime's bounds.
    @Test func aQwen4RequestTakesItsOwnSlotsAndContext() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemma = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let qwen4 = root.appendingPathComponent("qwen4.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: qwen4, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: gemma, withIntermediateDirectories: true)
        let model = AppModel(modelDirectory: gemma, settingsPersistenceEnabled: false)
        model.selectModel(.qwen4, at: qwen4)
        model.updateGenerationSettings(forModelKey: "qwen4") {
            $0.expertCacheSlots = 25
            $0.contextTokens = 32_768
        }
        #expect(model.runtimeOptions.expertCacheSlots == 25)
        #expect(model.maxContextTokens == 32_768)
        model.promptText = "go"
        let request = try model.makeRequest()
        #expect(request.runtimeOptions.expertCacheSlots == 25)
        #expect(request.maxContextTokens == 32_768)

        model.selectModel(.default, at: gemma)
        #expect(model.settingsModelKey == "gemma4")
        model.runtimeOptions.expertCacheSlots = 65
        model.promptText = "go"
        #expect(throws: AppInferenceError.self) { try model.makeRequest() }
        model.runtimeOptions.expertCacheSlots = 28
        #expect(try model.makeRequest().runtimeOptions.expertCacheSlots == 28,
                "Gemma takes any count in the runtime's bounds")
    }

    @MainActor
    @Test func switchingModelsSwitchesSettingsAndBack() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemma = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let qwen4 = root.appendingPathComponent("qwen4.gturbo", isDirectory: true)
        let model = AppModel(modelDirectory: gemma, settingsPersistenceEnabled: true)
        #expect(model.settingsModelKey == "gemma4")
        model.updateGenerationSettings(forModelKey: "gemma4") { $0.temperature = 0.3 }
        #expect(model.temperature == 0.3)

        model.selectModel(.qwen4, at: qwen4)
        #expect(model.settingsModelKey == "qwen4")
        #expect(model.temperature == 0.7)
        #expect(model.topK == 20)
        #expect(model.maxContextTokens == 8_192)

        model.updateGenerationSettings(forModelKey: "qwen4") { $0.temperature = 0.9 }
        let saved = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: qwen4, appBuild: nil)
        #expect(saved.modelSettings["qwen4"]?.temperature == 0.9)
        #expect(saved.modelSettings["gemma4"]?.temperature == 0.3)
        #expect(saved.temperature == 0.3, "Qwen4's settings reached the shared Gemma fields")

        model.selectModel(.default, at: gemma)
        #expect(model.settingsModelKey == "gemma4")
        #expect(model.temperature == 0.3)
        #expect(model.maxContextTokens == MacAppSettings().contextTokens)
        #expect(model.generationSettings(forModelKey: "qwen4").temperature == 0.9)
    }

    @MainActor
    @Test func anotherModelsSettingsChangeWithoutTouchingTheLiveOnes() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gemma = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let model = AppModel(modelDirectory: gemma, settingsPersistenceEnabled: true)
        let live = model.generationSettings(forModelKey: "gemma4")

        model.updateGenerationSettings(forModelKey: "qwen4") { $0.topK = 40 }
        #expect(model.generationSettings(forModelKey: "qwen4").topK == 40)
        #expect(model.generationSettings(forModelKey: "gemma4") == live)
        let saved = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: gemma, appBuild: nil)
        #expect(saved.modelSettings["qwen4"]?.topK == 40)

        model.resetSettingsToDefaults(forModelKey: "qwen4")
        #expect(model.generationSettings(forModelKey: "qwen4").topK == 20)
        #expect(model.generationSettings(forModelKey: "gemma4") == live)
    }

    @MainActor
    @Test func aChangeTheModelCannotRunIsIgnored() throws {
        let model = AppModel(modelDirectory: FileManager.default.temporaryDirectory
            .appendingPathComponent("gemma4-\(UUID().uuidString).gturbo", isDirectory: true))
        let before = model.generationSettings(forModelKey: "qwen4")
        model.updateGenerationSettings(forModelKey: "qwen4") { $0.contextTokens = 1_024 }
        #expect(model.generationSettings(forModelKey: "qwen4") == before)
    }

    private func makeTemporaryRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("AppModelGenerationSettingsTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }
}
