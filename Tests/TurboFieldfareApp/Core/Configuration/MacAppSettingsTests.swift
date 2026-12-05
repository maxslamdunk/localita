import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

@Suite struct MacAppSettingsTests {
    /// The slot default tracks the platform constant rather than a literal.
    ///
    /// It was `16` in two places — the stored property and the memberwise
    /// default — and `AppModel.init` feeds it straight into `runtimeOptions`,
    /// so on iOS it silently overrode `productionExpertCacheSlots` and held the
    /// phone at 16 while the constant claimed 32. Measured on the iPhone 17
    /// that is roughly half the throughput. Exactly the drift `HarnessSettings`
    /// was fixed for, reaching the app by a second route, and this is the
    /// assertion that would have caught it.
    ///
    /// ⚠️ The `#if os(iOS)` branch does **not** execute today: `swift test` is
    /// macOS-only and the on-device bundle in `iOS/` does not link
    /// `TurboFieldfareAppCore`. The constant-tracking expectation above it is
    /// what actually guards this on either platform.
    @Test func slotDefaultTracksThePlatformConstant() {
        #expect(MacAppSettings().expertCacheSlots
            == AppRuntimeOptions.defaultExpertCacheSlots(
                physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory))
        #if !os(iOS)
        #expect(MacAppSettings().expertCacheSlots == 16)
        #endif
    }

    /// Every setting away from its default: the speed and generation ones
    /// a new build resets, and the preferences it keeps.
    private static func changed(lastAppBuild: String?) -> MacAppSettings {
        MacAppSettings(lastAppBuild: lastAppBuild,
                       contextTokens: AppContextLengthOption.fourK.tokens,
                       expertCacheSlots: 24,
                       temperature: 0.9, topKEnabled: false, topK: 32,
                       topPEnabled: false, topP: 0.8,
                       newlineShortcut: .shiftReturn, showPromptExamples: false,
                       textSize: .larger, sidebarVisible: false, inspectorVisible: false,
                       loadModelOnLaunch: true, backgroundGeneration: false,
                       earlyExpertReads: 2,
                       expertReadsBypassFileCache: !PreadExpertStreamer.readsBypassFileCacheByDefault,
                       expertSkipThreshold: 0.08)
    }

    private func modelDirectory(in root: URL) -> URL {
        root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
    }

    private func expectSpeedAndGenerationAreDefaults(_ s: MacAppSettings) {
        let d = MacAppSettings()
        #expect(s.contextTokens == d.contextTokens)
        #expect(s.expertCacheSlots == d.expertCacheSlots)
        #expect(s.temperature == d.temperature)
        #expect(s.topKEnabled == d.topKEnabled)
        #expect(s.topK == d.topK)
        #expect(s.topPEnabled == d.topPEnabled)
        #expect(s.topP == d.topP)
        #expect(s.earlyExpertReads == d.earlyExpertReads)
        #expect(s.expertReadsBypassFileCache == d.expertReadsBypassFileCache)
        #expect(s.expertSkipThreshold == d.expertSkipThreshold)
    }

    private func expectPreferencesKept(_ s: MacAppSettings) {
        let c = Self.changed(lastAppBuild: nil)
        #expect(s.newlineShortcut == c.newlineShortcut)
        #expect(s.showPromptExamples == c.showPromptExamples)
        #expect(s.textSize == c.textSize)
        #expect(s.sidebarVisible == c.sidebarVisible)
        #expect(s.inspectorVisible == c.inspectorVisible)
        #expect(s.loadModelOnLaunch == c.loadModelOnLaunch)
        #expect(s.backgroundGeneration == c.backgroundGeneration)
    }

    /// The TestFlight rule: a file another build last opened gets speed and
    /// generation back to the defaults, keeps the preferences, records the
    /// new build and is saved, so the reset happens once.
    @Test func aNewBuildResetsSpeedAndGenerationOnce() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = modelDirectory(in: root)
        try MacAppSettingsFileStore.save(Self.changed(lastAppBuild: "7"), forModelDirectory: model)

        let loaded = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model, appBuild: "8")
        expectSpeedAndGenerationAreDefaults(loaded)
        expectPreferencesKept(loaded)
        #expect(loaded.lastAppBuild == "8")
        let saved = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: MacAppSettingsFileStore.fileURL(forModelDirectory: model)))
        #expect(saved == loaded)

        // A choice made on build 8 lasts while build 8 runs.
        var chosen = saved
        chosen.expertSkipThreshold = 0
        try MacAppSettingsFileStore.save(chosen, forModelDirectory: model)
        #expect(MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model, appBuild: "8")
            == chosen)
    }

    /// A file written before the build was recorded (build 7 and earlier).
    @Test func aFileWithoutABuildIsReset() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = modelDirectory(in: root)
        let url = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        var json = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(Self.changed(lastAppBuild: "7"))) as! [String: Any]
        json.removeValue(forKey: "lastAppBuild")
        // What build 7 wrote: its one-time revision key, unknown to this build.
        json["defaultsRevision"] = 1
        try JSONSerialization.data(withJSONObject: json).write(to: url)

        let loaded = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model, appBuild: "8")
        expectSpeedAndGenerationAreDefaults(loaded)
        expectPreferencesKept(loaded)
        #expect(loaded.lastAppBuild == "8")
    }

    @Test func theSameBuildKeepsEverything() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = modelDirectory(in: root)
        let file = Self.changed(lastAppBuild: "8")
        try MacAppSettingsFileStore.save(file, forModelDirectory: model)
        #expect(MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model, appBuild: "8") == file)
    }

    /// The Mac has no build to compare (`currentAppBuild` is nil) and never resets.
    @Test func theMacNeverResets() throws {
        #if !os(iOS)
        #expect(MacAppSettings.currentAppBuild == nil)
        #endif
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = modelDirectory(in: root)
        let file = Self.changed(lastAppBuild: "7")
        try MacAppSettingsFileStore.save(file, forModelDirectory: model)
        #expect(MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model, appBuild: nil) == file)
    }

    /// A fresh install records its build, so its first update is the first reset.
    @Test func aNewFileRecordsTheBuild() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = modelDirectory(in: root)
        let created = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model, appBuild: "8")
        #expect(created.lastAppBuild == "8")
        let saved = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: MacAppSettingsFileStore.fileURL(forModelDirectory: model)))
        #expect(saved.lastAppBuild == "8")
    }

    /// The Reset to Defaults button and a new build reset the same fields.
    /// The button resets the model the app is on, whose entry it rewrites;
    /// a new build drops every model's entry. Either way the model runs with
    /// the same values.
    @Test @MainActor func theResetButtonAndANewBuildAgree() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = modelDirectory(in: root)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        let file = Self.changed(lastAppBuild: nil)
        try MacAppSettingsFileStore.save(file, forModelDirectory: model)

        let app = AppModel(modelDirectory: model, settingsPersistenceEnabled: true)
        app.resetSettingsToDefaults()
        let byButton = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: MacAppSettingsFileStore.fileURL(forModelDirectory: model)))
        var byBuild = file
        byBuild.resetSpeedAndGeneration()
        #expect(byButton.modelSettings == [app.settingsModelKey: byBuild.generation])
        var byButtonFields = byButton
        byButtonFields.modelSettings = [:]
        #expect(byButtonFields == byBuild)
    }

    @Test func settingsFileLivesBesideModelDirectory() {
        let model = URL(fileURLWithPath: "/tmp/TurboFieldfare/gemma4.gturbo",
                        isDirectory: true)
        #expect(MacAppSettingsFileStore.fileURL(forModelDirectory: model).path
            == "/tmp/TurboFieldfare/mac-app-settings.json")
    }

    @Test func missingFileCreatesReadableDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)

        #expect(settings == MacAppSettings())
        #expect(FileManager.default.fileExists(atPath: fileURL.path))
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: fileURL))
        #expect(decoded == MacAppSettings())
    }

    @Test func malformedFileIsReplacedWithDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        try Data("not json".utf8).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: Data(contentsOf: fileURL))
        #expect(decoded == MacAppSettings())
    }

    @Test func invalidValuesAreReplacedWithDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let invalid = MacAppSettings(contextTokens: 123)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        try JSONEncoder().encode(invalid).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
    }

    @Test func legacySettingsDefaultToReturnWithoutLosingValues() throws {
        let data = Data("""
        {
          "version": 1,
          "contextTokens": 8192,
          "expertCacheSlots": 24,
          "temperature": 0.4,
          "topKEnabled": false,
          "topK": 32,
          "topPEnabled": false,
          "topP": 0.8,
          "prefillEnabled": false
        }
        """.utf8)

        let settings = try JSONDecoder().decode(MacAppSettings.self, from: data)

        #expect(settings.contextTokens == 8_192)
        #expect(settings.expertCacheSlots == 24)
        #expect(settings.temperature == 0.4)
        #expect(!settings.topKEnabled)
        #expect(settings.topK == 32)
        #expect(!settings.topPEnabled)
        #expect(settings.topP == 0.8)
        #expect(!settings.prefillEnabled)
        #expect(settings.newlineShortcut == .return)
        #expect(settings.showPromptExamples)
        #expect(settings.visionResidencyPolicy == .onDemand)
        #expect(settings.backgroundGeneration)
    }

    /// Additive, like every field around it: a settings file written before the
    /// sidebar existed decodes with the list shown, and a hidden one survives a
    /// round trip. Neither costs a version bump.
    @Test func aSettingsFileWithoutSidebarVisibleDecodesToShown() throws {
        let json = """
        {"version":2,"contextTokens":8192,"expertCacheSlots":16,\
        "temperature":0.2,"topKEnabled":true,"topK":64,"topPEnabled":true,\
        "topP":0.95,"prefillEnabled":true}
        """
        let settings = try JSONDecoder().decode(
            MacAppSettings.self, from: Data(json.utf8))
        #expect(settings.sidebarVisible)
        #expect(settings.version == 2)
    }

    /// A file from before the expert-read settings decodes to the defaults,
    /// and chosen values survive a round trip.
    @Test func expertReadSettingsAreAdditive() throws {
        let json = """
        {"version":3,"contextTokens":8192,"expertCacheSlots":16,\
        "temperature":0.2,"topKEnabled":true,"topK":64,"topPEnabled":true,\
        "topP":0.95,"prefillEnabled":true}
        """
        let old = try JSONDecoder().decode(MacAppSettings.self, from: Data(json.utf8))
        #expect(old.earlyExpertReads == 1)
        #expect(old.expertReadsBypassFileCache == PreadExpertStreamer.readsBypassFileCacheByDefault)
        #expect(old.expertSkipThreshold == AppRuntimeOptions.defaultExpertSkipThreshold)

        let chosen = MacAppSettings(earlyExpertReads: 2, expertReadsBypassFileCache: false,
                                    expertSkipThreshold: 0.10)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self, from: JSONEncoder().encode(chosen))
        #expect(decoded.earlyExpertReads == 2)
        #expect(!decoded.expertReadsBypassFileCache)
        #expect(decoded.expertSkipThreshold == 0.10)
        #expect(decoded.isValid())
        #expect(!MacAppSettings(earlyExpertReads: 5).isValid())
        #expect(!MacAppSettings(expertSkipThreshold: 0.05).isValid())
    }

    @Test(arguments: [true, false])
    func sidebarVisibleRoundTrips(_ visible: Bool) throws {
        let initial = MacAppSettings(sidebarVisible: visible)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self, from: try JSONEncoder().encode(initial))
        #expect(decoded.sidebarVisible == visible)
        #expect(decoded.version == MacAppSettings.currentVersion)
    }

    @Test(arguments: ["null", "42", "\"invalid\"", "\"00000000-0000-0000-0000-000000000001\""])
    func obsoleteSelectionIsIgnoredWithoutResettingPreferences(_ selection: String) throws {
        let initial = MacAppSettings(contextTokens: 4_096, textSize: .largest, sidebarVisible: false)
        var json = try #require(JSONSerialization.jsonObject(
            with: JSONEncoder().encode(initial)) as? [String: Any])
        json["selectedConversationID"] = try JSONSerialization.jsonObject(
            with: Data(selection.utf8), options: .fragmentsAllowed)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self, from: JSONSerialization.data(withJSONObject: json))
        #expect(decoded == initial)
        let encoded = try #require(JSONSerialization.jsonObject(
            with: JSONEncoder().encode(decoded)) as? [String: Any])
        #expect(encoded["selectedConversationID"] == nil)
    }

    @MainActor
    @Test func contextWithoutASelectedRowPersistsImmediately() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = root.appendingPathComponent("model.gturbo", isDirectory: true)
        let model = AppModel(modelDirectory: directory, settingsPersistenceEnabled: true)

        model.setMaxContextTokens(4_096)

        let saved = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: directory)
        #expect(saved.contextTokens == 4_096)
    }

    /// The Inspector's visibility is remembered on the same terms as the
    /// sidebar's: additive, no version bump, and a file that predates it opens
    /// with the panel shown rather than with the window missing a side.
    @Test func aSettingsFileWithoutInspectorVisibleDecodesToShown() throws {
        let json = """
        {"version":2,"contextTokens":8192,"expertCacheSlots":16,\
        "temperature":0.2,"topKEnabled":true,"topK":64,"topPEnabled":true,\
        "topP":0.95,"prefillEnabled":true,"sidebarVisible":false}
        """
        let settings = try JSONDecoder().decode(
            MacAppSettings.self, from: Data(json.utf8))
        #expect(settings.inspectorVisible)
        #expect(!settings.sidebarVisible)
        #expect(settings.version == 2)
    }

    @Test(arguments: [true, false])
    func inspectorVisibleRoundTrips(_ visible: Bool) throws {
        let initial = MacAppSettings(inspectorVisible: visible)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self, from: try JSONEncoder().encode(initial))
        #expect(decoded.inspectorVisible == visible)
        #expect(decoded.version == MacAppSettings.currentVersion)
    }

    /// The v1 file is restamped, and nothing else about it changes.
    ///
    /// 4K has never been the default — `AppContextLengthOption.eightK` is
    /// 8K in v1 too — so a stored 4,096 is a choice someone made to fit an 8 GB
    /// machine, not a stale default to repair. Rewriting it here doubled the
    /// full-attention KV of that session and wrote the original off disk, with
    /// 4K still offered in the picker.
    /// The mirror image of the migration test. A file written by a newer build
    /// decodes cleanly here — every key is `decodeIfPresent` — so rejecting it
    /// on the version number alone sent it through the catch that deletes the
    /// file, and running an older build once against the same model directory
    /// silently reset everything its owner had chosen, a deliberate 4K context
    /// included. This build runs on defaults and leaves the file alone.
    @Test func afileFromANewerBuildIsLeftAloneRatherThanDeleted() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let future = MacAppSettings(
            version: MacAppSettings.currentVersion + 1,
            contextTokens: 4_096,
            expertCacheSlots: 24,
            temperature: 0.4)
        try JSONEncoder().encode(future).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings(),
                "an unknown version should be run on defaults, not adopted")
        #expect(FileManager.default.fileExists(atPath: fileURL.path),
                "the newer build's settings file was deleted")
        let persisted = try JSONDecoder().decode(
            MacAppSettings.self, from: Data(contentsOf: fileURL))
        #expect(persisted == future,
                "the newer build's settings were overwritten by this one")
    }

    @Test func versionOneMigrationKeepsAChosen4KContext() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let legacy = MacAppSettings(
            version: 1,
            contextTokens: 4_096,
            expertCacheSlots: 24,
            temperature: 0.4)
        try JSONEncoder().encode(legacy).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        let persisted = try JSONDecoder().decode(
            MacAppSettings.self, from: Data(contentsOf: fileURL))

        #expect(settings.version == MacAppSettings.currentVersion)
        #expect(settings.contextTokens == 4_096,
                "a deliberately chosen 4K context was rewritten by the migration")
        #expect(settings.expertCacheSlots == 24)
        #expect(settings.temperature == 0.4)
        #expect(persisted == settings)
        #expect(AppContextLengthOption.eightK.tokens != 4_096,
                "if 4K ever becomes the default, this test is asking the wrong question")
    }

    /// Why version 3 exists at all.
    ///
    /// 128K and 256K are new options. An older build's `isValid` checks the
    /// stored context against the options *it* knows, so it rejects 262,144 —
    /// and `loadOrCreate` deletes the file on that rejection, taking every
    /// other setting with it. Stamping the file 3 makes that build take the
    /// newer-version branch instead, which returns defaults and leaves the file
    /// alone. The migration is version-only: a v2 file keeps the context its
    /// owner chose.
    @Test func versionTwoMigrationKeepsContext() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let stored = MacAppSettings(
            version: 2,
            contextTokens: 4_096,
            expertCacheSlots: 24,
            temperature: 0.4)
        try JSONEncoder().encode(stored).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        let persisted = try JSONDecoder().decode(
            MacAppSettings.self, from: Data(contentsOf: fileURL))

        #expect(settings.version == 3)
        #expect(settings.contextTokens == 4_096,
                "the version bump rewrote a deliberately chosen context")
        #expect(settings.expertCacheSlots == 24)
        #expect(settings.temperature == 0.4)
        #expect(persisted == settings)
    }

    /// The hazard version 3 closes, seen from the other side: a file from a
    /// build newer than this one carries a context this build's `isValid`
    /// cannot admit. It must survive untouched rather than be deleted.
    @Test func anewerFileWithAnUnknownContextIsLeftOnDisk() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let future = """
        {
          "version": \(MacAppSettings.currentVersion + 1),
          "contextTokens": 999999,
          "expertCacheSlots": 16,
          "temperature": 0.2,
          "topKEnabled": true,
          "topK": 64,
          "topPEnabled": true,
          "topP": 0.95,
          "prefillEnabled": true
        }
        """
        try Data(future.utf8).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings(),
                "an unknown version should be run on defaults, not adopted")
        #expect(try String(contentsOf: fileURL, encoding: .utf8) == future,
                "a newer build's settings file was rewritten or deleted")
    }

    /// The new ceiling round-trips at this version: written, validated, read
    /// back and still 262,144.
    @Test func aversionThreeFileKeepsA256KContext() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let stored = MacAppSettings(contextTokens: 262_144)
        #expect(stored.version == 3)

        try MacAppSettingsFileStore.save(stored, forModelDirectory: model)
        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == stored)
        #expect(settings.contextTokens == 262_144)
    }

    /// A v1 file at any other context is restamped untouched too — the version
    /// bump must not be a licence to edit values.
    @Test func versionOneMigrationOnlyRestampsTheVersion() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let legacy = MacAppSettings(version: 1, contextTokens: 8_192)
        try JSONEncoder().encode(legacy).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        var expected = legacy
        expected.version = MacAppSettings.currentVersion
        #expect(settings == expected)
    }

    @Test(arguments: AppNewlineShortcut.allCases)
    func newlineShortcutRoundTrips(_ shortcut: AppNewlineShortcut) throws {
        let initial = MacAppSettings(newlineShortcut: shortcut)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: JSONEncoder().encode(initial))

        #expect(decoded == initial)
    }

    @Test func sendMessageOptionsUseUserFacingOrderAndLabels() {
        #expect(AppNewlineShortcut.sendMessageOptions == [.shiftReturn, .return])
        #expect(AppNewlineShortcut.shiftReturn.sendMessageLabel == "Return")
        #expect(AppNewlineShortcut.return.sendMessageLabel == "Command-Return")
    }

    @Test(arguments: [true, false])
    func showPromptExamplesRoundTrips(_ show: Bool) throws {
        let initial = MacAppSettings(showPromptExamples: show)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: JSONEncoder().encode(initial))

        #expect(decoded == initial)
    }

    @Test(arguments: [true, false])
    func backgroundGenerationRoundTrips(_ enabled: Bool) throws {
        let initial = MacAppSettings(backgroundGeneration: enabled)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: JSONEncoder().encode(initial))

        #expect(decoded == initial)
    }

    /// Every file written while the default was off holds
    /// `"backgroundGeneration": false`, chosen or not. It is not read, so an
    /// update turns the setting on; a choice made after that is kept.
    @Test func anOffSavedUnderTheOldKeyIsNotRead() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let json = """
        {"version":3,"contextTokens":8192,"expertCacheSlots":24,\
        "temperature":0.4,"topKEnabled":true,"topK":64,"topPEnabled":true,\
        "topP":0.95,"prefillEnabled":true,"backgroundGeneration":false}
        """
        try Data(json.utf8).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
        #expect(settings.backgroundGeneration)
        #expect(settings.temperature == 0.4)

        var chosen = settings
        chosen.backgroundGeneration = false
        try MacAppSettingsFileStore.save(chosen, forModelDirectory: model)
        #expect(!MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)
            .backgroundGeneration)
    }

    @MainActor
    @Test func backgroundGenerationIsSavedWhenSwitched() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(
            at: modelDirectory,
            withIntermediateDirectories: true)
        let model = AppModel(modelDirectory: modelDirectory, settingsPersistenceEnabled: true)
        #expect(model.backgroundGeneration)

        model.setBackgroundGeneration(false)

        #expect(!MacAppSettingsFileStore.loadOrCreate(forModelDirectory: modelDirectory)
            .backgroundGeneration)
        #expect(!AppModel(modelDirectory: modelDirectory, settingsPersistenceEnabled: true)
            .backgroundGeneration)
    }

    @Test func invalidNewlineShortcutIsReplacedWithDefaults() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: model)
        let invalid = Data("""
        {
          "version": 1,
          "contextTokens": 4096,
          "expertCacheSlots": 16,
          "temperature": 0.2,
          "topKEnabled": true,
          "topK": 64,
          "topPEnabled": true,
          "topP": 0.95,
          "prefillEnabled": true,
          "newlineShortcut": "invalid"
        }
        """.utf8)
        try invalid.write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: model)

        #expect(settings == MacAppSettings())
    }

    @MainActor
    @Test func appModelLoadsAndSavesPersistedSettings() async throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(
            at: modelDirectory,
            withIntermediateDirectories: true)
        let initial = MacAppSettings(
            contextTokens: 8_192,
            expertCacheSlots: 24,
            temperature: 0.4,
            topKEnabled: false,
            topK: 32,
            topPEnabled: false,
            topP: 0.8,
            prefillEnabled: false,
            newlineShortcut: .shiftReturn,
            showPromptExamples: false)
        try MacAppSettingsFileStore.save(initial, forModelDirectory: modelDirectory)

        let model = AppModel(
            modelDirectory: modelDirectory,
            settingsPersistenceEnabled: true)
        #expect(model.maxContextTokens == 8_192)
        #expect(model.runtimeOptions.expertCacheSlots == 24)
        #expect(model.temperature == 0.4)
        #expect(!model.topKEnabled)
        #expect(model.topK == 32)
        #expect(!model.topPEnabled)
        #expect(model.topP == 0.8)
        #expect(!model.runtimeOptions.prefillEnabled)
        #expect(model.newlineShortcut == .shiftReturn)
        #expect(!model.showPromptExamples)

        model.temperature = 0.6
        model.runtimeOptions.expertCacheSlots = 32
        model.runtimeOptions.prefillEnabled = true
        let beforeGenerate = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(beforeGenerate == initial)

        model.loadState = .ready(modelDirectory: modelDirectory, loadSeconds: 0)
        model.promptText = "Save these settings"
        model.send()
        await SendWaiting.generationStarts(model)
        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(saved.temperature == 0.6)
        #expect(saved.expertCacheSlots == 32)
        #expect(saved.prefillEnabled)
        #expect(saved.newlineShortcut == .shiftReturn)
        #expect(!saved.showPromptExamples)
        model.cancel()
    }

    @MainActor
    @Test func newlineShortcutPersistsImmediately() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let model = AppModel(
            modelDirectory: modelDirectory,
            settingsPersistenceEnabled: true)

        model.setNewlineShortcut(.shiftReturn)

        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(saved.newlineShortcut == .shiftReturn)
    }

    @MainActor
    @Test func showPromptExamplesPersistsImmediately() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let model = AppModel(
            modelDirectory: modelDirectory,
            settingsPersistenceEnabled: true)

        model.setShowPromptExamples(false)

        let saved = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        #expect(!saved.showPromptExamples)
    }

    @MainActor
    @Test func changingModelDirectoryLoadsItsNewlineShortcut() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = root.appendingPathComponent("first/model.gturbo", isDirectory: true)
        let second = root.appendingPathComponent("second/model.gturbo", isDirectory: true)
        try MacAppSettingsFileStore.save(
            MacAppSettings(newlineShortcut: .return, showPromptExamples: true),
            forModelDirectory: first)
        try MacAppSettingsFileStore.save(
            MacAppSettings(newlineShortcut: .shiftReturn, showPromptExamples: false),
            forModelDirectory: second)
        let model = AppModel(modelDirectory: first, settingsPersistenceEnabled: true)
        #expect(model.newlineShortcut == .return)
        #expect(model.showPromptExamples)

        model.setModelURL(second)

        #expect(model.newlineShortcut == .shiftReturn)
        #expect(!model.showPromptExamples)
    }

    /// Phase D item 15. The newer-version branch says "Every key decodes with
    /// `decodeIfPresent`, so it reads cleanly", and that is false: nine keys use
    /// a hard `decode`. So a version-3 file whose schema moved any of those nine
    /// throws inside `JSONDecoder().decode` *before* the version guard is
    /// reached, and lands in the `catch` that deletes the file - destroying a
    /// newer build's settings, which is the exact outcome that branch exists to
    /// prevent. A version bump that cannot change the schema protects nothing.
    @Test func aNewerSettingsFileSurvivesAKeyThisBuildDoesNotKnow() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        let fileURL = MacAppSettingsFileStore.fileURL(forModelDirectory: modelDirectory)

        // A plausible next version: `topP` became `topProbability`. Everything
        // else this build knows is still present and still valid.
        let newer = """
        {
          "version": \(MacAppSettings.currentVersion + 1),
          "contextTokens": 8192,
          "expertCacheSlots": 16,
          "temperature": 0.2,
          "topKEnabled": true,
          "topK": 64,
          "topPEnabled": true,
          "topProbability": 0.95,
          "prefillEnabled": true
        }
        """
        try Data(newer.utf8).write(to: fileURL)

        let settings = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: modelDirectory)

        #expect(settings == MacAppSettings(), "this build must run on defaults")
        #expect(FileManager.default.fileExists(atPath: fileURL.path),
                "a newer build's settings file was deleted by an older build")
        #expect(try String(contentsOf: fileURL, encoding: .utf8) == newer,
                "a newer build's settings file was rewritten by an older build")
    }

    /// Phase D item 16. RDADVISE is a Picker in `InspectorView` bound to
    /// `runtimeOptions.rdadvisePolicy`, and `RUNTIME_CONTROLS.md` lists it as an
    /// app control - but it had no `CodingKey`, so every relaunch silently
    /// reverted it while the UI kept offering it as a persistent setting.
    @Test func rdadviseSurvivesARelaunch() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDirectory = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)

        try MacAppSettingsFileStore.save(
            MacAppSettings(rdadvisePolicy: .bounded),
            forModelDirectory: modelDirectory)
        let reloaded = MacAppSettingsFileStore.loadOrCreate(forModelDirectory: modelDirectory)

        #expect(reloaded.rdadvisePolicy == .bounded)
    }

    private func makeTemporaryRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("MacAppSettingsTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true)
        return root
    }
    @Test func visionResidencyRoundTrips() throws {
        let initial = MacAppSettings(visionResidencyPolicy: .keepReady)
        let decoded = try JSONDecoder().decode(
            MacAppSettings.self,
            from: JSONEncoder().encode(initial))

        #expect(decoded == initial)
    }

    @MainActor
    @Test func changingModelDirectoryStillReleasesTheImageTower() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = root.appendingPathComponent("first/model.gturbo", isDirectory: true)
        let second = root.appendingPathComponent("second/model.gturbo", isDirectory: true)
        try MacAppSettingsFileStore.save(
            MacAppSettings(visionResidencyPolicy: .onDemand),
            forModelDirectory: first)
        try MacAppSettingsFileStore.save(
            MacAppSettings(visionResidencyPolicy: .keepReady),
            forModelDirectory: second)
        let model = AppModel(modelDirectory: first, settingsPersistenceEnabled: true)
        #expect(model.runtimeOptions.visionResidencyPolicy == .onDemand)

        model.setModelURL(second)

        #expect(model.runtimeOptions.visionResidencyPolicy == .onDemand,
                "a persisted keep-ready came back through the model path change")
    }

}
