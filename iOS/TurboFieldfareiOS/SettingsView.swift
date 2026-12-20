import SwiftUI
import TurboFieldfareAppCore
import TurboFieldfareAppPresentation

/// Sampling, memory and model controls, as a sheet with two tabs.
///
/// **Generation** holds what shapes replies: a model picker, then that
/// model's memory, expert reads and sampling, then a reset for them. Each
/// model keeps its own settings (`AppModelGenerationSettings`), so the picker
/// opens on the model the app is on and can switch to another downloaded one
/// to set it up before it is used. A model shows only what it reads
/// (`AppModelSettingsProfile`): Qwen4 has a fixed 8K context, its own slot
/// counts and no expert-read choices. Background, the welcome and the
/// privacy links are the app's, not a model's. **Models** holds what is on the phone: every stored model,
/// image support and the benchmark. There is no Load or Unload here: the chat
/// screen has both, and the steps below that need the model out of memory
/// unload it themselves. The model's path and the app's footprint are logged
/// to `Documents/app-memory.log` (`TurnMemoryLog`) instead of shown. The tab bar is the
/// system's; a paged `TabView` was tried first and lost the forms' scroll
/// edge effect under the title bar.
///
/// The Mac's `InspectorView` is the reference for the bindings. The option
/// lists are the phone's own, because the phone measured differently. It
/// offers only what the device has been shown to hold:
///
/// - **Context stops at 8K.** On 2026-09-24, 16K at 32 slots was killed once
///   and completed once in the same memory state
///   (`results/benchmark-results-2026-09-24-ios-context/`), so it is not a setting.
/// - **Slots are 16, 24 and 32**, the three counts measured on this phone
///   (2026-09-16). 8 was never run here.
///
/// The default is 24, not the fastest 32: at 32 the app rests at about 4.1 GB,
/// and the system photo picker could not open beside it without the app being
/// killed (2026-09-24). Memory labels are relative to that default.
struct SettingsView: View {
    @Bindable var model: AppModel
    let network: DownloadNetwork
    @Environment(\.dismiss) private var dismiss
    @State private var isConfirmingReset = false
    @State private var pendingDeletion: AppModelInstallDescriptor?
    @State private var deletionError: String?
    /// The tab on screen. Owned by the chat screen, which opens Settings on
    /// Models when the way here was about getting a model.
    @Binding var page: Page
    /// Asks the chat screen to open the welcome once this sheet has closed.
    let showWelcome: () -> Void
    @State private var isAddingModel = false
    /// The model whose info sheet is open.
    @State private var infoModel: AppModelInstallDescriptor?
    /// A download waiting on the answer to "use mobile data?".
    @State private var pendingDownload: AppModelInstallDescriptor?
    @State private var isConfirmingVisionRemoval = false
    @State private var isShowingHarness = false
    /// The step waiting for the unload `start(_:)` began.
    @State private var afterUnload: UnloadedStep?
    /// The model whose settings the Generation tab shows. Nil is the model
    /// the app is on, so the sheet follows a switch made while it is closed.
    @State private var pickedModelKey: String?

    enum Page: Hashable { case generation, models }


    /// Context sizes this phone may offer. See the type comment.
    static let contextOptions: [AppContextLengthOption] = [.fourK, .eightK]

    /// Slot counts this phone offers a model, with what each costs in memory
    /// against the model's default here. No speeds: on the iPhone 17, 32 slots
    /// with the early read was slower than 24 (unmeasured). Gemma: 32 is
    /// offered only on 12 GB phones (`DeviceMemory`), and is their default
    /// since 2026-11-12. Qwen4 has a stepper instead (`qwen4SlotStepper`).
    static func slotOptions(_ profile: AppModelSettingsProfile) -> [(slots: Int, label: String)] {
        let standard = profile.defaults(physicalMemoryBytes: DeviceMemory.bytes).expertCacheSlots
        // Per 8 slots in every layer: Gemma's 30 layers of 3.36 MB experts,
        // about 0.8 GB.
        let gigabytesPerEight = 0.8
        return profile.slotOptions(physicalMemoryBytes: DeviceMemory.bytes).map { count in
            let steps = (count - standard) / 8
            let label = steps == 0 ? "\(count) · default"
                : "\(count) · \(steps > 0 ? "+" : "−")\(String(format: "%.1f", gigabytesPerEight * Double(abs(steps)))) GB"
            return (count, label)
        }
    }

    // MARK: - The picked model

    /// The downloaded models, which are the ones with settings to set. The
    /// model the app is on is always among them, downloaded or not.
    private var settingsModels: [AppModelInstallDescriptor] {
        model.availableModels.filter {
            $0.key == model.settingsModelKey || stored($0) == .installed
        }
    }

    private var pickedKey: String {
        guard let pickedModelKey, settingsModels.contains(where: { $0.key == pickedModelKey })
        else { return model.settingsModelKey }
        return pickedModelKey
    }

    private var pickedProfile: AppModelSettingsProfile { .forModelKey(pickedKey) }

    /// Whether the picked model is the one the app is on, whose settings are
    /// the live ones.
    private var pickedIsActive: Bool { pickedKey == model.settingsModelKey }

    private var pickedName: String {
        model.availableModels.first { $0.key == pickedKey }?.shortName ?? "this model"
    }

    private var picked: AppModelGenerationSettings {
        model.generationSettings(forModelKey: pickedKey)
    }

    /// One of the picked model's settings. Saved at each change, through the
    /// same setters as before for the model the app is on
    /// (`AppModel.updateGenerationSettings`).
    private func setting<Value>(
        _ keyPath: WritableKeyPath<AppModelGenerationSettings, Value>
    ) -> Binding<Value> {
        let key = pickedKey
        return Binding {
            model.generationSettings(forModelKey: key)[keyPath: keyPath]
        } set: { value in
            model.updateGenerationSettings(forModelKey: key) { $0[keyPath: keyPath] = value }
        }
    }

    /// Picks whose settings the rest of the tab shows. A row, not a picker,
    /// when only one model is downloaded.
    private var modelPickerSection: some View {
        Section {
            if settingsModels.count > 1 {
                Picker("Model", selection: Binding {
                    pickedKey
                } set: { key in
                    pickedModelKey = key == model.settingsModelKey ? nil : key
                }) {
                    ForEach(settingsModels, id: \.key) { descriptor in
                        Text(descriptor.shortName).tag(descriptor.key)
                    }
                }
            } else {
                LabeledContent("Model", value: pickedName)
            }
        } footer: {
            Text(pickedIsActive
                 ? "Each model keeps its own settings. These are for the model you are chatting with."
                 : "Each model keeps its own settings. These apply when you switch to \(pickedName).")
        }
    }

    var body: some View {
        // One stack around both tabs, not one per tab: with a bar per tab,
        // the scroll edge effect under it blinked off on every switch. The
        // tab bar names the page, so the title bar carries only Done.
        NavigationStack {
            TabView(selection: $page) {
                Tab("Generation", systemImage: "slider.horizontal.3", value: Page.generation) {
                    Form {
                        modelPickerSection
                        memorySection
                        expertReadsSection
                        generationSection
                        backgroundSection
                        welcomeSection
                        resetSection
                    }
                }
                Tab("Models", systemImage: "square.stack.3d.up", value: Page.models) {
                    Form {
                        modelsSection
                        // A text-only model has no image pack to download, and
                        // a pack is for a model that is on the phone.
                        if model.installDescriptor.supportsImages, model.isModelInstalled {
                            imageSection
                        }
                        harnessSection
                    }
                }
            }
            // Both forms are short enough that the thumb only adds noise.
            .scrollIndicators(.never)
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(isPresented: $isShowingHarness) { harness }
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .sheet(isPresented: $isAddingModel) {
            // An added model joins the list below on its own; there is
            // nothing to pick here.
            AddModelView(model: model) { _ in }
        }
        .sheet(isPresented: Binding(get: { infoModel != nil },
                                    set: { if !$0 { infoModel = nil } })) {
            if let infoModel { info(infoModel) }
        }
        .onChange(of: model.loadState) { _, state in
            guard state == .notLoaded, let step = afterUnload else { return }
            afterUnload = nil
            run(step)
        }
        // Asked here rather than through `requestVisionPackRemoval`, which
        // refuses while the model is loaded: the unload comes after the yes.
        .confirmationDialog("Remove image support?",
                            isPresented: $isConfirmingVisionRemoval,
                            titleVisibility: .visible) {
            Button("Remove Image Support", role: .destructive) {
                start(.removeVision)
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Text chats keep working. Getting images back means "
                 + "downloading the pack again.")
        }
        .confirmationDialog(
            "Delete \(pendingDeletion?.shortName ?? "model")?",
            isPresented: Binding(get: { pendingDeletion != nil },
                                 set: { if !$0 { pendingDeletion = nil } }),
            titleVisibility: .visible,
            presenting: pendingDeletion
        ) { descriptor in
            Button("Delete", role: .destructive) { start(.deleteModel(descriptor)) }
            Button("Cancel", role: .cancel) {}
        } message: { descriptor in
            Text(deletionMessage(descriptor))
        }
        .confirmationDialog(
            "Download \(pendingDownload.map { MetricFormat.storage(downloadBytes($0)) } ?? "the model") over mobile data?",
            isPresented: Binding(get: { pendingDownload != nil },
                                 set: { if !$0 { pendingDownload = nil } }),
            titleVisibility: .visible,
            presenting: pendingDownload
        ) { descriptor in
            Button("Use Mobile Data") { download(descriptor, allowingMobileData: true) }
            Button("Wait for Wi-Fi") { download(descriptor, allowingMobileData: false) }
            Button("Not Now", role: .cancel) {}
        } message: { descriptor in
            Text("This iPhone is not on Wi-Fi. \(descriptor.shortName)"
                 + "\(upgrade(descriptor) == nil ? "" : "'s update") is "
                 + "\(MetricFormat.storage(downloadBytes(descriptor))), which "
                 + "can use up most data plans.")
        }
    }

    // MARK: - Generation

    /// Applies to the next turn: `makeRequest` reads these at send time, and
    /// none of them is part of `AppLoadedRuntimeKey`.
    private var generationSection: some View {
        Section {
            described("How random the choice of each next word is. Lower gives "
                      + "focused, repeatable replies; higher gives more varied "
                      + "ones, and more mistakes. 0 always takes the most likely "
                      + "word.") {
                LabeledContent("Temperature") {
                    HStack(spacing: 8) {
                        Slider(value: setting(\.temperature), in: 0...2, step: 0.05)
                            .accessibilityIdentifier(.inspectorTemperature)
                        Text(picked.temperature, format: .number.precision(.fractionLength(2)))
                            .monospacedDigit()
                            .frame(width: 40, alignment: .trailing)
                    }
                }
            }
            described("Only the K most likely next words are considered. A "
                      + "smaller K keeps replies safe and predictable; a larger K "
                      + "lets rarer words in. Off considers every word.") {
                Toggle("Top-K", isOn: setting(\.topKEnabled))
                    .accessibilityIdentifier(.inspectorTopK)
            }
            if picked.topKEnabled {
                Stepper(value: setting(\.topK), in: 1...256) {
                    LabeledContent("K", value: "\(picked.topK)")
                }
                .accessibilityIdentifier(.inspectorTopKValue)
            }
            // Top-P sits under Top-K in the sampler, so it is only offered
            // while Top-K is on, as on the Mac.
            described("Keeps only the most likely words whose chances add up to "
                      + "P. Lower P drops unlikely words and tightens replies; 1 "
                      + "keeps them all. Needs Top-K on.") {
                Toggle("Top-P", isOn: setting(\.topPEnabled))
                    .disabled(!picked.topKEnabled)
                    .accessibilityIdentifier(.inspectorTopP)
            }
            if picked.topKEnabled && picked.topPEnabled {
                LabeledContent("P") {
                    HStack(spacing: 8) {
                        Slider(value: setting(\.topP), in: 0.01...1, step: 0.01)
                            .accessibilityIdentifier(.inspectorTopPValue)
                        Text(picked.topP, format: .number.precision(.fractionLength(2)))
                            .monospacedDigit()
                            .frame(width: 40, alignment: .trailing)
                    }
                }
            }
        } header: {
            Text("Sampling")
        } footer: {
            Text(pickedIsActive ? "These apply to the next message."
                 : "These apply to \(pickedName)'s next message.")
        }
        .disabled(model.isRunning)
    }

    // MARK: - Background

    /// Through the setter, so the choice is saved with the other settings.
    private var backgroundBinding: Binding<Bool> {
        Binding { model.backgroundGeneration } set: { model.setBackgroundGeneration($0) }
    }

    /// iOS lets a backgrounded app use the GPU only while it shows Picture in
    /// Picture, and no app once the phone locks (2026-10-09 probes). So a
    /// reply carries on in a small window, and a lock pauses it.
    private var backgroundSection: some View {
        Section {
            described("When you leave the app mid-reply, the reply keeps "
                      + "generating in a small floating window that shows its "
                      + "text. Locking the phone, or closing the window, pauses "
                      + "it; it picks up again when you unlock or come back. "
                      + "Off stops the reply when you leave, keeping what it "
                      + "wrote.") {
                Toggle("Keep generating in background", isOn: backgroundBinding)
            }
        } header: {
            Text("Background")
        }
    }

    // MARK: - Memory

    private var memorySection: some View {
        Section {
            switch pickedProfile {
            case .gemma:
                described("The most one chat can hold: your messages and the replies "
                          + "together, in tokens of about ¾ of a word. Larger lets a "
                          + "chat run longer before it is full and you start a new "
                          + "one. Memory grows only as the chat does.") {
                    // Through `setMaxContextTokens` for the model the app is
                    // on, so a stored conversation on screen is redrawn
                    // against the new context.
                    Picker("Context", selection: setting(\.contextTokens)) {
                        ForEach(Self.contextOptions) { option in
                            Text(option == .eightK ? "8K · default" : option.shortLabel)
                                .tag(option.tokens)
                        }
                        // A settings file from before this sheet, or from the
                        // Mac, may hold a size the phone does not offer. Shown
                        // rather than hidden, so the picker never displays a
                        // value it cannot hold.
                        if !Self.contextOptions.map(\.tokens).contains(picked.contextTokens) {
                            Text("\(picked.contextTokens / 1_024)K · not offered here")
                                .tag(picked.contextTokens)
                        }
                    }
                    .accessibilityIdentifier(.inspectorContext)
                }
            case .qwen4:
                // 8K, 16K or 32K on every phone since 2026-12-20; the memory
                // warning under the slots covers both settings.
                let offered = pickedProfile.contextTokenOptions ?? [picked.contextTokens]
                described("The most one chat can hold: your messages and the replies "
                          + "together, in tokens of about ¾ of a word. Larger lets a "
                          + "chat run longer before it is full and you start a new "
                          + "one. \(pickedName) sets aside the memory for the whole "
                          + "context when it loads: about 0.2 GB per 8K.") {
                    Picker("Context", selection: setting(\.contextTokens)) {
                        ForEach(offered, id: \.self) { tokens in
                            Text(Self.qwen4ContextLabel(tokens)).tag(tokens)
                        }
                    }
                    .accessibilityIdentifier(.inspectorContext)
                }
            }

            described("How many of the model's experts each layer keeps in "
                      + "memory. More slots mean fewer reads from storage, so "
                      + "faster replies, but more RAM, which can make the rest of "
                      + "the phone sluggish while a reply is written.") {
                let options = Self.slotOptions(pickedProfile)
                if pickedProfile == .qwen4 {
                    qwen4SlotStepper
                } else if options.count == 1, options[0].slots == picked.expertCacheSlots {
                    LabeledContent("Expert slots", value: "\(picked.expertCacheSlots)")
                        .accessibilityIdentifier(.inspectorSlots)
                } else {
                    // Through `setExpertCacheSlots` for the model the app is
                    // on, so the context is clamped to what the slots leave
                    // room for.
                    Picker("Expert slots", selection: setting(\.expertCacheSlots)) {
                        ForEach(options, id: \.slots) { option in
                            Text(option.label).tag(option.slots)
                        }
                        if !options.map(\.slots).contains(picked.expertCacheSlots) {
                            Text("\(picked.expertCacheSlots) · not offered here")
                                .tag(picked.expertCacheSlots)
                        }
                    }
                    .accessibilityIdentifier(.inspectorSlots)
                }
            }

        } header: {
            Text("Memory")
        } footer: {
            Text("Both apply after the model reloads.")
        }
        .disabled(model.isRunning || model.loadState.isLoading)
    }

    /// Qwen4's slots: any number in this phone's range, with what it costs
    /// in memory against the default, and one warning when slots and context
    /// together pass the memory shown to hold
    /// (`AppModelSettingsProfile.qwen4MemoryWarning`). No speeds.
    @ViewBuilder private var qwen4SlotStepper: some View {
        let range = AppModelSettingsProfile.qwen4SlotRange(physicalMemoryBytes: DeviceMemory.bytes)
        let slots = picked.expertCacheSlots
        Stepper(value: setting(\.expertCacheSlots), in: range.minimum...range.maximum) {
            LabeledContent("Expert slots", value: Self.qwen4SlotLabel(slots, range: range))
        }
        .accessibilityIdentifier(.inspectorSlots)
        if let warning = AppModelSettingsProfile.qwen4MemoryWarning(slots: slots,
                                                                    contextTokens: picked.contextTokens,
                                                                    physicalMemoryBytes: DeviceMemory.bytes) {
            Label(warning, systemImage: "exclamationmark.triangle")
                .font(.footnote)
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// "8K · default", or the size with its memory against 8K.
    static func qwen4ContextLabel(_ tokens: Int) -> String {
        let base = AppModelSettingsProfile.qwen4ContextTokens
        guard tokens != base else { return "\(tokens / 1_024)K · default" }
        let bytes = Double(tokens - base) * Double(AppModelSettingsProfile.qwen4BytesPerContextToken)
        return "\(tokens / 1_024)K · +\(String(format: "%.1f", bytes / 1e9)) GB"
    }

    /// "25 · default", or the count with its memory against the default.
    static func qwen4SlotLabel(_ slots: Int, range: AppModelSettingsProfile.Qwen4SlotRange) -> String {
        let delta = slots - range.standard
        guard delta != 0 else { return "\(slots) · default" }
        let gigabytes = Double(abs(delta)) * Double(AppModelSettingsProfile.qwen4BytesPerSlot) / 1e9
        return "\(slots) · \(delta > 0 ? "+" : "−")\(String(format: "%.1f", gigabytes)) GB"
    }

    /// Shown only for the model in memory, whose loaded runtime is stale.
    @ViewBuilder private var reloadToApplyButton: some View {
        if pickedIsActive, model.hasStaleLoadedRuntime {
            Button("Reload Model to Apply") { model.perform(.reload) }
                .disabled(!model.canReloadModel)
        }
    }

    /// How experts are read from storage. The defaults are what measured
    /// fastest on the iPhone 17; the choices are here for other phones, whose
    /// storage may not behave the same. On the iPhone 17, one early read gave
    /// about +17–20% tok/s and two lost 15–26% against one
    /// (`results/benchmark-results-2026-10-08-ios-early-read-x2/`); skipping
    /// the file cache gave +6 to +8% where GPU speed matched
    /// (`results/benchmark-results-2026-10-03-ios-expert-read-nocache/`).
    /// Skipping unlikely experts at 0.08 gave +18 to +33% on the iPhone 17
    /// (`results/benchmark-results-2026-11-08-ios-expert-skip/`). 0.10, the
    /// default since 2026-11-12, was faster again on an iPhone 18 Pro, and on
    /// 3,321 graded questions neither moved accuracy beyond about a point
    /// (`results/validation-results-2026-11-11-skip-accuracy/`). The in-app
    /// benchmark ignores all three and runs the defaults.
    private var expertReadsSection: some View {
        Section {
            if pickedProfile.offersRuntimeControls {
                described("While storage would otherwise sit idle, read the experts "
                          + "the next layer will probably need. Faster on the iPhone "
                          + "17 with one; two was slower there, but may help a phone "
                          + "with faster storage.") {
                    Picker("Early reads", selection: setting(\.earlyExpertReads)) {
                        Text("Off").tag(0)
                        Text("1 · default").tag(1)
                        Text("2").tag(2)
                    }
                }

                described("Read experts straight from storage instead of through the "
                          + "system's file cache, which has no room to help while the "
                          + "model is loaded. On by default; faster on the iPhone 17.") {
                    Toggle("Skip file cache", isOn: setting(\.expertReadsBypassFileCache))
                }
            }

            described(pickedProfile == .qwen4
                      ? "Leave out an expert the model barely uses when it would "
                        + "have to be read from storage. Changes the replies; for "
                        + "this model, how much faster and how much the replies "
                        + "change are not yet measured."
                      : "Leave out an expert the model barely uses when it would "
                        + "have to be read from storage. Faster, and changes the "
                        + "replies slightly: in tests, 0.08 and 0.10 both kept "
                        + "accuracy within about a point, and 0.10 is faster.") {
                Picker("Skip unlikely experts", selection: setting(\.expertSkipThreshold)) {
                    ForEach(AppRuntimeOptions.allowedExpertSkipThresholds, id: \.self) { threshold in
                        Text(expertSkipLabel(threshold)).tag(threshold)
                    }
                }
            }

            reloadToApplyButton
        } header: {
            Text("Expert reads")
        } footer: {
            Text(pickedProfile == .qwen4
                 ? "This applies after the model reloads."
                 : "These apply after the model reloads. The benchmark always runs the defaults.")
        }
        .disabled(model.isRunning || model.loadState.isLoading)
    }

    /// Marks the picked model's own default: 0.10 for Gemma on iOS, off for Qwen4.
    private func expertSkipLabel(_ threshold: Double) -> String {
        let label = threshold == 0 ? "Off" : String(format: "%.2f", threshold)
        let ownDefault = pickedProfile.defaults(physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory)
            .expertSkipThreshold
        return threshold == ownDefault ? "\(label) · default" : label
    }

    // MARK: - Image support

    /// The Mac inspector's Image Support section, which is the reference for
    /// every state below. The pack downloads from Hugging Face into the app
    /// container, beside the model, and only while the app is in front: the
    /// idle timer is held off for it (`TurboFieldfareApp.keepsScreenOn`).
    private var imageSection: some View {
        Section {
            LabeledContent("State", value: visionStatusLabel)
            if model.isVisionRuntimeSupported && !model.isVisionPackInstalled {
                LabeledContent("Download", value: MetricFormat.storage(
                    model.visionInstallDescriptor.approximateDownloadBytes))
            }
            if let fraction = model.visionInstallProgressFraction {
                ProgressView(value: fraction)
                HStack {
                    Text(MetricFormat.percent(fraction * 100))
                    Spacer()
                    if let eta = model.visionInstallETAText { Text(eta) }
                }
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
            } else if model.isInstallingVisionPack {
                ProgressView()
            }
            if let note = visionNote {
                Text(note.text)
                    .font(.footnote)
                    .foregroundStyle(note.color)
            }
            visionActions
        } header: {
            Text("Image Support")
        } footer: {
            Text("Lets you attach photos to a message, for the model the app is "
                 + "on. Other models use Gemma 4's download. Keep the app open while "
                 + "it downloads; leaving pauses it, and it resumes from where "
                 + "it stopped.")
        }
    }

    @ViewBuilder
    private var visionActions: some View {
        if model.isInstallingVisionPack {
            Button("Cancel Download", action: model.cancelVisionInstall)
                .disabled(!model.canCancelVisionInstall)
                .accessibilityIdentifier(.visionCancel)
        } else if case .readyToActivate = model.visionInstallState {
            if model.isVisionRuntimeSupported {
                Button("Activate") { start(.activateVision) }
                    .disabled(!canStartUnloaded)
                    .accessibilityIdentifier(.visionActivate)
            }
            Button("Discard Download", role: .destructive) {
                start(.discardVision)
            }
            .disabled(!(model.hasPartialVisionPackDownload && canStartUnloaded))
            .accessibilityIdentifier(.visionDiscard)
        } else if model.isVisionPackInstalled {
            Button("Remove Image Support", role: .destructive) {
                isConfirmingVisionRemoval = true
            }
            .disabled(!(model.hasVisionPackDirectory && canStartUnloaded))
            .accessibilityIdentifier(.visionRemove)
        } else {
            if model.isVisionRuntimeSupported {
                Button(visionInstallButtonLabel) { model.installVisionPack() }
                    .disabled(!model.canInstallVisionPack)
                    .accessibilityIdentifier(.visionInstall)
            }
            if model.hasPartialVisionPackDownload {
                Button("Discard Download", role: .destructive) {
                    start(.discardVision)
                }
                .disabled(!(model.hasPartialVisionPackDownload && canStartUnloaded))
                .accessibilityIdentifier(.visionDiscard)
            }
            if model.hasVisionPackDirectory {
                Button("Remove", role: .destructive) {
                    isConfirmingVisionRemoval = true
                }
                .disabled(!(model.hasVisionPackDirectory && canStartUnloaded))
                .accessibilityIdentifier(.visionRemove)
            }
        }
    }

    private var visionInstallButtonLabel: String {
        if model.hasPartialVisionPackDownload { return "Resume Download" }
        if model.hasVisionPackDirectory { return "Repair" }
        return "Download Image Support"
    }

    private var visionStatusLabel: String {
        guard model.isVisionRuntimeSupported else { return "Not supported" }
        if model.visionInstallState != .idle { return model.visionInstallPhaseLabel }
        switch model.visionInstallationStatus {
        case .missing: return "Not installed"
        case .partial: return "Needs repair"
        case .complete: return "Installed"
        case .unsupportedLayout: return "Not available for this model"
        }
    }

    /// One explanatory line, in the Mac's order of precedence.
    private var visionNote: (text: String, color: Color)? {
        if !model.isVisionRuntimeSupported {
            return ("This iPhone's GPU cannot run the image model. Text chats "
                    + "are unaffected.", .secondary)
        }
        if case .failed(let message) = model.visionInstallState { return (message, .red) }
        if case .recoverable(let message) = model.visionInstallState {
            return (message, .orange)
        }
        if case .partial(let message) = model.visionInstallationStatus,
           !model.isInstallingVisionPack {
            return (message, .orange)
        }
        if case .unsupportedLayout = model.visionInstallationStatus {
            return ("Image support needs a model folder named “<name>.gturbo”, "
                    + "which is where the pack lives.", .secondary)
        }
        if case .failed(let message) = model.visionInstallReadiness,
           !model.isInstallingVisionPack {
            return (message, .orange)
        }
        if case .insufficientSpace(let requirement) = model.visionInstallReadiness,
           !model.isInstallingVisionPack {
            return ("Free \(MetricFormat.storage(requirement.shortfallBytes)) more "
                    + "storage.", .orange)
        }
        if model.isVisionFilesystemMutationInProgress {
            return ("Model actions wait until this finishes. Your message, "
                    + "images and chat are kept.", .secondary)
        }
        // Downloading runs beside a loaded model; only the steps after it
        // need the model out of memory.
        if model.loadState.isReady, !model.isInstallingVisionPack,
           model.hasVisionPackDirectory || model.hasPartialVisionPackDownload {
            return ("Activating, discarding or removing unloads the model "
                    + "first. Load it again from the chat.", .secondary)
        }
        return nil
    }

    // MARK: - Welcome

    private var welcomeSection: some View {
        Section {
            Button("Show Welcome Again") {
                showWelcome()
                dismiss()
            }
            Link("Privacy Policy", destination: PrivacyPolicy.url)
            NavigationLink("Acknowledgements") { AcknowledgementsView() }
        } footer: {
            Text("What the app is, the download, and what to expect from it. The "
                 + "privacy policy says what leaves the phone, and when. The "
                 + "acknowledgements list the open-source code inside the app.")
        }
    }

    // MARK: - Reset

    /// Asked first, because it discards every choice above at once. It resets
    /// the picked model only.
    private var resetSection: some View {
        Section {
            Button("Reset to Defaults", role: .destructive) {
                isConfirmingReset = true
            }
            .confirmationDialog("Reset \(pickedName)'s settings to defaults?",
                                isPresented: $isConfirmingReset,
                                titleVisibility: .visible) {
                let key = pickedKey
                Button("Reset", role: .destructive) {
                    model.resetSettingsToDefaults(forModelKey: key)
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text(resetMessage)
            }
        } footer: {
            Text("Restores \(pickedName)'s generation and memory settings to "
                 + "what a fresh install starts with. Other models and chats "
                 + "are not affected.")
        }
        .disabled(model.isRunning || model.loadState.isLoading)
    }

    /// The picked model's defaults, from its profile, so the dialog cannot
    /// drift from what the reset does.
    private var resetMessage: String {
        let defaults = pickedProfile.defaults(physicalMemoryBytes: DeviceMemory.bytes)
        let decimals = { (value: Double) in String(format: "%.2f", value) }
        let topK = defaults.topKEnabled ? "Top-K \(defaults.topK)" : "Top-K off"
        let topP = defaults.topKEnabled && defaults.topPEnabled ? ", Top-P \(decimals(defaults.topP))" : ""
        let reload = pickedIsActive
            ? " If context or slots change, the model needs a reload." : ""
        return "Temperature \(decimals(defaults.temperature)), \(topK)\(topP), "
            + "\(defaults.contextTokens / 1_024)K context and \(defaults.expertCacheSlots) "
            + "expert slots.\(reload)"
    }

    /// A control with what it is and what moving it does, in one row.
    ///
    /// In the row rather than in the section footer, so each description sits
    /// under the control it explains instead of in a paragraph below all of
    /// them.
    private func described<Control: View>(
        _ description: String,
        @ViewBuilder control: () -> Control
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            control()
            Text(description)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: - Models

    /// Every model the app knows, downloaded or not, with what can be done to
    /// it: download, its progress and cancel, delete, and an info sheet
    /// (`ModelInfoView`). This is the one place
    /// models are downloaded and deleted; the chat's menu only picks among the
    /// downloaded ones.
    ///
    /// A download runs for the model the app is on (`AppModel` has one
    /// installer), so Download on another model switches the app to it first,
    /// unloading the one in memory. One download runs at a time.
    private var modelsSection: some View {
        Section {
            ForEach(model.availableModels, id: \.key) { descriptor in
                modelRow(descriptor)
            }
            if let deletionError {
                Text(deletionError)
                    .font(.footnote)
                    .foregroundStyle(.red)
            }
            Button("Add Model…", systemImage: "plus") { isAddingModel = true }
        } header: {
            Text("Models")
        } footer: {
            Text("A download keeps going if you leave the app or lock the iPhone, "
                 + "with its progress on the Lock Screen. If iOS pauses it, opening "
                 + "the app continues from where it stopped. Community models are "
                 + "added from a Hugging Face link: they run like Gemma 4 but are "
                 + "not tested here.")
        }
    }

    private enum Stored { case installed, partial, none }

    private func stored(_ descriptor: AppModelInstallDescriptor) -> Stored {
        if ChatSession.isInstalled(descriptor, current: model) { return .installed }
        let folder = ModelLocation.directory(named: descriptor.directoryName).path
        let fm = FileManager.default
        if fm.fileExists(atPath: folder + ".partial")
            || fm.fileExists(atPath: folder + ".resume.json")
            || fm.fileExists(atPath: folder) {
            return .partial
        }
        return .none
    }

    private func isDownloading(_ descriptor: AppModelInstallDescriptor) -> Bool {
        descriptor == model.installDescriptor && model.isInstallingModel
    }

    /// The update a downloaded model waits for (Qwen4 1.x to format 2.0),
    /// if any. The model cannot run until it is done.
    private func upgrade(_ descriptor: AppModelInstallDescriptor) -> String? {
        if descriptor == model.installDescriptor { return model.modelUpgradeReason }
        guard descriptor.isQwen4 else { return nil }
        return AppModelInstallationProbe.pendingUpgrade(
            at: ModelLocation.directory(named: descriptor.directoryName), descriptor: descriptor)
    }

    /// What tapping download fetches: the update, or the whole model.
    private func downloadBytes(_ descriptor: AppModelInstallDescriptor) -> UInt64 {
        upgrade(descriptor) == nil ? descriptor.approximateDownloadBytes
            : AppModelInstallDescriptor.qwen4UpgradeDownloadBytes
    }

    /// Whether the update has a part-downloaded copy beside the model.
    private func hasPartialUpgrade(_ descriptor: AppModelInstallDescriptor) -> Bool {
        let folder = ModelLocation.directory(named: descriptor.directoryName).path
        return FileManager.default.fileExists(atPath: folder + ".partial")
            || FileManager.default.fileExists(atPath: folder + ".resume.json")
    }

    /// Icons rather than words on the right, as the App Store does it: the
    /// info button, then download, or the progress ring that cancels it.
    /// Delete is a swipe here and a button in the info sheet.
    private func modelRow(_ descriptor: AppModelInstallDescriptor) -> some View {
        let state = stored(descriptor)
        // A 1.x Qwen4 folder is stored as part-downloaded (it cannot run);
        // the update is what finishes it.
        let offersUpdate = state != .none && upgrade(descriptor) != nil
        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 16) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(descriptor.displayName)
                    Text(detail(descriptor, state))
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Button {
                    infoModel = descriptor
                } label: {
                    Image(systemName: "info.circle")
                }
                .accessibilityLabel("About \(descriptor.shortName)")
                if isDownloading(descriptor) {
                    Button { BackgroundDownload.cancel(model) } label: {
                        DownloadRing(fraction: model.installProgressFraction)
                    }
                    .disabled(!model.canCancelInstall)
                    .accessibilityLabel("Stop download")
                } else if state != .installed || offersUpdate {
                    Button { requestDownload(descriptor) } label: {
                        Image(systemName: "arrow.down.circle")
                    }
                    .disabled(!canDownload(descriptor))
                    .accessibilityLabel(offersUpdate
                                        ? (hasPartialUpgrade(descriptor) ? "Resume update" : "Download update")
                                        : state == .partial ? "Resume download" : "Download")
                }
            }
            .font(.title2)
            .buttonStyle(.borderless)
            if descriptor == model.installDescriptor, state != .installed || offersUpdate {
                downloadStatus
            }
        }
        .swipeActions(edge: .trailing) {
            if state != .none {
                // Tinted rather than `.destructive`, which would animate the
                // row away before the confirmation is answered.
                Button("Delete") { pendingDeletion = descriptor }
                    .tint(.red)
                    .disabled(!canDelete(descriptor))
            }
        }
    }

    private func info(_ descriptor: AppModelInstallDescriptor) -> some View {
        let state = stored(descriptor)
        let storedLabel = switch state {
        case _ where state != .none && upgrade(descriptor) != nil: "Downloaded, needs the update"
        case .installed: "Downloaded"
        case .partial: "Part-downloaded"
        case .none: "Not downloaded"
        }
        return ModelInfoView(
            descriptor: descriptor,
            storedLabel: storedLabel,
            deletion: state == .none ? nil : .init(
                isEnabled: canDelete(descriptor),
                message: deletionMessage(descriptor),
                perform: {
                    infoModel = nil
                    start(.deleteModel(descriptor))
                }))
    }

    private func detail(_ descriptor: AppModelInstallDescriptor, _ state: Stored) -> String {
        var parts: [String] = []
        if descriptor.isCommunity { parts.append("Community") }
        switch state {
        case _ where state != .none && upgrade(descriptor) != nil:
            // The model on the phone is 1.x, which cannot run until updated.
            parts.append(hasPartialUpgrade(descriptor) ? "Update part-downloaded" : "Update needed")
        case .installed: parts.append(MetricFormat.storage(descriptor.installedBytes))
        case .partial: parts.append("Part-downloaded")
        case .none:
            parts.append(MetricFormat.storage(descriptor.approximateDownloadBytes) + " download")
        }
        if !descriptor.supportsImages { parts.append("Text only") }
        return parts.joined(separator: " · ")
    }

    /// Progress and anything in the download's way, for the model the app is
    /// on. Only that one has an installer to ask.
    @ViewBuilder
    private var downloadStatus: some View {
        if model.isInstallingModel {
            // The row's ring shows the fraction; this is the words for it.
            if let fraction = model.installProgressFraction,
               let downloaded = model.installDownloadedBytes,
               let total = model.installTotalBytes {
                HStack {
                    Text("\(MetricFormat.storage(downloaded)) of "
                         + MetricFormat.storage(total))
                    Spacer()
                    Text(model.installETAText ?? MetricFormat.percent(fraction * 100))
                }
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
            } else {
                HStack(spacing: 8) {
                    ProgressView()
                    Text(model.presentation.label)
                }
                .font(.footnote)
                .foregroundStyle(.secondary)
            }
            if let waiting = network.waitingReason {
                Label(waiting, systemImage: "wifi.exclamationmark")
                    .font(.footnote)
                    .foregroundStyle(.orange)
            }
        } else if let note = downloadNote {
            Text(note.text)
                .font(.footnote)
                .foregroundStyle(note.color)
        }
    }

    private var downloadNote: (text: String, color: Color)? {
        if case .failed(let message) = model.installState { return (message, .red) }
        if case .recoverable(let message) = model.installState { return (message, .orange) }
        if case .insufficientSpace(let requirement) = model.installReadiness {
            return ("Free \(MetricFormat.storage(requirement.shortfallBytes)) more storage "
                    + "to download it.", .orange)
        }
        if case .failed(let message) = model.installReadiness { return (message, .red) }
        if case .cancelled = model.installState { return ("Download paused.", .secondary) }
        if let reason = model.modelUpgradeReason {
            return (reason, .secondary)
        }
        // The probe's reason is the only account of a model that is present
        // but unusable.
        if case .partial(let reason) = model.installationStatus,
           !model.hasPartialModelDownload {
            return (reason, .orange)
        }
        if !model.isModelInstalled, let warning = DeviceMemory.warning {
            return (warning, .orange)
        }
        return nil
    }

    /// One download at a time, and not while a reply or a load is running.
    private func canDownload(_ descriptor: AppModelInstallDescriptor) -> Bool {
        guard !model.isInstallingModel, !model.isRunning, !model.loadState.isLoading,
              model.canSelectModel else { return false }
        if descriptor == model.installDescriptor {
            // An update unloads the model first (`start`), so a loaded model
            // does not disable it.
            if model.modelUpgradeReason != nil, model.loadState.isReady,
               case .ready = model.installReadiness {
                return model.canUnloadModel
            }
            return model.canInstallModel
        }
        return !model.loadState.isReady || model.canUnloadModel
    }

    private func canDelete(_ descriptor: AppModelInstallDescriptor) -> Bool {
        guard !isDownloading(descriptor), !model.isRunning, !model.loadState.isLoading,
              model.canSelectModel else { return false }
        return !(model.loadState.isReady && needsUnload(.deleteModel(descriptor)))
            || model.canUnloadModel
    }

    /// Asks about mobile data first: a model is about 14.6 GB.
    private func requestDownload(_ descriptor: AppModelInstallDescriptor) {
        if network.isExpensive && !network.allowsMobileData {
            pendingDownload = descriptor
        } else {
            download(descriptor, allowingMobileData: network.allowsMobileData)
        }
    }

    private func download(_ descriptor: AppModelInstallDescriptor, allowingMobileData: Bool) {
        start(.download(descriptor, allowingMobileData: allowingMobileData))
    }

    /// The models on the phone after this one in the list, wrapping round:
    /// where the app goes when the model it is on is deleted.
    private func nextDownloaded(after descriptor: AppModelInstallDescriptor)
        -> AppModelInstallDescriptor? {
        let list = model.availableModels
        guard let index = list.firstIndex(of: descriptor) else { return nil }
        return (list[(index + 1)...] + list[..<index])
            .first { ChatSession.isInstalled($0, current: model) }
    }

    /// Downloaded models that read their image pack from this one's folder.
    private func imageBorrowers(of descriptor: AppModelInstallDescriptor)
        -> [AppModelInstallDescriptor] {
        model.availableModels.filter { other in
            other != descriptor && ChatSession.isInstalled(other, current: model)
                && AppVisionPackHost.textModelDirectory(
                    for: ModelLocation.directory(named: other.directoryName))
                    .lastPathComponent == descriptor.directoryName
        }
    }

    private func deletionMessage(_ descriptor: AppModelInstallDescriptor) -> String {
        var lines = [descriptor.isCommunity
                     ? "Its download is removed and it leaves the list."
                     : "Its download is removed. It stays in the list, to download again."]
        let borrowers = imageBorrowers(of: descriptor)
        if !borrowers.isEmpty {
            lines.append(borrowers.map(\.shortName).joined(separator: " and ")
                         + " loses image support too.")
        }
        if descriptor == model.installDescriptor {
            if let next = nextDownloaded(after: descriptor) {
                lines.append("Chats continue with \(next.shortName).")
            } else {
                lines.append("No model will be left on this iPhone.")
            }
        }
        lines.append("Chats are kept.")
        return lines.joined(separator: " ")
    }

    private func delete(_ descriptor: AppModelInstallDescriptor) {
        do {
            try model.deleteModel(descriptor)
            BackgroundDownload.forget(folder: descriptor.directoryName)
            deletionError = nil
        } catch {
            deletionError = "\(descriptor.shortName) could not be deleted: \(error)"
        }
    }

    // MARK: - Harness

    private var harnessSection: some View {
        Section {
            // A button styled as a link, because opening it may first have to
            // unload the chat model.
            Button { start(.openHarness) } label: {
                HStack {
                    Text("Benchmark").foregroundStyle(.primary)
                    Spacer()
                    Image(systemName: "chevron.right")
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(.tertiary)
                }
            }
            .disabled(model.loadState.isLoading
                      || (model.loadState.isReady && !model.canUnloadModel))
        } footer: {
            Text("Measure how fast this iPhone runs the model, and help tune the "
                 + "app for it. Opening it unloads the chat model.")
        }
    }

    // MARK: - Steps that need the model unloaded

    /// Pack activation, discard and removal rename files the loaded runtime
    /// maps (`canBeginVisionCompanionOperation`), and the benchmark loads a
    /// second copy of the model. A download switches the app to another
    /// model, or updates the one in memory, and `installModel` refuses while
    /// one is unloading. Deleting the
    /// model in memory, or the one whose image pack it reads, removes files
    /// it maps. Each unloads the chat model first.
    private enum UnloadedStep {
        case activateVision, discardVision, removeVision, openHarness
        case download(AppModelInstallDescriptor, allowingMobileData: Bool)
        case deleteModel(AppModelInstallDescriptor)
    }

    private func needsUnload(_ step: UnloadedStep) -> Bool {
        switch step {
        case .deleteModel(let descriptor):
            descriptor == model.installDescriptor || model.hostsCurrentImagePack(descriptor)
        case .download(let descriptor, _):
            // An update swaps the folder the loaded model reads.
            descriptor != model.installDescriptor || model.modelUpgradeReason != nil
        case .activateVision, .discardVision, .removeVision, .openHarness:
            true
        }
    }

    /// Runs the step now, or unloads and runs it when `loadState` reaches
    /// `.notLoaded`.
    private func start(_ step: UnloadedStep) {
        guard model.loadState.isReady, needsUnload(step) else { return run(step) }
        guard model.canUnloadModel else { return }
        afterUnload = step
        model.unloadModel()
    }

    private func run(_ step: UnloadedStep) {
        switch step {
        case .activateVision: model.activateVisionPack()
        case .discardVision: model.discardVisionPackDownload()
        case .removeVision: model.removeVisionPack()
        case .openHarness: isShowingHarness = true
        case .download(let descriptor, let allowingMobileData):
            // The chat on screen stays on screen across the switch.
            ChatSession.selectModel(descriptor, in: model,
                                    openingConversation: model.history.selection)
            guard model.installDescriptor == descriptor else { return }
            BackgroundDownload.start(model, network: network,
                                     allowingMobileData: allowingMobileData)
        case .deleteModel(let descriptor):
            if descriptor == model.installDescriptor {
                // Never delete the folder the app points at: move to the next
                // model on the phone, or, with none left, to another listed one,
                // which leaves the chat showing that there is no model.
                guard let next = nextDownloaded(after: descriptor)
                        ?? model.availableModels.first(where: { $0 != descriptor })
                else { return }
                ChatSession.selectModel(next, in: model,
                                        openingConversation: model.history.selection)
                guard model.installDescriptor == next else {
                    deletionError = "\(descriptor.shortName) could not be deleted: "
                        + "the app could not switch away from it."
                    return
                }
            }
            delete(descriptor)
        }
    }

    /// The pack gate, counting the unload `start(_:)` does first: what
    /// `canBeginVisionCompanionOperation` asks, less "not loaded".
    private var canStartUnloaded: Bool {
        model.canBeginVisionCompanionOperation
            || (model.canUnloadModel && !model.isRunning && !model.isInstallingModel
                && !model.isVisionCompanionOperationInProgress)
    }

    private var harness: some View {
        BenchmarkView(model: model)
    }
}

/// A download's progress as a ring around a stop square, the App Store's
/// sign for "downloading, tap to stop". A spinner until the size is known.
private struct DownloadRing: View {
    let fraction: Double?

    var body: some View {
        ZStack {
            if let fraction {
                Circle()
                    .stroke(.tint.opacity(0.25), lineWidth: 2.5)
                Circle()
                    .trim(from: 0, to: fraction)
                    .stroke(.tint, style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .animation(.default, value: fraction)
            } else {
                ProgressView()
            }
            Image(systemName: "stop.fill")
                .font(.system(size: 8))
                .foregroundStyle(.tint)
        }
        .frame(width: 24, height: 24)
    }
}
