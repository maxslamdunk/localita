import Foundation
import Testing
import TurboFieldfareRepackCore
@testable import TurboFieldfareAppCore

/// The app over a complete Qwen4 1.x install, which the runtime refuses
/// since 2026-12-19: the model is not installed and does not load, the
/// update is offered as what finishes it, and no stop, failure or short disk
/// takes the 1.x folder away. The installer's own crash safety, at every
/// step, is in `Qwen4ISTAInstallTests`.
@MainActor
@Suite struct Qwen4UpgradeAppModelTests {
    static func model(_ folder: URL, installer: MockModelInstallerClient) -> AppModel {
        AppModel(modelDirectory: folder, client: MockLifecycleInferenceClient(), installer: installer)
    }

    static func waitUntil(_ predicate: @escaping @MainActor () -> Bool) async throws {
        for _ in 0..<400 {
            if predicate() { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        Issue.record("timed out waiting for condition")
    }

    @Test func version1NeedsTheUpdate() throws {
        let folder = try makeCompleteQwen4Version1Install("offer")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let model = Self.model(folder, installer: MockModelInstallerClient(descriptor: .qwen4))

        #expect(!model.isModelInstalled && model.requiresModelInstallation)
        #expect(!model.canLoadModel)
        #expect(model.installationStatus == .partial(AppModelInstallationProbe.qwen4UpgradeReason))
        #expect(model.modelUpgradeReason == AppModelInstallationProbe.qwen4UpgradeReason)
        #expect(model.needsModelDownload)
        #expect(model.canInstallModel)
    }

    @Test func aGemmaInstallIsOfferedNoUpdate() throws {
        let folder = try makeCompleteModelInstall("no-offer")
        defer { try? FileManager.default.removeItem(at: folder) }
        let model = Self.model(folder, installer: MockModelInstallerClient())
        #expect(model.modelUpgradeReason == nil && !model.needsModelDownload && !model.canInstallModel)
    }

    @Test func aShortDiskSaysSoAndChangesNothing() throws {
        let folder = try makeCompleteQwen4Version1Install("short-disk")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let before = try FileManager.default.subpathsOfDirectory(atPath: folder.path).sorted()
        let short = AppModelInstallRequirement(requiredBytes: 30_000_000_000, availableBytes: 10_000_000_000)
        let installer = MockModelInstallerClient(requirement: short, descriptor: .qwen4)
        let model = Self.model(folder, installer: installer)

        #expect(model.installReadiness == .insufficientSpace(short))
        #expect(!model.canInstallModel)
        model.installModel()
        #expect(installer.allowsExpensiveNetwork.isEmpty, "the installer was not started")
        #expect(model.installState == .idle)
        #expect(model.modelUpgradeReason != nil)
        #expect(try FileManager.default.subpathsOfDirectory(atPath: folder.path).sorted() == before)
    }

    @Test func aStoppedUpdateLeavesTheUpdateOffered() async throws {
        let folder = try makeCompleteQwen4Version1Install("stopped")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let installer = MockModelInstallerClient(
            events: [.copyingPayload(reusedBytes: 0, downloadedThisRunBytes: 1 << 30, totalBytes: 24 << 30)],
            descriptor: .qwen4, holdOpen: true)
        let model = Self.model(folder, installer: installer)

        model.installModel()
        try await Self.waitUntil {
            if case .copyingPayload = model.installState { return true }
            return false
        }
        #expect(!model.isModelInstalled && !model.canLoadModel)
        #expect(model.installDownloadedBytes == 1 << 30 && model.installTotalBytes == 24 << 30)

        model.cancelInstall()
        try await Self.waitUntil { model.installState == .cancelled }
        #expect(!model.canLoadModel)
        #expect(model.modelUpgradeReason != nil && model.canInstallModel)
    }

    @Test func aFailedUpdateLeavesTheUpdateOffered() async throws {
        let folder = try makeCompleteQwen4Version1Install("failed")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let installer = MockModelInstallerClient(
            failure: RepackError.configurationInvalid(detail: "network went away"), descriptor: .qwen4)
        let model = Self.model(folder, installer: installer)

        model.installModel()
        try await Self.waitUntil {
            switch model.installState {
            case .failed, .recoverable: return true
            default: return false
            }
        }
        #expect(!model.canLoadModel)
        #expect(model.modelUpgradeReason != nil && model.needsModelDownload)
    }

    /// The update reports itself finished only once the folder is 2.0: an
    /// installer that ends on a folder still in 1.x has not updated it.
    @Test func anUpdateThatLeavesVersion1IsNotFinished() async throws {
        let folder = try makeCompleteQwen4Version1Install("not-finished")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let installer = MockModelInstallerClient(events: [.installed(folder)], descriptor: .qwen4)
        let model = Self.model(folder, installer: installer)

        model.installModel()
        try await Self.waitUntil {
            switch model.installState {
            case .failed, .recoverable, .installed: return true
            default: return false
            }
        }
        if case .installed = model.installState { Issue.record("a 1.x folder read as an update") }
        #expect(!model.isModelInstalled && model.modelUpgradeReason != nil)
    }
}
