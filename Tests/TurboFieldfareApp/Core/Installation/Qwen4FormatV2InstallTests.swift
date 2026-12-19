import Foundation
import Testing
@testable import TurboFieldfareAppCore
import TurboFieldfareRepackCore

/// The app side of Qwen4's format 2.0: the descriptor, how the probe reads
/// a folder, and what the disk check asks for. The installer's own
/// behaviour, including a stop at every step, is in `Qwen4ISTAInstallTests`;
/// how the app runs the update over a 1.x install is in
/// `Qwen4UpgradeAppModelTests`.
@Suite struct Qwen4FormatV2InstallTests {
    static func folder() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-v2-app-\(UUID().uuidString)", isDirectory: true)
            .appendingPathComponent("qwen4.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    static func writeManifest(_ json: String, in folder: URL) throws {
        try Data(json.utf8).write(to: folder.appendingPathComponent("manifest.json"))
    }

    @Test func newInstallsAreVersion2() {
        #expect(AppModelInstallDescriptor.qwen4.installedBytes == AppModelInstallDescriptor.qwen4InstalledBytes)
        #expect(AppModelInstallDescriptor.qwen4.approximateDownloadBytes
                == AppModelInstallDescriptor.qwen4InstalledBytes)
        // The client the app builds runs the 2.0 installer: its disk check is
        // the 2.0 one, which for an empty folder asks for every file.
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-v2-client-\(UUID().uuidString)/qwen4.gturbo")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let client = AppModelInstallDescriptor.qwen4.makeInstaller()
        let viaClient = try? client.checkInstallRequirement(outputDirectory: folder)
        let version2 = try? RepackModelInstallerClient.qwen4Requirement(outputDirectory: folder,
                                                                               descriptor: .qwen4)
        #expect(viaClient != nil && viaClient?.requiredBytes == version2?.requiredBytes)
    }

    /// The runtime refuses 1.x since 2026-12-19, so even a complete 1.x
    /// install is not installed: it reads as part-downloaded, with the
    /// update as its reason and as what finishes it.
    @Test func aCompleteVersion1InstallNeedsTheUpdate() throws {
        let folder = try makeCompleteQwen4Version1Install("probe")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        #expect(AppModelInstallationProbe.status(at: folder, descriptor: .qwen4)
                == .partial(AppModelInstallationProbe.qwen4UpgradeReason))
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .qwen4)
                == AppModelInstallationProbe.qwen4UpgradeReason)
        // Only Qwen4 is offered it.
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .default) == nil)
        // Without its experts, the same.
        try FileManager.default.removeItem(at: folder.appendingPathComponent("packed_experts_iq"))
        #expect(AppModelInstallationProbe.status(at: folder, descriptor: .qwen4)
                == .partial(AppModelInstallationProbe.qwen4UpgradeReason))
    }

    @Test func version2SizesAreTheISTAFiles() {
        let ista = Qwen4ISTASource.pinned
        #expect(ista.outputBytes == 1_873_690_624 + 1_017_118_720 + 21_760_487_424)
        #expect(AppModelInstallDescriptor.qwen4InstalledBytes
                == ista.outputBytes + ista.smallFileBytes + Qwen4IQExpertSource.ista.totalFileBytes)
    }

    @Test func aVersion1ManifestAloneIsPartDownloaded() throws {
        let folder = try Self.folder()
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        try Self.writeManifest(#"{"magic":"GTURBO","format":"qwen4","versionMajor":1,"versionMinor":1}"#,
                               in: folder)
        // A 1.x manifest alone is not a usable install: part-downloaded,
        // with the update as what finishes it.
        #expect(AppModelInstallationProbe.status(at: folder, descriptor: .qwen4)
                == .partial(AppModelInstallationProbe.qwen4UpgradeReason))
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .qwen4) != nil)
    }

    @Test func otherFoldersAreMissingOrIncomplete() throws {
        let folder = try Self.folder()
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        #expect(AppModelInstallationProbe.status(
            at: folder.appendingPathComponent("absent"), descriptor: .qwen4) == .missing)
        try Self.writeManifest(#"{"magic":"GTURBO","format":"qwen4","versionMajor":2,"versionMinor":0}"#,
                               in: folder)
        guard case .partial = AppModelInstallationProbe.status(at: folder, descriptor: .qwen4) else {
            Issue.record("a 2.0 manifest that does not decode is not complete")
            return
        }
    }

    @Test func theDiskCheckCountsTheUpgradeAndSkipsLinkedExperts() throws {
        let folder = try Self.folder()
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let ista = Qwen4ISTASource.pinned, iq = Qwen4IQExpertSource.ista
        let scratch = ista.smallFileBytes + ista.splits[0].dataOffset + 2 * Qwen4ISTAInstall.defaultWindowBytes
            + Qwen4IQExpertInstall.stagingBytes(source: iq)
        let reserve = AppModelInstallDescriptor.qwen4.reserveBytes

        // Fresh: the weight files and the experts.
        let fresh = try RepackModelInstallerClient.qwen4Requirement(outputDirectory: folder,
                                                                           descriptor: .qwen4)
        #expect(fresh.requiredBytes == ista.outputBytes + iq.totalFileBytes + scratch + reserve)

        // Over a 1.x install with the experts: they are linked, not fetched.
        try Self.writeManifest(#"{"magic":"GTURBO","format":"qwen4","versionMajor":1,"versionMinor":1}"#,
                               in: folder)
        let experts = folder.appendingPathComponent("packed_experts_iq", isDirectory: true)
        try FileManager.default.createDirectory(at: experts, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: experts.appendingPathComponent("iq_layout.json"))
        let upgrade = try RepackModelInstallerClient.qwen4Requirement(outputDirectory: folder,
                                                                             descriptor: .qwen4)
        #expect(upgrade.requiredBytes == ista.outputBytes + scratch + reserve)
        // The download is about 24.7 GB, as the upgrade's message says.
        #expect((24_600_000_000...24_800_000_000).contains(ista.outputBytes + ista.smallFileBytes))
    }

    /// The descriptor names ISTA's source, which the info sheet shows and the
    /// probe checks a 2.0 manifest against.
    @Test func theDescriptorNamesISTAsSourceAndTheUpdateSize() {
        let ista = Qwen4ISTASource.pinned
        #expect(AppModelInstallDescriptor.qwen4.repoID == ista.repoID)
        #expect(AppModelInstallDescriptor.qwen4.revision == ista.revision)
        #expect(AppModelInstallDescriptor.qwen4.sourceIndexSHA256 == ista.headerSHA256)
        #expect(AppModelInstallDescriptor.qwen4UpgradeDownloadBytes == ista.outputBytes + ista.smallFileBytes)
        #expect(AppModelInstallationProbe.qwen4UpgradeReason.contains(
            "about \(String(format: "%.1f", Double(AppModelInstallDescriptor.qwen4UpgradeDownloadBytes) / 1e9)) GB"))
    }

    /// A 2.0 manifest names ISTA's repository; a conversation saved under
    /// 1.x names unsloth's. Both are Qwen4.
    @Test func bothFormatsModelIDsNameQwen4() {
        let expected = AppModelInstallDescriptor.offersQwen4 ? "qwen4" : nil
        #expect(AppModelInstallDescriptor.textModel(modelID: Qwen4ISTASource.pinned.repoID)?.key == expected)
        #expect(AppModelInstallDescriptor.textModel(modelID: Qwen4SupportedSource.unslothRepoID)?.key == expected)
    }
}
