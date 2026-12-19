import Foundation
import Testing
@testable import TurboFieldfareAppCore
import TurboFieldfareRepackCore

/// The app side of Qwen4's format 2.0: the switch, how the probe reads a
/// folder with it on, and what the disk check asks for. The installer's own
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
        #expect(AppModelInstallDescriptor.qwen4InstallsFormatV2)
        #expect(AppModelInstallDescriptor.qwen4.installedBytes
                == AppModelInstallDescriptor.qwen4InstalledBytes(formatV2: true))
        #expect(AppModelInstallDescriptor.qwen4.approximateDownloadBytes
                == AppModelInstallDescriptor.qwen4InstalledBytes(formatV2: true))
        // The client the app builds runs the 2.0 installer: its disk check is
        // the 2.0 one, which for an empty folder asks for every file.
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-v2-client-\(UUID().uuidString)/qwen4.gturbo")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        let client = AppModelInstallDescriptor.qwen4.makeInstaller()
        let viaClient = try? client.checkInstallRequirement(outputDirectory: folder)
        let version2 = try? RepackModelInstallerClient.qwen4FormatV2Requirement(outputDirectory: folder,
                                                                               descriptor: .qwen4)
        #expect(viaClient != nil && viaClient?.requiredBytes == version2?.requiredBytes)
    }

    @Test func aCompleteVersion1InstallStaysInstalledWithTheUpdateOffered() throws {
        let folder = try makeCompleteQwen4Version1Install("probe")
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        #expect(AppModelInstallationProbe.status(at: folder, descriptor: .qwen4, qwen4FormatV2: true) == .complete)
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .qwen4, qwen4FormatV2: true)
                == AppModelInstallationProbe.qwen4UpgradeReason)
        // Off, the same folder is complete and nothing is offered.
        #expect(AppModelInstallationProbe.status(at: folder, descriptor: .qwen4, qwen4FormatV2: false) == .complete)
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .qwen4, qwen4FormatV2: false) == nil)
        // Only Qwen4 is offered it.
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .default, qwen4FormatV2: true) == nil)
        // Without its experts, the 1.x install is not usable: the update
        // finishes it.
        try FileManager.default.removeItem(at: folder.appendingPathComponent("packed_experts_iq"))
        #expect(AppModelInstallationProbe.status(at: folder, descriptor: .qwen4, qwen4FormatV2: true)
                == .partial(AppModelInstallationProbe.qwen4UpgradeReason))
    }

    @Test func version2SizesAreTheISTAFiles() {
        let ista = Qwen4ISTASource.pinned
        #expect(ista.outputBytes == 1_873_690_624 + 1_017_118_720 + 21_760_487_424)
        #expect(AppModelInstallDescriptor.qwen4InstalledBytes(formatV2: true)
                == ista.outputBytes + ista.smallFileBytes + Qwen4IQExpertSource.ista.totalFileBytes)
    }

    @Test func withTheSwitchOnAVersion1ManifestAloneIsPartDownloaded() throws {
        let folder = try Self.folder()
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        try Self.writeManifest(#"{"magic":"GTURBO","format":"qwen4","versionMajor":1,"versionMinor":1}"#,
                               in: folder)
        // A 1.x manifest alone is not a usable install: part-downloaded,
        // with the update as what finishes it.
        let on = AppModelInstallationProbe.status(at: folder, descriptor: .qwen4, qwen4FormatV2: true)
        #expect(on == .partial(AppModelInstallationProbe.qwen4UpgradeReason))
        #expect(AppModelInstallationProbe.pendingUpgrade(at: folder, descriptor: .qwen4, qwen4FormatV2: true) != nil)
        // Off, the same folder goes down the 1.x path (and is not complete
        // here, since it is only a manifest stub).
        let off = AppModelInstallationProbe.status(at: folder, descriptor: .qwen4, qwen4FormatV2: false)
        #expect(off != .complete && off != on)
    }

    @Test func withTheSwitchOnOtherFoldersAreMissingOrIncomplete() throws {
        let folder = try Self.folder()
        defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
        #expect(AppModelInstallationProbe.status(
            at: folder.appendingPathComponent("absent"), descriptor: .qwen4, qwen4FormatV2: true) == .missing)
        try Self.writeManifest(#"{"magic":"GTURBO","format":"qwen4","versionMajor":2,"versionMinor":0}"#,
                               in: folder)
        guard case .partial = AppModelInstallationProbe.status(at: folder, descriptor: .qwen4,
                                                               qwen4FormatV2: true) else {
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
        let fresh = try RepackModelInstallerClient.qwen4FormatV2Requirement(outputDirectory: folder,
                                                                           descriptor: .qwen4)
        #expect(fresh.requiredBytes == ista.outputBytes + iq.totalFileBytes + scratch + reserve)

        // Over a 1.x install with the experts: they are linked, not fetched.
        try Self.writeManifest(#"{"magic":"GTURBO","format":"qwen4","versionMajor":1,"versionMinor":1}"#,
                               in: folder)
        let experts = folder.appendingPathComponent("packed_experts_iq", isDirectory: true)
        try FileManager.default.createDirectory(at: experts, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: experts.appendingPathComponent("iq_layout.json"))
        let upgrade = try RepackModelInstallerClient.qwen4FormatV2Requirement(outputDirectory: folder,
                                                                             descriptor: .qwen4)
        #expect(upgrade.requiredBytes == ista.outputBytes + scratch + reserve)
        // The download is about 24.7 GB, as the upgrade's message says.
        #expect((24_600_000_000...24_800_000_000).contains(ista.outputBytes + ista.smallFileBytes))
    }

    @Test func theInfoSheetNamesISTAsRepositoryAndTheUpdateSize() {
        let ista = Qwen4ISTASource.pinned
        #expect(AppModelInstallDescriptor.qwen4.weightsRepoID == ista.repoID)
        #expect(AppModelInstallDescriptor.qwen4.weightsRevision == ista.revision)
        #expect(AppModelInstallDescriptor.default.weightsRepoID == AppModelInstallDescriptor.default.repoID)
        #expect(AppModelInstallDescriptor.qwen4UpgradeDownloadBytes == ista.outputBytes + ista.smallFileBytes)
        #expect(AppModelInstallationProbe.qwen4UpgradeReason.contains(
            "about \(String(format: "%.1f", Double(AppModelInstallDescriptor.qwen4UpgradeDownloadBytes) / 1e9)) GB"))
    }

    @Test func aVersion2ManifestNamesQwen4() {
        let found = AppModelInstallDescriptor.textModel(modelID: Qwen4ISTASource.pinned.repoID)
        #expect(found?.key == (AppModelInstallDescriptor.offersQwen4 ? "qwen4" : nil))
    }
}
