import Foundation
import TurboFieldfareRepackCore

public struct AppModelInstallDescriptor: Equatable, Sendable {
    public let displayName: String
    /// What a chat calls the model beside an answer and above the
    /// conversation. The full name where none shorter was given.
    public let shortName: String
    public let repoID: String
    public let revision: String
    public let sourceIndexSHA256: String
    public let approximateDownloadBytes: UInt64
    public let installedBytes: UInt64
    public let rangeStagingBytes: UInt64
    public let reserveBytes: UInt64
    /// Short stable name, and the stem of the installed folder. Only text
    /// models have one that means anything; the image pack's is unused.
    public let key: String
    /// Whether an image companion pack exists for this checkpoint.
    public let supportsImages: Bool
    /// Added from a Hugging Face link (`CommunityModelStore`) rather than one
    /// of the models this project pins and tests.
    public let isCommunity: Bool

    public init(displayName: String,
                repoID: String,
                revision: String,
                sourceIndexSHA256: String,
                approximateDownloadBytes: UInt64,
                installedBytes: UInt64,
                rangeStagingBytes: UInt64,
                reserveBytes: UInt64,
                key: String = SupportedModelSource.gemma4.key,
                supportsImages: Bool = true,
                shortName: String? = nil,
                isCommunity: Bool = false) {
        self.displayName = displayName
        self.shortName = shortName ?? displayName
        self.repoID = repoID
        self.revision = revision
        self.sourceIndexSHA256 = sourceIndexSHA256
        self.approximateDownloadBytes = approximateDownloadBytes
        self.installedBytes = installedBytes
        self.rangeStagingBytes = rangeStagingBytes
        self.reserveBytes = reserveBytes
        self.key = key
        self.supportsImages = supportsImages
        self.isCommunity = isCommunity
    }

    init(textModel model: SupportedModel) {
        self.init(displayName: model.displayName,
                  repoID: model.repoID,
                  revision: model.revision,
                  sourceIndexSHA256: model.sourceIndexSHA256,
                  approximateDownloadBytes: model.approximateDownloadBytes,
                  installedBytes: model.installedBytes,
                  rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
                  reserveBytes: SupportedModelSource.reserveBytes,
                  key: model.key,
                  // Every text model offers images: one without a vision tower
                  // borrows Gemma 4's pack (`AppVisionPackHost`). Checked on
                  // the iPhone 17 with SuperGemma 4 on 2026-09-30.
                  supportsImages: true,
                  shortName: model.shortName)
    }

    /// The folder a text model installs into, beside the others.
    public var directoryName: String { key + ".gturbo" }

    public var requiredFreeBytes: UInt64 {
        installedBytes + rangeStagingBytes + reserveBytes
    }

    public static let `default` = AppModelInstallDescriptor(
        textModel: SupportedModelSource.gemma4)

    public static let supergemma4 = AppModelInstallDescriptor(
        textModel: SupportedModelSource.supergemma4)

    /// Qwen4-35B-A3B, text only, in `qwen4.gturbo`. Since 2026-12-19
    /// (`qwen4InstallsFormatV2`) a `.gturbo` 2.0 from ISTA's pinned GGUF
    /// (`Qwen4ISTAInstall`), with ISTA's i-quant experts; the sizes are its.
    ///
    /// `repoID`, `revision` and `sourceIndexSHA256` still name the unsloth
    /// checkpoint the 1.x install was repacked from (`Qwen4DeviceInstall`,
    /// pinned 2026-12-04): the probe checks a 1.x install against them while
    /// it runs before its update, and the 2.0 install takes its small files
    /// from the same repository.
    public static let qwen4 = AppModelInstallDescriptor(
        displayName: "Qwen4 35B-A3B",
        repoID: Qwen4SupportedSource.unslothRepoID,
        revision: Qwen4SupportedSource.unslothRevision,
        sourceIndexSHA256: "2658f58b233ca512783b07a54e22af12074ddd416cf1630949bfca20b8686d05",
        approximateDownloadBytes: qwen4InstalledBytes(formatV2: qwen4InstallsFormatV2),
        installedBytes: qwen4InstalledBytes(formatV2: qwen4InstallsFormatV2),
        rangeStagingBytes: 2 * UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: SupportedModelSource.reserveBytes,
        key: qwen4Key,
        supportsImages: false,
        shortName: "Qwen4")

    /// The repacked model alone, without the routed experts: since
    /// 2026-12-13 the repack leaves the source's out and the experts are
    /// ISTA's i-quant ones (`Qwen4IQExpertSource`). The files of the
    /// iPhone 17's install, less `packed_experts/`.
    public static let qwen4RepackBytes: UInt64 = 14_572_479_487

    /// **The format 2.0 switch, on since 2026-12-19** (the migration's
    /// Phase 6, `docs/QWEN4_ISTA_MIGRATION.md`): the app installs Qwen4 as a
    /// `.gturbo` 2.0 from ISTA's GGUF (`Qwen4ISTAInstall`). A complete 1.x
    /// install stays installed and keeps running, with the update offered
    /// (`AppModelInstallationProbe.pendingUpgrade`), until the update's swap
    /// replaces it. Off, the app installs 1.x from unsloth as before; Phase 8
    /// removes that path and this switch.
    public static let qwen4InstallsFormatV2 = true

    /// What the update of a 1.x install to 2.0 downloads: the three weight
    /// files and the small ones. The experts are kept (hard-linked).
    public static var qwen4UpgradeDownloadBytes: UInt64 {
        Qwen4ISTASource.pinned.outputBytes + Qwen4ISTASource.pinned.smallFileBytes
    }

    /// The repository and revision the weights download from, for the info
    /// sheet: ISTA's GGUF for Qwen4 in format 2.0, else `repoID` and
    /// `revision`. Qwen4's `repoID` stays unsloth's, which the 1.x probe and
    /// the 2.0 small files use.
    public var weightsRepoID: String {
        isQwen4 && Self.qwen4InstallsFormatV2 ? Qwen4ISTASource.pinned.repoID : repoID
    }

    public var weightsRevision: String {
        isQwen4 && Self.qwen4InstallsFormatV2 ? Qwen4ISTASource.pinned.revision : revision
    }

    /// The whole Qwen4 folder: the repacked model (1.x) or the three weight
    /// files and the small ones (2.0), plus the i-quant experts.
    public static func qwen4InstalledBytes(formatV2: Bool) -> UInt64 {
        let ista = Qwen4ISTASource.pinned
        return (formatV2 ? ista.outputBytes + ista.smallFileBytes : qwen4RepackBytes)
            + Qwen4IQExpertSource.ista.totalFileBytes
    }

    /// The stem of `Qwen4DeviceInstall.folderName`.
    public static let qwen4Key = "qwen4"

    /// Whether the menus offer Qwen4. The iOS app runs it in process; the
    /// Mac's decode service does not load it yet.
    public static let offersQwen4: Bool = {
        #if os(iOS)
        return true
        #else
        return false
        #endif
    }()

    /// Installed and run by the Qwen4 path rather than Gemma's.
    public var isQwen4: Bool { key == Self.qwen4Key && !isCommunity }

    /// Every text model the app can install, in menu order.
    public static let textModels: [AppModelInstallDescriptor] =
        SupportedModelSource.all.map { AppModelInstallDescriptor(textModel: $0) }
            + (offersQwen4 ? [qwen4] : [])

    /// The installer for this model's folder.
    public func makeInstaller() -> any AppModelInstallerClient {
        isQwen4 ? RepackModelInstallerClient.qwen4(descriptor: self)
            : RepackModelInstallerClient(descriptor: self)
    }

    public static func textModel(key: String) -> AppModelInstallDescriptor? {
        textModels.first { $0.key == key }
    }

    /// The text model a manifest or a stored conversation names by its
    /// `modelID`, which the installer sets to the source repository.
    /// A 2.0 Qwen4 manifest names ISTA's repository, which is Qwen4 too.
    public static func textModel(modelID: String) -> AppModelInstallDescriptor? {
        textModels.first { $0.repoID == modelID || ($0.isQwen4 && modelID == Qwen4ISTASource.pinned.repoID) }
    }

    /// The name an answer is labelled with: the short name of a model this
    /// app knows, or the last part of the repository it came from.
    public static func shortName(forModelID modelID: String) -> String {
        if let known = textModel(modelID: modelID) { return known.shortName }
        return modelID.split(separator: "/").last.map(String.init) ?? modelID
    }

    public static let visionCompanion = AppModelInstallDescriptor(
        displayName: "Gemma 4 Image Support",
        repoID: "mlx-community/gemma-4-26b-a4b-it-4bit",
        revision: "0d77464eeb233a2da68ebf9d7dc4edaac7db956d",
        sourceIndexSHA256: "bf198c9f5ea6462addca1966e5dd669c407537a876e82cf06db9084c5c850b13",
        approximateDownloadBytes: 1_539_478_890,
        installedBytes: 1_144_373_248 + 4_194_304,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)
}

public struct AppModelInstallRequirement: Equatable, Sendable {
    public let probePath: String
    public let requiredBytes: UInt64
    public let availableBytes: UInt64

    public init(probePath: String = "", requiredBytes: UInt64, availableBytes: UInt64) {
        self.probePath = probePath
        self.requiredBytes = requiredBytes
        self.availableBytes = availableBytes
    }

    public var canInstall: Bool { availableBytes >= requiredBytes }

    public var shortfallBytes: UInt64 {
        requiredBytes > availableBytes ? requiredBytes - availableBytes : 0
    }
}

public enum AppModelInstallReadiness: Equatable, Sendable {
    case checking
    case ready(AppModelInstallRequirement)
    case insufficientSpace(AppModelInstallRequirement)
    case failed(String)

    public var requirement: AppModelInstallRequirement? {
        switch self {
        case .ready(let requirement), .insufficientSpace(let requirement):
            return requirement
        case .checking, .failed:
            return nil
        }
    }
}
