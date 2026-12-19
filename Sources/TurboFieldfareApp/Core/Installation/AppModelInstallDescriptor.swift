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

    /// Qwen4-35B-A3B, text only, in `qwen4.gturbo`: a `.gturbo` 2.0 from
    /// ISTA's pinned GGUF (`Qwen4ISTAInstall`), with ISTA's i-quant experts.
    /// `repoID`, `revision` and `sourceIndexSHA256` are that source's (its
    /// header digest is what a 2.0 manifest records as its snapshot); the
    /// small files come from unsloth's repository
    /// (`Qwen4ISTASource.smallFileRepoID`). An install in format 1.x, which
    /// was repacked from unsloth's MLX build until 2026-12-19, is offered the
    /// update (`AppModelInstallationProbe.pendingUpgrade`).
    public static let qwen4 = AppModelInstallDescriptor(
        displayName: "Qwen4 35B-A3B",
        repoID: Qwen4ISTASource.pinned.repoID,
        revision: Qwen4ISTASource.pinned.revision,
        sourceIndexSHA256: Qwen4ISTASource.pinned.headerSHA256,
        approximateDownloadBytes: qwen4InstalledBytes,
        installedBytes: qwen4InstalledBytes,
        rangeStagingBytes: 2 * UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: SupportedModelSource.reserveBytes,
        key: qwen4Key,
        supportsImages: false,
        shortName: "Qwen4")

    /// What the update of a 1.x install to 2.0 downloads: the three weight
    /// files and the small ones. The experts are kept (hard-linked).
    public static var qwen4UpgradeDownloadBytes: UInt64 {
        Qwen4ISTASource.pinned.outputBytes + Qwen4ISTASource.pinned.smallFileBytes
    }

    /// The whole Qwen4 folder: the three weight files, the small ones and the
    /// i-quant experts.
    public static var qwen4InstalledBytes: UInt64 {
        let ista = Qwen4ISTASource.pinned
        return ista.outputBytes + ista.smallFileBytes + Qwen4IQExpertSource.ista.totalFileBytes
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
    /// Conversations saved under Qwen4's format 1.x name unsloth's
    /// repository, which is Qwen4 too.
    public static func textModel(modelID: String) -> AppModelInstallDescriptor? {
        textModels.first {
            $0.repoID == modelID || ($0.isQwen4 && modelID == Qwen4SupportedSource.unslothRepoID)
        }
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
