import Foundation
import TurboFieldfare
import TurboFieldfareRepackCore

public enum AppModelInstallationStatus: Equatable, Sendable {
    case missing
    case partial(String)
    case complete
}

public enum AppModelInstallationProbe {
    /// Whether the receipt's recorded absolute path is treated as binding.
    ///
    /// False on iOS, and not as a convenience. The OS assigns an app's data
    /// container a fresh UUID on every install, so the path a receipt records
    /// is stale by construction: a side-loaded artifact carries the Mac path it
    /// was verified at, and even a receipt regenerated on the device is void
    /// after the next install. Leaving it enabled reported a complete, correct,
    /// fully present 14.3 GB model as "Model required" — with the real reason
    /// thrown away into a `.partial` nothing displayed — which is how this was
    /// found, on the device, by hand.
    ///
    /// A named constant rather than an `#if` at the call site, per
    /// `Infrastructure/AGENTS.md`. What it relaxes is narrow: schema version
    /// and manifest digest are still enforced on both platforms, and the app
    /// loads with `.fullSha256`, so every byte is still hashed on first touch.
    /// Nothing is trusted here that was not trusted before.
    public static let receiptBindsDirectoryPath: Bool = {
        #if os(iOS)
        return false
        #else
        return true
        #endif
    }()

    /// - Parameter requiringReceiptDirectoryPath: defaults to the platform
    ///   constant. Exposed so a test can drive both branches on either
    ///   platform: `swift test` is macOS-only, so an iOS-only default would go
    ///   entirely unasserted — the same blind spot that let a hardcoded slot
    ///   count silently override `productionExpertCacheSlots`.
    /// - Parameter qwen4FormatV2: defaults to the switch
    ///   (`AppModelInstallDescriptor.qwen4InstallsFormatV2`); exposed so a
    ///   test can drive both branches.
    public static func status(
        at directory: URL,
        descriptor: AppModelInstallDescriptor = .default,
        requiringReceiptDirectoryPath: Bool = receiptBindsDirectoryPath,
        qwen4FormatV2: Bool = AppModelInstallDescriptor.qwen4InstallsFormatV2
    ) -> AppModelInstallationStatus {
        let directory = directory.standardizedFileURL
        let manifestURL = directory.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            return .missing
        }

        if descriptor.isQwen4, qwen4FormatV2 {
            return qwen4V2Status(at: directory, manifestURL: manifestURL, descriptor: descriptor,
                                 requiringReceiptDirectoryPath: requiringReceiptDirectoryPath)
        }
        if descriptor.isQwen4 {
            return qwen4Status(at: directory, manifestURL: manifestURL, descriptor: descriptor,
                               requiringReceiptDirectoryPath: requiringReceiptDirectoryPath)
        }
        do {
            let manifest = try ManifestReader.load(directoryURL: directory, expecting: .gemma4_26B_A4B)
            let expectedSource = "sha256:" + descriptor.sourceIndexSHA256
            guard manifest.sourceSnapshotHash == expectedSource else {
                return .partial("installed checkpoint does not match \(descriptor.displayName)")
            }
            let layout = directory.appendingPathComponent("packed_experts/layout.json")
            guard FileManager.default.fileExists(atPath: layout.path) else {
                return .partial("packed_experts/layout.json is missing")
            }
            let receipt = try VerifiedInstallReceiptReader.load(directoryURL: directory)
            let manifestHash = try Sha256Verifier.hashFile(at: manifestURL, chunkBytes: 65_536)
            try VerifiedInstallReceiptReader.validateManifestBinding(
                receipt,
                directoryURL: directory,
                manifestSha256: manifestHash,
                requiringDirectoryPath: requiringReceiptDirectoryPath)
            return .complete
        } catch {
            return .partial("\(error)")
        }
    }

    /// Complete once the repacked model and ISTA's i-quant experts are both
    /// in place: the experts are the default since 2026-12-13, so a folder
    /// without them is an install to finish, which adds only them.
    private static func qwen4Status(
        at directory: URL,
        manifestURL: URL,
        descriptor: AppModelInstallDescriptor,
        requiringReceiptDirectoryPath: Bool
    ) -> AppModelInstallationStatus {
        let base = qwen4BaseStatus(at: directory, manifestURL: manifestURL, descriptor: descriptor,
                                   requiringReceiptDirectoryPath: requiringReceiptDirectoryPath)
        guard base == .complete else { return base }
        return Qwen4IQExpertInstall.isInstalled(modelDirectory: directory.path)
            ? .complete : .partial("Its faster experts are not downloaded yet.")
    }

    /// What the reason says when a 1.x install waits for its upgrade to 2.0.
    /// The size is the pinned ISTA files' (24.7 GB on 2026-12-19).
    public static let qwen4UpgradeReason =
        "A one-time update to Qwen4's new format is ready. It downloads about "
        + String(format: "%.1f", Double(AppModelInstallDescriptor.qwen4UpgradeDownloadBytes) / 1e9)
        + " GB."

    /// The update a usable install waits for, if any: with the 2.0 switch on,
    /// a Qwen4 folder in format 1.x. It stays installed and loadable
    /// (`status` reads it as complete when the 1.x install is) until the
    /// update's swap replaces it. Reads only the manifest's version.
    public static func pendingUpgrade(
        at directory: URL,
        descriptor: AppModelInstallDescriptor,
        qwen4FormatV2: Bool = AppModelInstallDescriptor.qwen4InstallsFormatV2
    ) -> String? {
        guard descriptor.isQwen4, qwen4FormatV2,
              Qwen4ISTAInstall.installedState(modelDirectory: directory.standardizedFileURL.path) == .version1
        else { return nil }
        return qwen4UpgradeReason
    }

    /// With the 2.0 switch on: complete as a 2.0 folder from the pinned ISTA
    /// source, bound to its receipt, with the i-quant experts. A complete 1.x
    /// install is complete too, and keeps running until its update swaps in
    /// (`pendingUpgrade` offers the update). A 1.x folder that is not
    /// complete reads as part-downloaded: the update is what finishes it.
    private static func qwen4V2Status(
        at directory: URL,
        manifestURL: URL,
        descriptor: AppModelInstallDescriptor,
        requiringReceiptDirectoryPath: Bool
    ) -> AppModelInstallationStatus {
        switch Qwen4ISTAInstall.installedState(modelDirectory: directory.path) {
        case .absent:
            return .missing
        case .version1:
            let version1 = qwen4Status(at: directory, manifestURL: manifestURL, descriptor: descriptor,
                                       requiringReceiptDirectoryPath: requiringReceiptDirectoryPath)
            return version1 == .complete ? .complete : .partial(qwen4UpgradeReason)
        case .unrecognized:
            return .partial("The Qwen4 folder is not a complete install.")
        case .version2:
            break
        }
        do {
            let manifest = try Qwen4ISTAInstall.installedSource(modelDirectory: directory.path)
            guard manifest.sourceSnapshotHash == "sha256:" + Qwen4ISTASource.pinned.headerSHA256,
                  manifest.revision == Qwen4ISTASource.pinned.revision else {
                return .partial("installed checkpoint does not match Qwen4 35B-A3B")
            }
            let receipt = try VerifiedInstallReceiptReader.load(directoryURL: directory)
            let manifestHash = try Sha256Verifier.hashFile(at: manifestURL, chunkBytes: 65_536)
            try VerifiedInstallReceiptReader.validateManifestBinding(
                receipt,
                directoryURL: directory,
                manifestSha256: manifestHash,
                requiringDirectoryPath: requiringReceiptDirectoryPath)
            return .complete
        } catch {
            return .partial("\(error)")
        }
    }

    /// Whether the repacked model itself, without the i-quant experts, is
    /// complete: what the installer skips when it finishes an install.
    static func qwen4BaseIsComplete(at directory: URL, descriptor: AppModelInstallDescriptor) -> Bool {
        let directory = directory.standardizedFileURL
        let manifestURL = directory.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else { return false }
        return qwen4BaseStatus(at: directory, manifestURL: manifestURL, descriptor: descriptor,
                               requiringReceiptDirectoryPath: receiptBindsDirectoryPath) == .complete
    }

    private static func qwen4BaseStatus(
        at directory: URL,
        manifestURL: URL,
        descriptor: AppModelInstallDescriptor,
        requiringReceiptDirectoryPath: Bool
    ) -> AppModelInstallationStatus {
        do {
            let manifest = try Qwen4Engine.installedManifest(in: directory)
            guard manifest.sourceSnapshotHash == "sha256:" + descriptor.sourceIndexSHA256 else {
                return .partial("installed checkpoint does not match \(descriptor.displayName)")
            }
            let receipt = try VerifiedInstallReceiptReader.load(directoryURL: directory)
            let manifestHash = try Sha256Verifier.hashFile(at: manifestURL, chunkBytes: 65_536)
            try VerifiedInstallReceiptReader.validateManifestBinding(
                receipt,
                directoryURL: directory,
                manifestSha256: manifestHash,
                requiringDirectoryPath: requiringReceiptDirectoryPath)
            return .complete
        } catch {
            return .partial("\(error)")
        }
    }
}
