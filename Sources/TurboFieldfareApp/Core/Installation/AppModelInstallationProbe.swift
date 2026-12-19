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
    public static func status(
        at directory: URL,
        descriptor: AppModelInstallDescriptor = .default,
        requiringReceiptDirectoryPath: Bool = receiptBindsDirectoryPath
    ) -> AppModelInstallationStatus {
        let directory = directory.standardizedFileURL
        let manifestURL = directory.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            return .missing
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

    /// What the reason says when a 1.x install waits for its upgrade to 2.0.
    /// The size is the pinned ISTA files' (24.7 GB on 2026-12-19).
    public static let qwen4UpgradeReason =
        "Qwen4 needs a one-time update to its new format before it can run. It downloads about "
        + String(format: "%.1f", Double(AppModelInstallDescriptor.qwen4UpgradeDownloadBytes) / 1e9)
        + " GB."

    /// The update an install waits for, if any: a Qwen4 folder in format
    /// 1.x, which the runtime no longer reads (`status` reads it as
    /// part-downloaded, with this as the reason). The update replaces it in
    /// place (`Qwen4ISTAInstall`). Reads only the manifest's version.
    public static func pendingUpgrade(
        at directory: URL,
        descriptor: AppModelInstallDescriptor
    ) -> String? {
        guard descriptor.isQwen4,
              Qwen4ISTAInstall.installedState(modelDirectory: directory.standardizedFileURL.path) == .version1
        else { return nil }
        return qwen4UpgradeReason
    }

    /// Complete as a 2.0 folder from the pinned ISTA source, bound to its
    /// receipt. A 1.x folder, complete or not, reads as part-downloaded with
    /// the update as its reason: the runtime refuses 1.x since 2026-12-19
    /// (the migration's Phase 8), and the update is what finishes it.
    private static func qwen4Status(
        at directory: URL,
        manifestURL: URL,
        descriptor: AppModelInstallDescriptor,
        requiringReceiptDirectoryPath: Bool
    ) -> AppModelInstallationStatus {
        switch Qwen4ISTAInstall.installedState(modelDirectory: directory.path) {
        case .absent:
            return .missing
        case .version1:
            return .partial(qwen4UpgradeReason)
        case .unrecognized:
            return .partial("The Qwen4 folder is not a complete install.")
        case .version2:
            break
        }
        do {
            let manifest = try Qwen4ISTAInstall.installedSource(modelDirectory: directory.path)
            guard manifest.sourceSnapshotHash == "sha256:" + descriptor.sourceIndexSHA256,
                  manifest.revision == descriptor.revision else {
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
