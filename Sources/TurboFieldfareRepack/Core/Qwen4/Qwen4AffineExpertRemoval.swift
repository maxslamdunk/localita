import Foundation
import TurboFieldfareFormat

/// Removes the affine routed experts from a Qwen4 install made before
/// 2026-12-13 (manifest 1.0), once ISTA's i-quant experts are in place:
/// the runtime reads only those since then, and the affine ones are
/// 18.13 GiB nobody reads.
///
/// The manifest and its receipt are rewritten without `packed_experts/`,
/// then the folder is deleted. The receipt goes first and is bound to the new
/// manifest, so a stop between the two leaves a manifest whose rewrite the
/// receipt already names; running this again finishes it. Until then the
/// install reads as part-downloaded, and the installer runs this first.
public enum Qwen4AffineExpertRemoval {
    static let receiptFile = "verified-install.json"

    /// Returns whether anything changed. Does nothing unless the i-quant
    /// experts are installed and the directory holds a Qwen4 1.x manifest.
    @discardableResult
    public static func run(modelDirectory: String) throws -> Bool {
        guard Qwen4IQExpertInstall.isInstalled(modelDirectory: modelDirectory) else { return false }
        let manifestPath = (modelDirectory as NSString).appendingPathComponent(Qwen4FormatV1.manifestFile)
        guard try Posix.entryKind(manifestPath) == .regular else { return false }
        var changed = false

        let manifestData = try readSmall(manifestPath)
        // A 2.0 install never had affine experts.
        guard (try? Qwen4FormatDetection.versionMajor(manifestData: manifestData)) != Qwen4FormatV2.versionMajor else {
            return false
        }
        let manifest: Qwen4ManifestV1
        do { manifest = try Qwen4ManifestCodec.decode(manifestData) }
        catch { throw RepackError.installStateCorrupt(path: manifestPath, detail: "\(error)") }
        if manifest.experts != nil {
            let newManifest: Data
            do { newManifest = try Qwen4ManifestCodec.encode(manifest.removingAffineExperts()) }
            catch { throw RepackError.configurationInvalid(detail: "\(error)") }
            let newSHA = sha256(newManifest)
            let receiptPath = (modelDirectory as NSString).appendingPathComponent(receiptFile)
            let receiptData = try readSmall(receiptPath)
            guard var receipt = try JSONSerialization.jsonObject(with: receiptData) as? [String: Any],
                  let bound = receipt["manifestSha256"] as? String,
                  var files = receipt["files"] as? [String: Any] else {
                throw RepackError.installStateCorrupt(path: receiptPath, detail: "not a receipt")
            }
            if bound.lowercased() != newSHA {
                guard bound.lowercased() == sha256(manifestData) else {
                    throw RepackError.installStateCorrupt(path: receiptPath,
                                                          detail: "bound to neither manifest")
                }
                files = files.filter { !$0.key.hasPrefix(Qwen4FormatV1.packedExpertsDirectory + "/") }
                files[Qwen4FormatV1.manifestFile] = ["size": newManifest.count, "sha256": newSHA]
                receipt["files"] = files
                receipt["manifestSha256"] = newSHA
                let data = try JSONSerialization.data(
                    withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
                try Posix.atomicWrite(data, to: receiptPath, durableIn: modelDirectory)
            }
            try Posix.atomicWrite(newManifest, to: manifestPath, durableIn: modelDirectory)
            changed = true
        }

        let packed = (modelDirectory as NSString).appendingPathComponent(Qwen4FormatV1.packedExpertsDirectory)
        if try Posix.entryKind(packed) != .absent {
            try FileManager.default.removeItem(atPath: packed)
            try Posix.fsyncDirectory(modelDirectory)
            changed = true
        }
        return changed
    }

    private static func readSmall(_ path: String) throws -> Data {
        let url = URL(fileURLWithPath: path)
        let size = try FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber
        guard let size, size.intValue <= 16 << 20 else {
            throw RepackError.installStateCorrupt(path: path, detail: "missing or over 16 MiB")
        }
        return try Data(contentsOf: url)
    }

    private static func sha256(_ data: Data) -> String {
        var stream = Sha256Stream()
        data.withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }
}
