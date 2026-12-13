import CryptoKit
import Foundation
import Testing
@testable import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// An install from before 2026-12-13 (manifest 1.0, with the affine experts)
/// becomes a 1.1 one once the i-quant experts are in place.
@Suite(.serialized)
struct Qwen4AffineExpertRemovalTests {
    private struct Install {
        let root: String
        let model: String
        var manifestPath: String { model + "/manifest.json" }
        var receiptPath: String { model + "/verified-install.json" }
        var packed: String { model + "/packed_experts" }
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func receiptData(manifest: Data, for install: Install,
                                    files: [String: GTurboManifestFileV1]) throws -> Data {
        try VerifiedInstallReceiptWriter.encode(
            outputDir: install.model, manifestSha256: sha256(manifest), manifestSize: UInt64(manifest.count),
            sourceRepoID: "test/qwen4-tiny", sourceRevision: nil,
            files: files.map { .init(relativePath: $0.key, size: $0.value.size, sha256: $0.value.sha256) })
    }

    /// A repacked synthetic model, turned back into what the repack wrote
    /// before 2026-12-13: the affine experts listed and on disk, the receipt
    /// bound to that manifest.
    private static func oldInstall(withIQExperts: Bool = true) async throws -> Install {
        let root = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("qwen4-affine-removal-\(UUID().uuidString)")
        let source = root + "/source", model = root + "/qwen4.gturbo"
        try FileManager.default.createDirectory(atPath: source, withIntermediateDirectories: true)
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)
        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: Qwen4RepackOptions(
            outputDir: model, modelID: "test/qwen4-tiny", tileBytes: 4096, minFreeReserveBytes: 0))
        let install = Install(root: root, model: model)

        let current = try Qwen4ManifestCodec.decode(Data(contentsOf: URL(fileURLWithPath: install.manifestPath)))
        let text = current.text
        let parts = try Qwen4ExpertBlobV1.parts(hiddenSize: text.hiddenSize, intermediateSize: text.moeIntermediateSize,
                                                gateUpBits: 4, downBits: 5, groupSize: current.quantization.groupSize)
        let experts = Qwen4ExpertsV1(
            numLayers: text.numLayers, expertsPerLayer: text.numExperts,
            expertStride: try Qwen4ExpertBlobV1.stride(parts), hiddenSize: text.hiddenSize,
            intermediateSize: text.moeIntermediateSize, gateUpBits: 4, downBits: 5,
            groupSize: current.quantization.groupSize)
        try FileManager.default.createDirectory(atPath: install.packed, withIntermediateDirectories: true)
        var files = current.files
        for path in Qwen4ManifestV1.affineExpertFiles(experts) {
            let data = Data(path.utf8)
            try data.write(to: URL(fileURLWithPath: model + "/" + path))
            let size = path.hasSuffix(".bin") ? experts.layerFileSize : UInt64(data.count)
            files[path] = GTurboManifestFileV1(size: size, sha256: sha256(data))
        }
        let old = Qwen4ManifestV1(modelID: current.modelID, sourceRevision: current.sourceRevision,
                                  sourceSnapshotHash: current.sourceSnapshotHash, text: text,
                                  quantization: current.quantization, experts: experts,
                                  ngram: current.ngram, files: files)
        #expect(old.versionMinor == 0)
        let manifest = try Qwen4ManifestCodec.encode(old)
        try manifest.write(to: URL(fileURLWithPath: install.manifestPath))
        try receiptData(manifest: manifest, for: install, files: files)
            .write(to: URL(fileURLWithPath: install.receiptPath))

        if withIQExperts {
            let iq = model + "/" + Qwen4IQExpertInstall.directoryName
            try FileManager.default.createDirectory(atPath: iq, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: URL(fileURLWithPath: iq + "/" + Qwen4IQExpertInstall.layoutFile))
        }
        return install
    }

    /// What the app's probe checks: the manifest decodes and the receipt is
    /// bound to it, listing the same files.
    private static func expectBound(_ install: Install) throws {
        let manifestData = try Data(contentsOf: URL(fileURLWithPath: install.manifestPath))
        let manifest = try Qwen4ManifestCodec.decode(manifestData)
        let receipt = try #require(try JSONSerialization.jsonObject(
            with: Data(contentsOf: URL(fileURLWithPath: install.receiptPath))) as? [String: Any])
        #expect(receipt["manifestSha256"] as? String == sha256(manifestData))
        let files = try #require(receipt["files"] as? [String: [String: Any]])
        #expect(Set(files.keys) == Set(manifest.files.keys).union(["manifest.json"]))
        for (path, entry) in manifest.files {
            #expect(files[path]?["sha256"] as? String == entry.sha256, "\(path)")
        }
        #expect(files["manifest.json"]?["size"] as? Int == manifestData.count)
    }

    @Test func removesTheAffineExpertsAndRebindsTheReceipt() async throws {
        let install = try await Self.oldInstall()
        defer { try? FileManager.default.removeItem(atPath: install.root) }
        try Self.expectBound(install)

        #expect(try Qwen4AffineExpertRemoval.run(modelDirectory: install.model))
        let manifest = try Qwen4ManifestCodec.decode(Data(contentsOf: URL(fileURLWithPath: install.manifestPath)))
        #expect(manifest.experts == nil && manifest.versionMinor == 1)
        #expect(manifest.files.keys.allSatisfy { !$0.hasPrefix("packed_experts/") })
        #expect(!FileManager.default.fileExists(atPath: install.packed))
        #expect(FileManager.default.fileExists(atPath: install.model + "/ngram.bin"))
        try Self.expectBound(install)
        // Nothing left to do.
        #expect(try !Qwen4AffineExpertRemoval.run(modelDirectory: install.model))
    }

    @Test func aStopBetweenReceiptAndManifestIsFinished() async throws {
        let install = try await Self.oldInstall()
        defer { try? FileManager.default.removeItem(atPath: install.root) }
        // The receipt already bound to the rewritten manifest, the manifest not yet written.
        let old = try Qwen4ManifestCodec.decode(Data(contentsOf: URL(fileURLWithPath: install.manifestPath)))
        let new = old.removingAffineExperts()
        let newData = try Qwen4ManifestCodec.encode(new)
        try Self.receiptData(manifest: newData, for: install, files: new.files)
            .write(to: URL(fileURLWithPath: install.receiptPath))

        #expect(try Qwen4AffineExpertRemoval.run(modelDirectory: install.model))
        #expect(try Data(contentsOf: URL(fileURLWithPath: install.manifestPath)) == newData)
        #expect(!FileManager.default.fileExists(atPath: install.packed))
        try Self.expectBound(install)
    }

    @Test func nothingIsRemovedWithoutTheIQExperts() async throws {
        let install = try await Self.oldInstall(withIQExperts: false)
        defer { try? FileManager.default.removeItem(atPath: install.root) }
        let before = try Data(contentsOf: URL(fileURLWithPath: install.manifestPath))
        #expect(try !Qwen4AffineExpertRemoval.run(modelDirectory: install.model))
        #expect(try Data(contentsOf: URL(fileURLWithPath: install.manifestPath)) == before)
        #expect(FileManager.default.fileExists(atPath: install.packed))
    }

    @Test func aReceiptBoundToNeitherManifestIsRefused() async throws {
        let install = try await Self.oldInstall()
        defer { try? FileManager.default.removeItem(atPath: install.root) }
        try Self.receiptData(manifest: Data("other".utf8), for: install, files: [:])
            .write(to: URL(fileURLWithPath: install.receiptPath))
        #expect(throws: RepackError.self) { try Qwen4AffineExpertRemoval.run(modelDirectory: install.model) }
        #expect(FileManager.default.fileExists(atPath: install.packed))
    }

    @Test func manifestsMustSayWhetherTheyHaveAffineExperts() async throws {
        let install = try await Self.oldInstall()
        defer { try? FileManager.default.removeItem(atPath: install.root) }
        try Qwen4AffineExpertRemoval.run(modelDirectory: install.model)
        let base = try Data(contentsOf: URL(fileURLWithPath: install.manifestPath))
        func edited(minor: Int, packed: Bool) throws -> Data {
            var object = try #require(try JSONSerialization.jsonObject(with: base) as? [String: Any])
            object["versionMinor"] = minor
            if packed, var files = object["files"] as? [String: Any] {
                files["packed_experts/layer_00.bin"] = ["size": 1, "sha256": String(repeating: "0", count: 64)]
                object["files"] = files
            }
            return try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        }
        #expect(try Qwen4ManifestCodec.decode(edited(minor: 1, packed: false)).experts == nil)
        // 1.1 may not list affine expert files it does not describe, and 1.0 must describe them.
        #expect(throws: GTurboFormatError.self) { try Qwen4ManifestCodec.decode(edited(minor: 1, packed: true)) }
        #expect(throws: GTurboFormatError.self) { try Qwen4ManifestCodec.decode(edited(minor: 0, packed: false)) }
    }
}
