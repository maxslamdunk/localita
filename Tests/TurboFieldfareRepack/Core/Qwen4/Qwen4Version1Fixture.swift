import CryptoKit
import Foundation
@testable import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// A Qwen4 format 1.1 folder as the unsloth repack wrote it, without the
/// repacker (removed on 2026-12-19): a manifest that validates, its receipt,
/// and the files it lists, with pseudo-random stand-ins for the weights. The
/// tokenizer files are the fixture's small files, so an upgrade can reuse
/// them. Only metadata is real; nothing here loads.
enum Qwen4Version1Fixture {
    static let modelID = "test/qwen4-tiny"

    /// Writes the folder at `model` (created) and returns its manifest.
    @discardableResult
    static func write(to model: String) throws -> Qwen4ManifestV1 {
        let text = try Qwen4TextConfigV1(huggingFaceConfig: Qwen4ISTAFixture.config())
        let embeddingDim = text.pleEmbedDim / text.ngramHeadCount
        let ngram = try Qwen4NgramIndexV1.make(
            layer: text.pleLayerIndex!, embeddingDim: embeddingDim, bits: 4, groupSize: embeddingDim,
            rowsPerHead: (0..<text.ngramHeadCount).map { UInt64(101 + 2 * $0) })
        let contents: [String: Data] = [
            Qwen4FormatV1.residentWeightsFile: Qwen4FixtureData.bytes(seed: "v1-weights", count: 8192),
            Qwen4FormatV1.residentIndexFile: Data(#"{"tensors":[]}"#.utf8),
            Qwen4FormatV1.ngramFile: Qwen4FixtureData.bytes(seed: "v1-ngram", count: Int(ngram.fileSize)),
            "tokenizer/tokenizer.json": Qwen4FixtureData.tokenizerJSON,
            "tokenizer/tokenizer_config.json": Qwen4FixtureData.tokenizerConfigJSON,
            "tokenizer/chat_template.jinja": Qwen4FixtureData.chatTemplate,
        ]
        try FileManager.default.createDirectory(atPath: model + "/tokenizer", withIntermediateDirectories: true)
        var files: [String: GTurboManifestFileV1] = [:]
        for (path, data) in contents {
            try data.write(to: URL(fileURLWithPath: model + "/" + path))
            files[path] = GTurboManifestFileV1(size: UInt64(data.count), sha256: sha256(data))
        }
        let manifest = Qwen4ManifestV1(
            modelID: modelID, sourceRevision: nil, sourceSnapshotHash: "sha256:" + String(repeating: "cd", count: 32),
            text: text, quantization: Qwen4QuantizationV1(groupSize: embeddingDim), experts: nil,
            ngram: ngram, files: files)
        let manifestData = try Qwen4ManifestCodec.encode(manifest)
        try manifestData.write(to: URL(fileURLWithPath: model + "/" + Qwen4FormatV1.manifestFile))
        try VerifiedInstallReceiptWriter.encode(
            outputDir: model, manifestSha256: sha256(manifestData), manifestSize: UInt64(manifestData.count),
            sourceRepoID: modelID, sourceRevision: nil,
            files: files.map { .init(relativePath: $0.key, size: $0.value.size, sha256: $0.value.sha256) })
            .write(to: URL(fileURLWithPath: model + "/verified-install.json"))
        return manifest
    }

    static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
