import Foundation
import TurboFieldfare
import TurboFieldfareFormat
@testable import TurboFieldfareAppCore
import TurboFieldfareRepackCore

/// A Qwen4 1.1 folder as phones hold it before the format 2.0 update: the
/// manifest, a receipt bound to it, and ISTA's i-quant experts, with empty
/// stand-ins for the weight files. Enough for the probe, which reads
/// metadata only; nothing here loads.
func makeCompleteQwen4Version1Install(_ tag: String) throws -> URL {
    let parent = FileManager.default.temporaryDirectory
        .appendingPathComponent("qwen4-v1-\(tag)-\(UUID().uuidString)", isDirectory: true)
    let directory = parent.appendingPathComponent("qwen4.gturbo", isDirectory: true)
    let experts = directory.appendingPathComponent(Qwen4IQExpertInstall.directoryName, isDirectory: true)
    try FileManager.default.createDirectory(at: experts, withIntermediateDirectories: true)
    try Data("{}".utf8).write(to: experts.appendingPathComponent(Qwen4IQExpertInstall.layoutFile))

    let text = try Qwen4TextConfigV1(huggingFaceConfig: qwen4ShippedConfig())
    let rows: [UInt64] = [10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141,
                          10_000_169, 10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253,
                          10_000_261, 10_000_271, 10_000_303, 10_000_339]
    let ngram = try Qwen4NgramIndexV1.make(layer: 1, embeddingDim: 128, bits: 4, groupSize: 64,
                                           rowsPerHead: rows)
    let sha = String(repeating: "ab", count: 32)
    let files: [String: GTurboManifestFileV1] = [
        "model_weights.bin": .init(size: 0, sha256: sha),
        "resident_index.json": .init(size: 0, sha256: sha),
        "ngram.bin": .init(size: ngram.fileSize, sha256: sha),
        "tokenizer/tokenizer.json": .init(size: 0, sha256: sha),
        "tokenizer/tokenizer_config.json": .init(size: 0, sha256: sha),
    ]
    let manifest = Qwen4ManifestV1(
        modelID: Qwen4SupportedSource.unslothRepoID, sourceRevision: nil,
        // The digest of unsloth's `model.safetensors.index.json`, which 1.x
        // installs record.
        sourceSnapshotHash: "sha256:2658f58b233ca512783b07a54e22af12074ddd416cf1630949bfca20b8686d05",
        text: text, quantization: Qwen4QuantizationV1(groupSize: 64), experts: nil, ngram: ngram,
        files: files)
    let manifestData = try Qwen4ManifestCodec.encode(manifest)
    try manifestData.write(to: directory.appendingPathComponent("manifest.json"))
    let receipt: [String: Any] = [
        "schemaVersion": 1,
        "manifestSha256": Sha256Verifier.hashData(manifestData),
        "modelDirectoryPath": directory.standardizedFileURL.path,
        "verificationTimestamp": "2026-12-19T00:00:00Z",
        "toolVersion": "TurboFieldfareAppCoreTests",
        "files": [:],
    ]
    try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys])
        .write(to: directory.appendingPathComponent("verified-install.json"))
    return directory
}

/// The text fields of `unsloth/Qwen4-35B-A3B-MLX-4bit`'s `config.json`.
private func qwen4ShippedConfig() throws -> Data {
    let layerTypes = (0..<40).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }
    let text: [String: Any] = [
        "attention_bias": false, "bos_token_id": 248044, "eos_token_id": 248044,
        "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
        "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048,
        "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
        "indexer_kv_heads": 1, "indexer_n_heads": 4, "layer_types": layerTypes,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128,
        "max_position_embeddings": 1_048_576, "moe_intermediate_size": 512,
        "ngram_size": 3, "ngram_vocab_size_base": 10_000_000, "num_attention_heads": 16,
        "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
        "num_key_value_heads": 2, "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2],
        "rms_norm_eps": 1e-6,
        "rope_parameters": ["mrope_interleaved": true, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10_000_000,
                            "rope_type": "default"],
        "shared_expert_intermediate_size": 512, "tie_word_embeddings": false,
        "vocab_size": 248_320,
    ]
    let root: [String: Any] = ["eos_token_id": [248046, 248044], "model_type": "qwen4_moe",
                               "tie_word_embeddings": false, "text_config": text]
    return try JSONSerialization.data(withJSONObject: root)
}
