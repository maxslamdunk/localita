import Foundation
import Testing
@testable import TurboFieldfareFormat

private enum Qwen4FormatFixture {
    static let sha = String(repeating: "ab", count: 32)

    /// The text fields of `unsloth/Qwen4-35B-A3B-MLX-4bit`'s `config.json`.
    static func shippedConfig() -> Data {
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
        return try! JSONSerialization.data(withJSONObject: root)
    }

    static func shippedRows() -> [UInt64] {
        [10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
         10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
         10_000_303, 10_000_339]
    }

    static func manifest(mutateFiles: (inout [String: GTurboManifestFileV1]) -> Void = { _ in })
        throws -> Qwen4ManifestV1 {
        let text = try Qwen4TextConfigV1(huggingFaceConfig: shippedConfig())
        let parts = try Qwen4ExpertBlobV1.parts(hiddenSize: 2048, intermediateSize: 512,
                                                gateUpBits: 4, downBits: 5, groupSize: 64)
        let experts = Qwen4ExpertsV1(numLayers: 40, expertsPerLayer: 256,
                                     expertStride: try Qwen4ExpertBlobV1.stride(parts),
                                     hiddenSize: 2048, intermediateSize: 512,
                                     gateUpBits: 4, downBits: 5, groupSize: 64)
        let ngram = try Qwen4NgramIndexV1.make(layer: 1, embeddingDim: 128, bits: 4, groupSize: 64,
                                               rowsPerHead: shippedRows())
        var files: [String: GTurboManifestFileV1] = [
            "model_weights.bin": .init(size: 3_031_531_520, sha256: sha),
            "resident_index.json": .init(size: 400_000, sha256: sha),
            "ngram.bin": .init(size: ngram.fileSize, sha256: sha),
            "packed_experts/layout.json": .init(size: 9_000_000, sha256: sha),
            "tokenizer/tokenizer.json": .init(size: 19_989_317, sha256: sha),
            "tokenizer/tokenizer_config.json": .init(size: 2679, sha256: sha),
        ]
        for layer in 0..<40 {
            files[Qwen4FormatV1.layerFilePath(layer)] = .init(size: experts.layerFileSize, sha256: sha)
        }
        mutateFiles(&files)
        return Qwen4ManifestV1(modelID: "unsloth/Qwen4-35B-A3B-MLX-4bit", sourceRevision: nil,
                               sourceSnapshotHash: "sha256:" + sha, text: text,
                               quantization: Qwen4QuantizationV1(groupSize: 64),
                               experts: experts, ngram: ngram, files: files)
    }
}

@Suite struct Qwen4FormatTests {
    @Test func expertBlobMatchesTheSpecTableAtShippedDimensions() throws {
        let parts = try Qwen4ExpertBlobV1.parts(hiddenSize: 2048, intermediateSize: 512,
                                                gateUpBits: 4, downBits: 5, groupSize: 64)
        let table = parts.map { [$0.layoutKey, "\($0.offset)", "\($0.size)", $0.dtype, "\($0.shape)"] }
        #expect(table == [
            ["gate_proj", "0", "524288", "U32", "[512, 256]"],
            ["gate_proj_scales", "524288", "32768", "BF16", "[512, 32]"],
            ["gate_proj_biases", "557056", "32768", "BF16", "[512, 32]"],
            ["up_proj", "589824", "524288", "U32", "[512, 256]"],
            ["up_proj_scales", "1114112", "32768", "BF16", "[512, 32]"],
            ["up_proj_biases", "1146880", "32768", "BF16", "[512, 32]"],
            ["down_proj", "1179648", "655360", "U32", "[2048, 80]"],
            ["down_proj_scales", "1835008", "32768", "BF16", "[2048, 8]"],
            ["down_proj_biases", "1867776", "32768", "BF16", "[2048, 8]"],
        ])
        #expect(parts.map(\.bits) == [4, 4, 4, 4, 4, 4, 5, 5, 5])
        #expect(parts.allSatisfy { $0.offset % 4 == 0 })
        #expect(Qwen4ExpertBlobV1.rawBytes(parts) == 1_900_544)
        #expect(try Qwen4ExpertBlobV1.stride(parts) == 1_900_544)

        let layout = try Qwen4ExpertBlobV1.layout(numLayers: 2, expertsPerLayer: 3, parts: parts)
        let decoded = try GTurboPackedExpertsLayoutCodec.decode(GTurboPackedExpertsLayoutCodec.encode(layout))
        try Qwen4ExpertBlobV1.validate(layout: decoded, parts: parts)
        #expect(decoded.layers[1].file == "layer_01.bin")
        #expect(decoded.layers[1].experts[2].offset == 2 * 1_900_544)
        // A layout with other parts is not a Qwen4 layout.
        let other = try Qwen4ExpertBlobV1.parts(hiddenSize: 2048, intermediateSize: 512,
                                                gateUpBits: 4, downBits: 4, groupSize: 64)
        #expect(throws: GTurboFormatError.self) { try Qwen4ExpertBlobV1.validate(layout: decoded, parts: other) }
    }

    @Test func smallBlobPadsToSixteenKilobytes() throws {
        let parts = try Qwen4ExpertBlobV1.parts(hiddenSize: 128, intermediateSize: 64,
                                                gateUpBits: 4, downBits: 5, groupSize: 64)
        #expect(Qwen4ExpertBlobV1.rawBytes(parts) == 14_848)
        #expect(try Qwen4ExpertBlobV1.stride(parts) == 16_384)
        #expect(throws: GTurboFormatError.self) {
            _ = try Qwen4ExpertBlobV1.parts(hiddenSize: 100, intermediateSize: 64,
                                            gateUpBits: 4, downBits: 5, groupSize: 64)
        }
    }

    @Test func ngramIndexUsesSeventyTwoByteRecords() throws {
        let index = try Qwen4NgramIndexV1.make(layer: 1, embeddingDim: 128, bits: 4, groupSize: 64,
                                               rowsPerHead: Qwen4FormatFixture.shippedRows())
        #expect(index.recordBytes == 72)
        #expect([index.weightOffset, index.weightBytes, index.scalesOffset, index.scalesBytes,
                 index.biasesOffset, index.biasesBytes] == [0, 64, 64, 4, 68, 4])
        #expect(index.heads.count == 16)
        #expect(index.heads[0].fileOffset == 0)
        #expect(index.heads[1].fileOffset == (10_000_019 * 72 + 16_383) / 16_384 * 16_384)
        #expect(index.heads.allSatisfy { $0.fileOffset % 16_384 == 0 && $0.size == $0.rows * 72 })
        #expect(index.recordOffset(head: 1, row: 3) == index.heads[1].fileOffset + 216)
        #expect(index.recordOffset(head: 1, row: 10_000_079) == nil)
        #expect(index.recordOffset(head: 16, row: 0) == nil)
        let payload = Qwen4FormatFixture.shippedRows().reduce(0, +) * 72
        #expect(payload == 11_520_222_192)
        #expect(index.fileSize >= payload && index.fileSize - payload < 16 * 16_384)
    }

    @Test func textConfigReadsTheShippedConfig() throws {
        let text = try Qwen4TextConfigV1(huggingFaceConfig: Qwen4FormatFixture.shippedConfig())
        #expect(text.numLayers == 40 && text.hiddenSize == 2048 && text.vocabSize == 248_320)
        #expect(text.layerTypes.enumerated().allSatisfy {
            ($0.element == "full_attention") == ($0.offset % 4 == 3)
        })
        #expect(text.ropeTheta == 10_000_000 && text.partialRotaryFactor == 0.25)
        #expect(text.eosTokenID == 248_044 && text.generationEosTokenIDs == [248_046, 248_044])
        #expect(text.bosTokenID == 248_044)
        #expect(text.ngramHeadCount == 16 && text.pleLayerIndex == 1)
        #expect(text.ngramSeed == 1234)
        #expect(!text.tieWordEmbeddings)
        #expect(text.hyperConnectionCount == 4 && text.hyperConnectionLowRank == 256)

        var broken = try JSONSerialization.jsonObject(with: Qwen4FormatFixture.shippedConfig()) as! [String: Any]
        var textConfig = broken["text_config"] as! [String: Any]
        textConfig["layer_types"] = ["linear_attention"]
        broken["text_config"] = textConfig
        #expect(throws: GTurboFormatError.self) {
            _ = try Qwen4TextConfigV1(huggingFaceConfig: JSONSerialization.data(withJSONObject: broken))
        }
    }

    @Test func manifestRoundTripsAndIsToldApartFromGemma() throws {
        let manifest = try Qwen4FormatFixture.manifest()
        let data = try Qwen4ManifestCodec.encode(manifest)
        #expect(try Qwen4ManifestCodec.decode(data) == manifest)
        #expect(try Qwen4FormatDetection.detect(manifestData: data) == .qwen4)
        // A Gemma reader refuses it rather than misreading it.
        #expect(throws: GTurboFormatError.self) { try GTurboManifestCodec.decode(data) }
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect(object["format"] as? String == "qwen4" && object["magic"] as? String == "GTURBO")
        #expect(object["arch"] == nil)

        let gemma = Data(#"{"magic":"GTURBO","versionMajor":1,"versionMinor":0}"#.utf8)
        #expect(try Qwen4FormatDetection.detect(manifestData: gemma) == .gemma4)
        #expect(throws: GTurboFormatError.self) {
            try Qwen4FormatDetection.detect(manifestData: Data(#"{"magic":"GTURBO","format":"llama"}"#.utf8))
        }
        #expect(throws: GTurboFormatError.self) {
            try Qwen4FormatDetection.detect(manifestData: Data(#"{"magic":"NOPE"}"#.utf8))
        }
    }

    @Test func manifestValidationRejectsInconsistentFiles() throws {
        let cases: [(String, (inout [String: GTurboManifestFileV1]) -> Void)] = [
            ("short layer file", { $0["packed_experts/layer_07.bin"] = .init(size: 1, sha256: Qwen4FormatFixture.sha) }),
            ("missing ngram", { $0["ngram.bin"] = nil }),
            ("missing tokenizer", { $0["tokenizer/tokenizer.json"] = nil }),
            ("uppercase sha", { $0["model_weights.bin"] = .init(size: 1, sha256: String(repeating: "AB", count: 32)) }),
            ("reserved name", { $0["manifest.json"] = .init(size: 1, sha256: Qwen4FormatFixture.sha) }),
            ("unsafe path", { $0["../escape"] = .init(size: 1, sha256: Qwen4FormatFixture.sha) }),
        ]
        for (label, mutate) in cases {
            let manifest = try Qwen4FormatFixture.manifest(mutateFiles: mutate)
            #expect(throws: GTurboFormatError.self, "\(label)") { try Qwen4ManifestCodec.encode(manifest) }
        }
    }

    @Test func residentIndexValidatesAlignmentOrderAndQuantization() throws {
        func entry(_ name: String, _ offset: UInt64, bits: Int? = 8, group: Int? = 64) -> Qwen4ResidentTensorV1 {
            Qwen4ResidentTensorV1(name: name, offset: offset, size: 260 * 512 * 4, dtype: "U32",
                                  shape: [260, 512], bits: bits, groupSize: group)
        }
        let valid = Qwen4ResidentIndexV1(size: 3 * 16_384 * 33, tensors: [
            entry("a.weight", 0),
            Qwen4ResidentTensorV1(name: "n.weight", offset: 16_384 * 33, size: 16, dtype: "BF16",
                                  shape: [8], bits: nil, groupSize: nil),
        ])
        let decoded = try Qwen4ResidentIndexCodec.decode(Qwen4ResidentIndexCodec.encode(valid))
        #expect(decoded == valid)
        #expect(decoded.byName()["n.weight"]?.dtype == "BF16")

        let invalid: [Qwen4ResidentIndexV1] = [
            .init(size: 16_384 * 66, tensors: [entry("a.weight", 4096)]),
            .init(size: 16_384 * 66, tensors: [entry("a.weight", 0), entry("b.weight", 16_384)]),
            .init(size: 16_384 * 66, tensors: [entry("a.weight", 0, bits: 8, group: nil)]),
            .init(size: 16_384 * 66, tensors: [entry("a.weight", 0), entry("a.weight", 16_384 * 33)]),
            .init(size: 16_384 * 32, tensors: [entry("a.weight", 0)]),
            .init(size: 16_384 * 33, tensors: [Qwen4ResidentTensorV1(
                name: "x", offset: 0, size: 10, dtype: "BF16", shape: [8], bits: nil, groupSize: nil)]),
        ]
        for index in invalid {
            #expect(throws: GTurboFormatError.self) { try Qwen4ResidentIndexCodec.validate(index) }
        }
    }
}
