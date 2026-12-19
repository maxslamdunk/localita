import Foundation
@testable import TurboFieldfare
@testable import TurboFieldfareFormat
import TurboFieldfareValidationSupport

/// A synthetic Qwen4 `.gturbo` 2.0 folder at the real tensor shapes but four
/// layers (DeltaNet, DeltaNet + PLE, DeltaNet, full attention) and a 512-token
/// vocabulary: random GGUF blocks of the types ISTA's build uses, BF16
/// embedding rows, Q8_0 n-gram rows at non-packed row offsets, and sparse
/// all-zero IQ expert files (the routed experts are format 1.x's too, so they
/// contribute nothing here and the shared expert carries the MLP).
///
/// Weights are scaled so each projection keeps activations near unit size.
/// The tensors stay in memory as bytes for the CPU reference.
struct Qwen4FormatV2Fixture {
    struct Tensor {
        let name: String
        let type: Qwen4GGUFType
        /// [rows, columns], or [count] for a vector.
        let shape: [Int]
        let bytes: [UInt8]

        var rows: Int { shape.count == 2 ? shape[0] : 1 }
        var columns: Int { shape.last! }

        /// Every value as Float, row-major.
        func floats() -> [Float] {
            switch type {
            case .f32:
                return bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            case .bf16:
                return bytes.withUnsafeBytes { raw in
                    raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
                }
            default:
                let t = GGUFResidentType(rawValue: type.ggmlTypeID)!
                return bytes.withUnsafeBytes { t.dequantize($0.baseAddress!, rows: rows, cols: columns) }
            }
        }
    }

    static let numLayers = 4
    static let vocab = 512
    static let eos = 500
    static let ngramVocabBase = 50
    static let hidden = 2048
    static let width = 8192
    static let layerTypes = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    /// `ple_layer_ids` [2]: layer index 1.
    static let pleLayer = 1
    /// Unused rows before each n-gram table, so a reader that packs the
    /// tables itself, instead of taking the manifest's offsets, reads the
    /// wrong rows.
    static let ngramGapRows: UInt64 = 3

    let directory: URL
    let tensors: [String: Tensor]
    /// `token_embd.bin`, BF16 `[vocab, 2048]`.
    let embedding: [UInt8]
    /// `ngram.bin`, Q8_0 rows of 128 values.
    let ngram: [UInt8]
    let ngramIndex: Qwen4NgramIndexV2
    let config: Qwen4TextConfigV1

    subscript(_ name: String) -> Tensor { tensors[name]! }

    // MARK: Config

    static func configJSON() -> Data {
        let text: [String: Any] = [
            "attention_bias": false, "bos_token_id": eos, "eos_token_id": eos,
            "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
            "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": hidden,
            "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
            "indexer_kv_heads": 1, "indexer_n_heads": 4, "layer_types": layerTypes,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128,
            "max_position_embeddings": 1_048_576, "moe_intermediate_size": 512,
            "ngram_size": 3, "ngram_vocab_size_base": ngramVocabBase, "num_attention_heads": 16,
            "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": numLayers,
            "num_key_value_heads": 2, "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [pleLayer + 1],
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["partial_rotary_factor": 0.25, "rope_theta": 10_000_000,
                                "rope_type": "default"],
            "shared_expert_intermediate_size": 512, "tie_word_embeddings": false,
            "vocab_size": vocab,
        ]
        let root: [String: Any] = ["eos_token_id": [eos + 1, eos], "model_type": "qwen4_moe",
                                   "text_config": text]
        return try! JSONSerialization.data(withJSONObject: root)
    }

    /// The hash the runner builds for this config.
    static func hasher(_ cfg: Qwen4TextConfigV1) -> Qwen4NGramHasher {
        Qwen4NGramHasher(vocabSize: UInt64(cfg.vocabSize), eos: UInt64(cfg.eosTokenID),
                         seed: UInt64(cfg.ngramSeed), vocabSizeBase: UInt64(cfg.ngramVocabSizeBase),
                         ngramSize: cfg.ngramSize, headsPerNgram: cfg.headsPerNgram)
    }

    // MARK: Tensor list

    /// (name, type, shape) for every resident tensor of the synthetic model.
    /// Projection types follow ISTA's build and vary by layer, so every GGUF
    /// type the runner reads appears in a projection.
    static func tensorList() -> [(String, Qwen4GGUFType, [Int])] {
        var list: [(String, Qwen4GGUFType, [Int])] = []
        let qkvTypes: [Qwen4GGUFType] = [.q4_K, .iq4_XS, .q5_K]
        let outTypes: [Qwen4GGUFType] = [.q6_K, .q5_K, .iq4_XS]
        for l in 0..<numLayers {
            let p = "blk.\(l)."
            for hc in ["hc_attn", "hc_ffn"] {
                list.append((p + "\(hc)_norm.weight", .f32, [width]))
                list.append((p + "\(hc)_down_inject.weight", .q8_0, [260, width]))
                list.append((p + "\(hc)_up.weight", .q8_0, [width, 256]))
            }
            list.append((p + "ffn_gate_inp.weight", .bf16, [256, hidden]))
            list.append((p + "ffn_gate_inp_shexp.weight", .bf16, [hidden]))
            list.append((p + "ffn_gate_shexp.weight", .q8_0, [512, hidden]))
            list.append((p + "ffn_up_shexp.weight", .q8_0, [512, hidden]))
            list.append((p + "ffn_down_shexp.weight", .q8_0, [hidden, 512]))
            if layerTypes[l] == "full_attention" {
                list.append((p + "attn_q.weight", .iq4_XS, [8192, hidden]))
                list.append((p + "attn_k.weight", .bf16, [512, hidden]))
                list.append((p + "attn_v.weight", .bf16, [512, hidden]))
                list.append((p + "attn_q_norm.weight", .f32, [256]))
                list.append((p + "attn_k_norm.weight", .f32, [256]))
                list.append((p + "attn_output.weight", .q4_K, [hidden, 4096]))
                list.append((p + "indexer.q_proj.weight", .bf16, [512, hidden]))
                list.append((p + "indexer.k_proj.weight", .bf16, [128, hidden]))
                list.append((p + "indexer.q_norm.weight", .f32, [128]))
                list.append((p + "indexer.k_norm.weight", .f32, [128]))
            } else {
                list.append((p + "attn_qkv_gate.weight", qkvTypes[l % 3], [12288, hidden]))
                list.append((p + "ssm_beta_alpha.weight", .bf16, [64, hidden]))
                list.append((p + "ssm_a", .f32, [32]))
                list.append((p + "ssm_dt.bias", .f32, [32]))
                list.append((p + "ssm_conv1d.weight", .bf16, [8192, 4]))
                list.append((p + "ssm_norm.weight", .f32, [128]))
                list.append((p + "ssm_out.weight", outTypes[l % 3], [hidden, 4096]))
            }
            if l == pleLayer {
                list.append((p + "ple_key.weight", .bf16, [width, hidden]))
                list.append((p + "ple_value.weight", .bf16, [hidden, hidden]))
                list.append((p + "ple_conv1d.weight", .bf16, [width, 4]))
                list.append((p + "ple_norm_key.weight", .f32, [width]))
                list.append((p + "ple_norm_query.weight", .f32, [width]))
                list.append((p + "ple_norm_conv.weight", .f32, [width]))
            }
        }
        list.append(("output.weight", .q6_K, [vocab, hidden]))
        list.append(("output_hc_down.weight", .bf16, [256, width]))
        list.append(("output_hc_up.weight", .bf16, [width, 256]))
        list.append(("output_hc_norm.weight", .f32, [width]))
        return list
    }

    // MARK: Random tensors

    /// A vector's values by its role.
    static func vectorValues(_ name: String, count: Int, rng: inout SplitMix64) -> [Float] {
        if name.hasSuffix("ssm_a") {
            return (0..<count).map { _ in -Float(Foundation.exp(Double(rng.uniform(-3, 0.5)))) }
        }
        if name.hasSuffix("ssm_dt.bias") { return (0..<count).map { _ in rng.uniform(-1, 1) } }
        if name.contains("conv1d") { return (0..<count).map { _ in rng.uniform(-0.5, 0.5) } }
        if name.hasSuffix("ffn_gate_inp_shexp.weight") {
            return (0..<count).map { _ in rng.uniform(-1, 1) / Float(hidden).squareRoot() }
        }
        return (0..<count).map { _ in rng.uniform(0.6, 1.4) }   // norms, already 1 + w
    }

    static func bf16Bytes(_ values: [Float]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: values.count * 2)
        for (i, v) in values.enumerated() {
            let bits = UInt16(v.bitPattern >> 16)
            out[2 * i] = UInt8(bits & 0xFF)
            out[2 * i + 1] = UInt8(bits >> 8)
        }
        return out
    }

    /// Byte offsets of the FP16 scale fields in one block of `type`.
    static func halfFields(_ type: Qwen4GGUFType) -> [Int] {
        switch type {
        case .q8_0, .iq4_XS: [0]
        case .q4_K, .q5_K: [0, 2]
        case .q6_K: [208]
        default: []
        }
    }

    static func blockBytes(_ type: Qwen4GGUFType) -> Int {
        GGUFResidentType(rawValue: type.ggmlTypeID)!.blockBytes
    }

    /// Random blocks of a quantized type, rescaled so the values' standard
    /// deviation is about `std`.
    static func quantizedBytes(_ type: Qwen4GGUFType, rows: Int, columns: Int, std: Float,
                               rng: inout SplitMix64) -> [UInt8] {
        let rt = GGUFResidentType(rawValue: type.ggmlTypeID)!
        let n = rt.rowBytes(cols: columns) * rows
        var bytes = [UInt8](repeating: 0, count: n)
        bytes.withUnsafeMutableBytes { raw in
            let words = raw.count / 8
            let p = raw.baseAddress!
            for w in 0..<words { p.storeBytes(of: rng.next(), toByteOffset: w * 8, as: UInt64.self) }
            for i in (words * 8)..<raw.count { raw[i] = UInt8(truncatingIfNeeded: rng.next()) }
        }
        let bb = blockBytes(type)
        func setHalf(_ off: Int, _ v: Float) {
            let bits = Float16(v).bitPattern
            bytes[off] = UInt8(bits & 0xFF)
            bytes[off + 1] = UInt8(bits >> 8)
        }
        func getHalf(_ off: Int) -> Float {
            Float(Float16(bitPattern: UInt16(bytes[off]) | (UInt16(bytes[off + 1]) << 8)))
        }
        for b in 0..<(n / bb) {
            for f in halfFields(type) { setHalf(b * bb + f, rng.uniform(0.25, 1)) }
        }
        let sampleRows = min(rows, 8)
        let sample = bytes.withUnsafeBytes { rt.dequantize($0.baseAddress!, rows: sampleRows, cols: columns) }
        let mean = sample.reduce(0, +) / Float(sample.count)
        let variance = sample.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(sample.count)
        let scale = std / max(variance.squareRoot(), 1e-12)
        for b in 0..<(n / bb) {
            for f in halfFields(type) { setHalf(b * bb + f, getHalf(b * bb + f) * scale) }
        }
        return bytes
    }

    static func makeTensor(_ name: String, _ type: Qwen4GGUFType, _ shape: [Int],
                           rng: inout SplitMix64) -> Tensor {
        let count = shape.reduce(1, *)
        let columns = shape.last!
        let std = 1 / Float(columns).squareRoot()
        let bytes: [UInt8]
        switch type {
        case .f32:
            let v = vectorValues(name, count: count, rng: &rng)
            bytes = v.withUnsafeBytes { Array($0) }
        case .bf16 where shape.count == 1 || name.contains("conv1d"):
            bytes = bf16Bytes(vectorValues(name, count: count, rng: &rng))
        case .bf16:
            let a = std * Float(3).squareRoot()
            bytes = bf16Bytes((0..<count).map { _ in rng.uniform(-a, a) })
        default:
            bytes = quantizedBytes(type, rows: shape[0], columns: columns, std: std, rng: &rng)
        }
        return Tensor(name: name, type: type, shape: shape, bytes: bytes)
    }

    // MARK: Folder

    /// Writes the folder under a fresh temporary directory.
    static func make(seed: UInt64 = 0x2_0F0F) throws -> Qwen4FormatV2Fixture {
        var rng = SplitMix64(seed: seed)
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("qwen4-v2-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let config = try Qwen4TextConfigV1(huggingFaceConfig: configJSON())

        // model_weights.bin, 16 KB aligned, and its index.
        var tensors: [String: Tensor] = [:]
        var entries: [Qwen4ResidentTensorV2] = []
        let weightsURL = dir.appendingPathComponent(Qwen4FormatV2.residentWeightsFile)
        fm.createFile(atPath: weightsURL.path, contents: nil)
        let handle = try FileHandle(forWritingTo: weightsURL)
        var offset: UInt64 = 0
        let align = Qwen4FormatV2.alignmentBytes
        for (name, type, shape) in tensorList() {
            let t = makeTensor(name, type, shape, rng: &rng)
            tensors[name] = t
            try handle.seek(toOffset: offset)
            try handle.write(contentsOf: t.bytes)
            entries.append(Qwen4ResidentTensorV2(name: name, type: type, shape: shape.map(UInt64.init),
                                                 offset: offset, size: UInt64(t.bytes.count)))
            offset = (offset + UInt64(t.bytes.count) + align - 1) / align * align
        }
        try handle.truncate(atOffset: offset)
        try handle.close()
        let index = Qwen4ResidentIndexV2(size: offset, tensors: entries)
        let indexData = try Qwen4ResidentIndexCodecV2.encode(index)
        try indexData.write(to: dir.appendingPathComponent(Qwen4FormatV2.residentIndexFile))

        // token_embd.bin.
        let embedding = bf16Bytes((0..<(vocab * hidden)).map { _ in rng.uniform(-1, 1) })
        try Data(embedding).write(to: dir.appendingPathComponent(Qwen4FormatV2.embeddingFile))

        // ngram.bin: the hash's tables with a gap before each, and rows past the end.
        let rowsPerHead = hasher(config).headSizes
        let rowBytes: UInt64 = 136
        var heads: [Qwen4NgramHeadV2] = []
        var row: UInt64 = 0
        for (h, rows) in rowsPerHead.enumerated() {
            row += ngramGapRows
            heads.append(Qwen4NgramHeadV2(head: h, rows: rows, rowOffset: row, rowBytes: rowBytes))
            row += rows
        }
        let totalRows = row + 5
        let ngramIndex = Qwen4NgramIndexV2(
            file: Qwen4FormatV2.ngramFile, type: .q8_0, layer: pleLayer, embeddingDim: 128,
            rowBytes: rowBytes, totalRows: totalRows, fileSize: totalRows * rowBytes, heads: heads)
        try ngramIndex.validate()
        // Values about unit size: d ≈ 1/64 over int8 quants.
        let ngram = quantizedBytes(.q8_0, rows: Int(totalRows), columns: 128, std: 1, rng: &rng)
        precondition(ngram.count == Int(totalRows * rowBytes))
        try Data(ngram).write(to: dir.appendingPathComponent(Qwen4FormatV2.ngramFile))

        // Experts: all-zero sparse files.
        try writeZeroExperts(dir.appendingPathComponent(Qwen4FormatV2.iqExpertsDirectory, isDirectory: true))

        // The manifest.
        let sha = String(repeating: "ab", count: 32)
        let embeddingEntry = Qwen4EmbeddingV2(rows: UInt64(vocab), dim: UInt64(hidden))
        var files: [String: GTurboManifestFileV1] = [
            Qwen4FormatV2.residentWeightsFile: .init(size: offset, sha256: sha),
            Qwen4FormatV2.residentIndexFile: .init(size: UInt64(indexData.count), sha256: sha),
            Qwen4FormatV2.embeddingFile: .init(size: embeddingEntry.size, sha256: sha),
            Qwen4FormatV2.ngramFile: .init(size: ngramIndex.fileSize, sha256: sha),
        ]
        for name in Qwen4FormatV2.tokenizerFiles {
            files["\(Qwen4FormatV2.tokenizerDirectory)/\(name)"] = .init(size: 10, sha256: sha)
        }
        let manifest = Qwen4ManifestV2(
            modelID: "test/qwen4-v2-synthetic", sourceRevision: "0", sourceSnapshotHash: "sha256:" + sha,
            sources: [Qwen4SourceFileV2(file: "a.gguf", size: 2, dataOffset: 1)],
            smallFileSource: Qwen4SmallFileSourceV2(repoID: "test/small", revision: "0"),
            text: config, embedding: embeddingEntry, ngram: ngramIndex, files: files)
        try Qwen4ManifestCodecV2.encode(manifest).write(to: dir.appendingPathComponent(Qwen4FormatV2.manifestFile))

        return Qwen4FormatV2Fixture(directory: dir, tensors: tensors, embedding: embedding, ngram: ngram,
                                    ngramIndex: ngramIndex, config: config)
    }

    /// `packed_experts_iq/` with ISTA's layer-0 types for every layer, as
    /// sparse files of zeros.
    static func writeZeroExperts(_ dir: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let experts = 256
        var layers: [String: Any] = [:]
        for l in 0..<numLayers {
            let blob = try Qwen4IQExpertBlob(gateUp: .iq2xxs, down: .iq3s, hiddenSize: hidden, intermediateSize: 512)
            let file = String(format: "layer_%02d.bin", l)
            let url = dir.appendingPathComponent(file)
            fm.createFile(atPath: url.path, contents: nil)
            let h = try FileHandle(forWritingTo: url)
            try h.truncate(atOffset: blob.stride * UInt64(experts))
            try h.close()
            layers[String(l)] = [
                "file": file, "gate_up_type": blob.gateUp.ggmlName, "gate_up_type_id": blob.gateUp.rawValue,
                "down_type": blob.down.ggmlName, "down_type_id": blob.down.rawValue,
                "gate_offset": blob.gateOffset, "up_offset": blob.upOffset, "down_offset": blob.downOffset,
                "payload_bytes": blob.payloadBytes, "stride": blob.stride,
                "file_bytes": blob.stride * UInt64(experts), "sha256": "",
            ] as [String: Any]
        }
        let json: [String: Any] = [
            "format": "qwen4-iq-experts", "version": 1, "source": "test", "hidden_size": hidden,
            "intermediate_size": 512, "experts": experts, "num_layers": numLayers, "alignment": 16384,
            "part_alignment": 16, "layers": layers,
        ]
        try JSONSerialization.data(withJSONObject: json).write(to: dir.appendingPathComponent(Qwen4IQExpertSet.layoutFile))
    }

    /// Q8_0 row `row` of n-gram table `head`, as 128 floats, at the manifest's offset.
    func ngramRow(head: Int, row: UInt64) -> [Float] {
        let off = Int(ngramIndex.rowOffset(head: head, row: row)!)
        return Array(ngram[off..<(off + 136)]).withUnsafeBytes {
            GGUFResidentType.q8_0.dequantize($0.baseAddress!, rows: 1, cols: 128)
        }
    }

    /// BF16 embedding row `token`, as floats.
    func embeddingRow(_ token: Int) -> [Float] {
        let base = token * Self.hidden * 2
        return (0..<Self.hidden).map { i in
            Float(bitPattern: (UInt32(embedding[base + 2 * i]) | (UInt32(embedding[base + 2 * i + 1]) << 8)) << 16)
        }
    }
}
