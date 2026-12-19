import Foundation

/// Wire constants of the `qwen4` `.gturbo` directory, version 2.0: every
/// tensor taken from ISTA's GGUF at ISTA's own type, relaid byte for byte
/// (`docs/QWEN4_ISTA_MIGRATION.md`, Phase 3).
///
/// Version 2.0 keeps the Gemma magic and the `"format": "qwen4"` tag, so a
/// Gemma reader still refuses the directory, and a version 1 reader
/// (`Qwen4ManifestCodec`, which accepts major 1 only) refuses it with
/// "unsupported version" instead of misreading it. Version 1 stays
/// decodable beside it; nothing here changes a version 1 type.
///
/// What changes from 1.1:
/// - `resident_index.json` names each tensor by its GGUF name and records a
///   GGUF block type, not a dtype plus MLX `bits`/`groupSize`.
/// - `token_embd.bin`: the embedding, BF16, outside `model_weights.bin`, for
///   `pread` one row per token. Version 1 kept its 8-bit embedding inside.
/// - `ngram.bin`: a byte copy of the GGUF's Q8_0 n-gram tensor (136 B per
///   128-value row), not 72 B affine records.
/// - `packed_experts_iq/` is unchanged and, as in 1.1, not in the manifest.
package enum Qwen4FormatV2 {
    package static let formatTag = Qwen4FormatV1.formatTag
    package static let magic = GTurboFormatV1.magic
    package static let versionMajor = 2
    package static let versionMinor = 0
    package static let alignmentBytes: UInt64 = 16_384

    package static let manifestFile = Qwen4FormatV1.manifestFile
    package static let receiptFile = "verified-install.json"
    package static let residentWeightsFile = Qwen4FormatV1.residentWeightsFile
    package static let residentIndexFile = Qwen4FormatV1.residentIndexFile
    package static let embeddingFile = "token_embd.bin"
    package static let ngramFile = Qwen4FormatV1.ngramFile
    package static let tokenizerDirectory = Qwen4FormatV1.tokenizerDirectory
    package static let iqExpertsDirectory = "packed_experts_iq"
    /// The small files, from the pinned Hugging Face source the tokenizer
    /// has always come from. All five are required in 2.0.
    package static let tokenizerFiles = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                         "config.json", "generation_config.json"]

    /// The embedding's GGUF name. It is not in `resident_index.json`.
    package static let embeddingTensor = "token_embd.weight"
    /// The n-gram tensor's GGUF name, in the second split.
    package static let ngramTensor = "per_layer_token_embd.weight"
}

/// A GGUF tensor type a 2.0 directory may store. Sizes are those of ggml's
/// block structs (`ggml-common.h`): a row of `n` values is `n / valuesPerBlock`
/// blocks of `bytesPerBlock`.
package enum Qwen4GGUFType: String, Codable, CaseIterable, Sendable {
    case f32 = "F32"
    case bf16 = "BF16"
    case q8_0 = "Q8_0"
    case q4_K = "Q4_K"
    case q5_K = "Q5_K"
    case q6_K = "Q6_K"
    case iq4_XS = "IQ4_XS"

    /// ggml's `enum ggml_type` value.
    package var ggmlTypeID: UInt32 {
        switch self {
        case .f32: 0
        case .q8_0: 8
        case .q4_K: 12
        case .q5_K: 13
        case .q6_K: 14
        case .iq4_XS: 23
        case .bf16: 30
        }
    }

    package init?(ggmlTypeID: UInt32) {
        guard let type = Self.allCases.first(where: { $0.ggmlTypeID == ggmlTypeID }) else { return nil }
        self = type
    }

    package var valuesPerBlock: UInt64 {
        switch self {
        case .f32, .bf16: 1
        case .q8_0: 32
        case .q4_K, .q5_K, .q6_K, .iq4_XS: 256
        }
    }

    package var bytesPerBlock: UInt64 {
        switch self {
        case .f32: 4
        case .bf16: 2
        case .q8_0: 34
        case .q4_K: 144
        case .q5_K: 176
        case .q6_K: 210
        case .iq4_XS: 136
        }
    }

    /// Bytes of one row of `values` values, or nil when they do not fill
    /// whole blocks.
    package func rowBytes(values: UInt64) -> UInt64? {
        guard values > 0, values % valuesPerBlock == 0 else { return nil }
        return values / valuesPerBlock * bytesPerBlock
    }

    /// Bytes of a tensor of `shape`, outermost first: rows × blocks per row ×
    /// block bytes, where a row is the innermost extent (GGUF's `ne0`).
    package func byteCount(shape: [UInt64], field: String) throws -> UInt64 {
        guard let inner = shape.last, !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else {
            throw GTurboFormatError.invalid(field: field, reason: "invalid shape")
        }
        guard let row = rowBytes(values: inner) else {
            throw GTurboFormatError.invalid(field: field,
                                            reason: "\(inner) values per row do not fill \(rawValue) blocks")
        }
        var rows: UInt64 = 1
        for extent in shape.dropLast() { rows = try gturboCheckedMultiply(rows, extent, field: field) }
        return try gturboCheckedMultiply(rows, row, field: field)
    }
}

extension Qwen4FormatDetection {
    private struct VersionProbe: Decodable {
        let versionMajor: Int
    }

    /// The manifest's `versionMajor`, read alone: 1 for a version 1 Qwen4
    /// directory (unsloth's resident tensors), 2 for ISTA's.
    package static func versionMajor(manifestData: Data) throws -> Int {
        guard try detect(manifestData: manifestData) == .qwen4 else {
            throw GTurboFormatError.invalid(field: "manifest.format", reason: "expected qwen4")
        }
        do { return try JSONDecoder().decode(VersionProbe.self, from: manifestData).versionMajor }
        catch { throw GTurboFormatError.invalid(field: "manifest.versionMajor", reason: "\(error)") }
    }
}
