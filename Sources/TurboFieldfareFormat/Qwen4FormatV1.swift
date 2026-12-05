import Foundation

/// Wire constants of the `qwen4` `.gturbo` directory (docs/QWEN4_PORT.md,
/// "On-disk layout").
///
/// A Qwen4 directory keeps the Gemma magic and major version, so tools that
/// only check `magic` still recognise a `.gturbo`, but adds a top-level
/// `"format": "qwen4"` key and carries its architecture under `text` instead
/// of `arch`. A Gemma reader (`GTurboManifestCodec`) therefore fails to decode
/// a Qwen4 manifest (missing `arch`) instead of misreading it, and Gemma
/// manifests, which have no `format` key, are read as `gemma4` by
/// `Qwen4FormatDetection`.
package enum Qwen4FormatV1 {
    package static let formatTag = "qwen4"
    package static let magic = GTurboFormatV1.magic
    package static let versionMajor = 1
    package static let versionMinor = 0
    package static let alignmentBytes: UInt64 = 16_384

    package static let manifestFile = "manifest.json"
    package static let residentWeightsFile = "model_weights.bin"
    package static let residentIndexFile = "resident_index.json"
    package static let ngramFile = "ngram.bin"
    package static let packedExpertsDirectory = "packed_experts"
    package static let layoutFile = "packed_experts/layout.json"
    package static let tokenizerDirectory = "tokenizer"
    /// Tokenizer files the installer copies when the source has them.
    /// `tokenizer.json` and `tokenizer_config.json` are required.
    package static let requiredTokenizerFiles = ["tokenizer.json", "tokenizer_config.json"]
    package static let optionalTokenizerFiles = ["chat_template.jinja", "config.json"]

    package static let layerTypeLinear = "linear_attention"
    package static let layerTypeFull = "full_attention"

    package static func layerFileName(_ layer: Int) -> String {
        "layer_\(String(format: "%02d", layer)).bin"
    }

    package static func layerFilePath(_ layer: Int) -> String {
        "\(packedExpertsDirectory)/\(layerFileName(layer))"
    }

    package static func elementBytes(dtype: String) -> UInt64? {
        switch dtype {
        case "U32", "F32": 4
        case "BF16", "F16": 2
        default: nil
        }
    }

    package static func alignUp(_ value: UInt64, to alignment: UInt64 = alignmentBytes,
                                field: String) throws -> UInt64 {
        let sum = try gturboCheckedAdd(value, alignment - 1, field: field)
        return sum / alignment * alignment
    }

    package static func isLowercaseHexSHA256(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy {
            ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102)
        }
    }
}

/// Tells a Qwen4 `.gturbo` from a Gemma one by reading only `magic` and
/// `format` from `manifest.json`.
package enum Qwen4FormatDetection {
    package enum ModelFormat: String, Equatable, Sendable {
        case gemma4
        case qwen4
    }

    private struct Probe: Decodable {
        let magic: String
        let format: String?
    }

    package static func detect(manifestData: Data) throws -> ModelFormat {
        let probe: Probe
        do { probe = try JSONDecoder().decode(Probe.self, from: manifestData) }
        catch { throw GTurboFormatError.invalid(field: "manifest.json", reason: "\(error)") }
        guard probe.magic == GTurboFormatV1.magic else {
            throw GTurboFormatError.invalid(field: "manifest.magic", reason: "expected GTURBO")
        }
        switch probe.format {
        case nil: return .gemma4
        case Qwen4FormatV1.formatTag?: return .qwen4
        case let other?:
            throw GTurboFormatError.invalid(field: "manifest.format",
                                            reason: "unknown model format \(other)")
        }
    }
}
