import Foundation

/// One tensor in a 2.0 `model_weights.bin`, copied byte for byte from the
/// GGUF. `name` is the GGUF name (`blk.0.attn_qkv_gate.weight`,
/// `output.weight`). `shape` is outermost first: `[out, in]` for a matrix,
/// the reverse of GGUF's `[ne0, ne1]`; rows are row-major in both, so the
/// bytes are the same. `size` is rows × blocks per row × block bytes.
///
/// `sourceType` is set only where the stored type differs from the GGUF's:
/// the F32 router, shared-expert gate and `ssm_conv1d`, stored as BF16 by
/// dropping low 16 bits that are zero in every value (the user's decision
/// 1c, 2026-12-18). Fused tensors stay fused: `attn_qkv_gate` (qkv and z,
/// 12,288 rows) and `ssm_beta_alpha` (b and a); the runner takes row ranges.
package struct Qwen4ResidentTensorV2: Codable, Equatable, Sendable {
    package let name: String
    package let type: Qwen4GGUFType
    package let shape: [UInt64]
    package let offset: UInt64
    package let size: UInt64
    package let sourceType: Qwen4GGUFType?

    package init(name: String, type: Qwen4GGUFType, shape: [UInt64], offset: UInt64, size: UInt64,
                 sourceType: Qwen4GGUFType? = nil) {
        self.name = name
        self.type = type
        self.shape = shape
        self.offset = offset
        self.size = size
        self.sourceType = sourceType
    }

    /// Rows (all but the innermost extent) and the bytes of each.
    package var rows: UInt64 { shape.dropLast().reduce(1, *) }
    package var rowBytes: UInt64 { shape.last.flatMap { type.rowBytes(values: $0) } ?? 0 }
}

/// `resident_index.json` of a 2.0 directory: every tensor of
/// `model_weights.bin`, ascending by offset. As in 1.x the file has no
/// header, each tensor starts on a 16 KB boundary, gaps are zero, and the
/// file size is a multiple of 16 KB. The installer writes tensors in the
/// GGUF's own order (ascending source offset), so the file is layer-major.
package struct Qwen4ResidentIndexV2: Codable, Equatable, Sendable {
    package let file: String
    package let alignment: UInt64
    package let size: UInt64
    package let tensors: [Qwen4ResidentTensorV2]

    package init(file: String = Qwen4FormatV2.residentWeightsFile,
                 alignment: UInt64 = Qwen4FormatV2.alignmentBytes,
                 size: UInt64, tensors: [Qwen4ResidentTensorV2]) {
        self.file = file
        self.alignment = alignment
        self.size = size
        self.tensors = tensors
    }

    package func byName() -> [String: Qwen4ResidentTensorV2] {
        Dictionary(tensors.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    package func tensor(named name: String) -> Qwen4ResidentTensorV2? {
        tensors.first { $0.name == name }
    }
}

package enum Qwen4ResidentIndexCodecV2 {
    package static let maxBytes: UInt64 = 16 * 1024 * 1024

    package static func decode(_ data: Data) throws -> Qwen4ResidentIndexV2 {
        let index: Qwen4ResidentIndexV2
        do { index = try JSONDecoder().decode(Qwen4ResidentIndexV2.self, from: data) }
        catch { throw GTurboFormatError.invalid(field: Qwen4FormatV2.residentIndexFile, reason: "\(error)") }
        try validate(index)
        return index
    }

    package static func encode(_ index: Qwen4ResidentIndexV2) throws -> Data {
        try validate(index)
        return try qwen4EncodeCanonicalJSON(index, field: Qwen4FormatV2.residentIndexFile)
    }

    package static func validate(_ index: Qwen4ResidentIndexV2) throws {
        let field = "resident_index"
        guard index.file == Qwen4FormatV2.residentWeightsFile,
              index.alignment == Qwen4FormatV2.alignmentBytes,
              index.size % index.alignment == 0, !index.tensors.isEmpty else {
            throw GTurboFormatError.invalid(field: field, reason: "invalid file, alignment or size")
        }
        var names = Set<String>()
        var previousEnd: UInt64 = 0
        for (position, tensor) in index.tensors.enumerated() {
            let tensorField = "\(field).tensors[\(position)]"
            guard !tensor.name.isEmpty, names.insert(tensor.name).inserted else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "empty or duplicate name")
            }
            guard tensor.name != Qwen4FormatV2.embeddingTensor else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "the embedding has its own file")
            }
            guard try tensor.type.byteCount(shape: tensor.shape, field: tensorField) == tensor.size else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "size disagrees with type and shape")
            }
            switch tensor.sourceType {
            case nil, .f32? where tensor.type == .bf16:
                break
            default:
                throw GTurboFormatError.invalid(field: tensorField, reason: "only F32 may be stored narrowed, as BF16")
            }
            guard tensor.offset % index.alignment == 0, tensor.offset >= previousEnd else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "unaligned, unsorted or overlapping")
            }
            let end = try gturboCheckedAdd(tensor.offset, tensor.size, field: tensorField)
            guard end <= index.size else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "range outside \(index.file)")
            }
            previousEnd = end
        }
        guard try Qwen4FormatV1.alignUp(previousEnd, field: field) == index.size else {
            throw GTurboFormatError.invalid(field: field, reason: "size is not the last tensor's end, 16 KB aligned")
        }
    }
}
