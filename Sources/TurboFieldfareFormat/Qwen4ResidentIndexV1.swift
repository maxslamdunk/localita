import Foundation

/// One tensor in `model_weights.bin`, copied byte for byte from the source.
/// `name` is the source tensor name (`model.layers.0.linear_attn.in_proj_qkv.weight`).
/// A quantized group (`X.weight` stored as packed `U32`, with `X.scales` and
/// `X.biases`) carries `bits` and `groupSize` on all three members; an
/// unquantized tensor carries neither.
package struct Qwen4ResidentTensorV1: Codable, Equatable, Sendable {
    package let name: String
    package let offset: UInt64
    package let size: UInt64
    package let dtype: String
    package let shape: [UInt64]
    package let bits: Int?
    package let groupSize: Int?

    package init(name: String, offset: UInt64, size: UInt64, dtype: String,
                 shape: [UInt64], bits: Int?, groupSize: Int?) {
        self.name = name
        self.offset = offset
        self.size = size
        self.dtype = dtype
        self.shape = shape
        self.bits = bits
        self.groupSize = groupSize
    }
}

/// `resident_index.json`: every tensor of `model_weights.bin`, ascending by
/// offset. The weights file has no header; each tensor starts on a
/// `alignment` (16 KB) boundary, gaps are zero, and `size` (the file size) is
/// a multiple of `alignment`.
package struct Qwen4ResidentIndexV1: Codable, Equatable, Sendable {
    package let file: String
    package let alignment: UInt64
    package let size: UInt64
    package let tensors: [Qwen4ResidentTensorV1]

    package init(file: String = Qwen4FormatV1.residentWeightsFile,
                 alignment: UInt64 = Qwen4FormatV1.alignmentBytes,
                 size: UInt64, tensors: [Qwen4ResidentTensorV1]) {
        self.file = file
        self.alignment = alignment
        self.size = size
        self.tensors = tensors
    }

    /// Name → entry. Names are unique after validation.
    package func byName() -> [String: Qwen4ResidentTensorV1] {
        Dictionary(tensors.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    package func tensor(named name: String) -> Qwen4ResidentTensorV1? {
        tensors.first { $0.name == name }
    }
}

package enum Qwen4ResidentIndexCodec {
    package static let maxBytes: UInt64 = 16 * 1024 * 1024

    package static func decode(_ data: Data) throws -> Qwen4ResidentIndexV1 {
        let index: Qwen4ResidentIndexV1
        do { index = try JSONDecoder().decode(Qwen4ResidentIndexV1.self, from: data) }
        catch { throw GTurboFormatError.invalid(field: Qwen4FormatV1.residentIndexFile, reason: "\(error)") }
        try validate(index)
        return index
    }

    package static func encode(_ index: Qwen4ResidentIndexV1) throws -> Data {
        try validate(index)
        return try qwen4EncodeCanonicalJSON(index, field: Qwen4FormatV1.residentIndexFile)
    }

    package static func validate(_ index: Qwen4ResidentIndexV1) throws {
        let field = "resident_index"
        guard index.file == Qwen4FormatV1.residentWeightsFile,
              index.alignment == Qwen4FormatV1.alignmentBytes,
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
            guard let elementBytes = Qwen4FormatV1.elementBytes(dtype: tensor.dtype) else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "unknown dtype \(tensor.dtype)")
            }
            guard !tensor.shape.isEmpty, tensor.shape.allSatisfy({ $0 > 0 }) else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "invalid shape")
            }
            var elements: UInt64 = 1
            for extent in tensor.shape {
                elements = try gturboCheckedMultiply(elements, extent, field: tensorField)
            }
            guard try gturboCheckedMultiply(elements, elementBytes, field: tensorField) == tensor.size else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "size disagrees with shape")
            }
            guard tensor.offset % index.alignment == 0, tensor.offset >= previousEnd else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "unaligned, unsorted or overlapping")
            }
            let end = try gturboCheckedAdd(tensor.offset, tensor.size, field: tensorField)
            guard end <= index.size else {
                throw GTurboFormatError.invalid(field: tensorField, reason: "range outside \(index.file)")
            }
            previousEnd = end
            switch (tensor.bits, tensor.groupSize) {
            case (nil, nil):
                break
            case let (bits?, groupSize?):
                guard (1...8).contains(bits), groupSize > 0 else {
                    throw GTurboFormatError.invalid(field: tensorField, reason: "invalid quantization")
                }
            default:
                throw GTurboFormatError.invalid(field: tensorField,
                                                reason: "bits and groupSize must be given together")
            }
        }
    }
}

/// Pretty-printed, sorted-key JSON, the convention of every `.gturbo` JSON file.
package func qwen4EncodeCanonicalJSON<T: Encodable>(_ value: T, field: String) throws -> Data {
    do {
        let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(value))
        return try JSONSerialization.data(
            withJSONObject: object,
            options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    } catch {
        throw GTurboFormatError.invalid(field: field, reason: "\(error)")
    }
}
