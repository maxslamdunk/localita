import Foundation

/// One part of a routed expert's blob in `packed_experts/layer_XX.bin`.
/// Shapes are the stored shapes: packed `U32` words for weights, `BF16` for
/// scales and biases, exactly as one expert's slice of the source's stacked
/// `[experts, …]` tensor.
package struct Qwen4ExpertBlobPartV1: Equatable, Sendable {
    /// `gate_proj`, `up_proj` or `down_proj`.
    package let projection: String
    /// `weight`, `scales` or `biases`.
    package let component: String
    package let offset: UInt64
    package let size: UInt64
    package let dtype: String
    package let shape: [UInt32]
    package let bits: Int

    /// The key in `layout.json`, in the Gemma installer's convention:
    /// `gate_proj`, `gate_proj_scales`, `gate_proj_biases`, ….
    package var layoutKey: String {
        component == "weight" ? projection : "\(projection)_\(component)"
    }
}

/// The per-expert blob of docs/QWEN4_PORT.md: gate, up, down, each as
/// weight | scales | biases, in that order, every part 4-byte aligned, the
/// blob padded to a 16 KB multiple. At the shipped dimensions (hidden 2048,
/// intermediate 512, 4/4/5 bits, group 64) there is no padding and the
/// stride is 1,900,544 B.
package enum Qwen4ExpertBlobV1 {
    package static let projections = ["gate_proj", "up_proj", "down_proj"]
    package static let components = ["weight", "scales", "biases"]

    package static func parts(hiddenSize: Int, intermediateSize: Int,
                              gateUpBits: Int, downBits: Int,
                              groupSize: Int) throws -> [Qwen4ExpertBlobPartV1] {
        guard hiddenSize > 0, intermediateSize > 0, groupSize > 0,
              hiddenSize % groupSize == 0, intermediateSize % groupSize == 0 else {
            throw GTurboFormatError.invalid(field: "experts", reason: "dimensions must be group multiples")
        }
        var result: [Qwen4ExpertBlobPartV1] = []
        var cursor: UInt64 = 0
        for projection in projections {
            // gate/up: [intermediate, hidden]; down: [hidden, intermediate].
            let isDown = projection == "down_proj"
            let rows = isDown ? hiddenSize : intermediateSize
            let inputs = isDown ? intermediateSize : hiddenSize
            let bits = isDown ? downBits : gateUpBits
            guard (1...8).contains(bits), (inputs * bits) % 32 == 0 else {
                throw GTurboFormatError.invalid(
                    field: "experts.\(projection)", reason: "rows do not pack into whole words")
            }
            let words = inputs * bits / 32
            let groups = inputs / groupSize
            for component in components {
                let isWeight = component == "weight"
                let columns = isWeight ? words : groups
                let elementBytes: UInt64 = isWeight ? 4 : 2
                let size = UInt64(rows) * UInt64(columns) * elementBytes
                cursor = (cursor + 3) / 4 * 4
                result.append(Qwen4ExpertBlobPartV1(
                    projection: projection, component: component,
                    offset: cursor, size: size,
                    dtype: isWeight ? "U32" : "BF16",
                    shape: [UInt32(rows), UInt32(columns)], bits: bits))
                cursor += size
            }
        }
        return result
    }

    /// Bytes the parts occupy, before padding.
    package static func rawBytes(_ parts: [Qwen4ExpertBlobPartV1]) -> UInt64 {
        parts.map { $0.offset + $0.size }.max() ?? 0
    }

    package static func stride(_ parts: [Qwen4ExpertBlobPartV1]) throws -> UInt64 {
        try Qwen4FormatV1.alignUp(rawBytes(parts), field: "experts.stride")
    }

    package static func layoutTensors(_ parts: [Qwen4ExpertBlobPartV1]) -> [String: GTurboSubTensorV1] {
        var tensors: [String: GTurboSubTensorV1] = [:]
        for part in parts {
            tensors[part.layoutKey] = GTurboSubTensorV1(
                offset: part.offset, size: part.size, dtype: part.dtype,
                shape: part.shape, bits: part.bits)
        }
        return tensors
    }

    /// The identity layout: logical expert `e` at `e * stride` in
    /// `layer_XX.bin`.
    package static func layout(numLayers: Int, expertsPerLayer: Int,
                               parts: [Qwen4ExpertBlobPartV1]) throws -> GTurboPackedExpertsLayoutV1 {
        let stride = try stride(parts)
        let tensors = layoutTensors(parts)
        let layers = (0..<numLayers).map { layer in
            GTurboLayerV1(
                layer: layer, file: Qwen4FormatV1.layerFileName(layer),
                experts: (0..<expertsPerLayer).map { expert in
                    GTurboExpertV1(expert: expert, physicalRank: nil,
                                   offset: UInt64(expert) * stride, size: stride,
                                   tensors: tensors)
                })
        }
        let layout = GTurboPackedExpertsLayoutV1(
            expertStride: stride, numLayers: numLayers,
            expertsPerLayer: expertsPerLayer, layers: layers)
        try GTurboV1StructuralValidator.validate(layout)
        return layout
    }

    /// Checks that every expert of `layout` holds exactly `parts`.
    package static func validate(layout: GTurboPackedExpertsLayoutV1,
                                 parts: [Qwen4ExpertBlobPartV1]) throws {
        try GTurboV1StructuralValidator.validate(layout)
        let expected = layoutTensors(parts)
        guard layout.expertStride == (try stride(parts)) else {
            throw GTurboFormatError.invalid(field: "layout.expertStride",
                                            reason: "does not match the Qwen4 expert blob")
        }
        for layer in layout.layers {
            guard layer.file == Qwen4FormatV1.layerFileName(layer.layer) else {
                throw GTurboFormatError.invalid(field: "layout.layers[\(layer.layer)].file",
                                                reason: "expected \(Qwen4FormatV1.layerFileName(layer.layer))")
            }
            for expert in layer.experts where expert.tensors != expected {
                throw GTurboFormatError.invalid(
                    field: "layout.layers[\(layer.layer)].experts[\(expert.expert ?? -1)]",
                    reason: "tensors do not match the Qwen4 expert blob")
            }
        }
    }
}
