import Foundation

/// Routed experts in GGUF i-quant form, installed beside an affine Qwen4 model
/// in a directory of their own (the default when installed, since 2026-12-13; docs/QWEN4_PORT.md).
/// The directory holds `iq_layout.json` and one `layer_XX.bin` per layer, each
/// 256 `Qwen4IQExpertBlob`s at `expert * stride`, as
/// `results/validation-results-2026-12-10-qwen4-iq3xxs-quality/gguf_experts_relayout.py`
/// writes them. Layers differ in types and so in stride.
struct Qwen4IQExpertSet {
    static let layoutFile = "iq_layout.json"
    static let formatTag = "qwen4-iq-experts"

    struct Layer {
        let path: String
        let blob: Qwen4IQExpertBlob
        let fileBytes: UInt64
    }

    let directory: URL
    let source: String
    let layers: [Layer]

    /// Sum over layers of one expert's stride: the bytes one slot in every
    /// layer costs.
    var strideSum: UInt64 { layers.reduce(0) { $0 + $1.blob.stride } }

    private struct LayoutJSON: Decodable {
        struct LayerJSON: Decodable {
            let file: String
            let gate_up_type_id: UInt32
            let down_type_id: UInt32
            let gate_offset: UInt64
            let up_offset: UInt64
            let down_offset: UInt64
            let payload_bytes: UInt64
            let stride: UInt64
            let file_bytes: UInt64
        }
        let format: String
        let version: Int
        let source: String
        let hidden_size: Int
        let intermediate_size: Int
        let experts: Int
        let num_layers: Int
        let layers: [String: LayerJSON]
    }

    enum LoadError: Error, CustomStringConvertible {
        case invalid(String)
        var description: String {
            switch self { case .invalid(let reason): "IQ experts: \(reason)" }
        }
    }

    /// Reads and checks the layout: every layer present, its types known, its
    /// offsets and stride exactly what `Qwen4IQExpertBlob` computes, and its
    /// file the size the layout says.
    init(directory: URL, numLayers: Int, expertsPerLayer: Int, hiddenSize: Int,
         intermediateSize: Int) throws {
        let data = try Qwen4Model.readSmallFile(directory.appendingPathComponent(Self.layoutFile),
                                                maximumBytes: 1 << 20)
        let json = try JSONDecoder().decode(LayoutJSON.self, from: data)
        guard json.format == Self.formatTag, json.version == 1 else {
            throw LoadError.invalid("format \(json.format) v\(json.version)")
        }
        guard json.num_layers == numLayers, json.experts == expertsPerLayer,
              json.hidden_size == hiddenSize, json.intermediate_size == intermediateSize else {
            throw LoadError.invalid("shape \(json.num_layers)x\(json.experts) d \(json.hidden_size) f \(json.intermediate_size) does not match the model")
        }
        var layers: [Layer] = []
        for layer in 0..<numLayers {
            guard let entry = json.layers[String(layer)] else {
                throw LoadError.invalid("layer \(layer) missing")
            }
            guard let gateUp = Qwen4IQExpertType(rawValue: entry.gate_up_type_id),
                  let down = Qwen4IQExpertType(rawValue: entry.down_type_id) else {
                throw LoadError.invalid("layer \(layer): unsupported types \(entry.gate_up_type_id)/\(entry.down_type_id)")
            }
            let blob = try Qwen4IQExpertBlob(gateUp: gateUp, down: down, hiddenSize: hiddenSize,
                                             intermediateSize: intermediateSize)
            guard entry.gate_offset == blob.gateOffset, entry.up_offset == blob.upOffset,
                  entry.down_offset == blob.downOffset, entry.payload_bytes == blob.payloadBytes,
                  entry.stride == blob.stride,
                  entry.file_bytes == blob.stride * UInt64(expertsPerLayer) else {
                throw LoadError.invalid("layer \(layer): layout differs from the runtime's")
            }
            guard !entry.file.contains("/"), entry.file.hasSuffix(".bin") else {
                throw LoadError.invalid("layer \(layer): file name \(entry.file)")
            }
            let path = directory.appendingPathComponent(entry.file).path
            let attributes = try FileManager.default.attributesOfItem(atPath: path)
            guard (attributes[.size] as? NSNumber)?.uint64Value == entry.file_bytes else {
                throw LoadError.invalid("\(entry.file) is not \(entry.file_bytes) bytes")
            }
            layers.append(Layer(path: path, blob: blob, fileBytes: entry.file_bytes))
        }
        self.directory = directory
        self.source = json.source
        self.layers = layers
    }
}
