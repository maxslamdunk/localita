import Foundation
import Testing
@testable import TurboFieldfare

/// `iq_layout.json` loading: the runtime accepts only a layout whose offsets,
/// strides and file sizes are exactly its own.
@Suite struct Qwen4IQExpertSetTests {
    static let hidden = 256, inter = 256, experts = 2

    /// Writes a two-layer set (IQ3_S/IQ3_S, IQ2_XXS/IQ3_XXS) as the relayout
    /// script does; `edit` may change one layer's JSON entry.
    static func makeSet(edit: (inout [String: Any]) -> Void = { _ in },
                        fileBytesDelta: Int = 0) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("iq-set-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var layers: [String: Any] = [:]
        for (l, types) in [(Qwen4IQExpertType.iq3s, Qwen4IQExpertType.iq3s),
                           (.iq2xxs, .iq3xxs)].enumerated() {
            let blob = try Qwen4IQExpertBlob(gateUp: types.0, down: types.1, hiddenSize: hidden,
                                             intermediateSize: inter)
            let file = String(format: "layer_%02d.bin", l)
            let bytes = Int(blob.stride) * experts + (l == 1 ? fileBytesDelta : 0)
            FileManager.default.createFile(atPath: dir.appendingPathComponent(file).path, contents: nil)
            let handle = try FileHandle(forWritingTo: dir.appendingPathComponent(file))
            try handle.truncate(atOffset: UInt64(bytes))
            try handle.close()
            var entry: [String: Any] = [
                "file": file, "gate_up_type": types.0.ggmlName, "gate_up_type_id": types.0.rawValue,
                "down_type": types.1.ggmlName, "down_type_id": types.1.rawValue,
                "gate_offset": blob.gateOffset, "up_offset": blob.upOffset, "down_offset": blob.downOffset,
                "payload_bytes": blob.payloadBytes, "stride": blob.stride,
                "file_bytes": blob.stride * UInt64(experts), "sha256": "",
            ]
            if l == 1 { edit(&entry) }
            layers[String(l)] = entry
        }
        let json: [String: Any] = [
            "format": "qwen4-iq-experts", "version": 1, "source": "test", "hidden_size": hidden,
            "intermediate_size": inter, "experts": experts, "num_layers": 2, "alignment": 16384,
            "part_alignment": 16, "layers": layers,
        ]
        try JSONSerialization.data(withJSONObject: json)
            .write(to: dir.appendingPathComponent(Qwen4IQExpertSet.layoutFile))
        return dir
    }

    static func load(_ dir: URL) throws -> Qwen4IQExpertSet {
        try Qwen4IQExpertSet(directory: dir, numLayers: 2, expertsPerLayer: experts,
                             hiddenSize: hidden, intermediateSize: inter)
    }

    @Test func loadsAValidSet() throws {
        let dir = try Self.makeSet()
        defer { try? FileManager.default.removeItem(at: dir) }
        let set = try Self.load(dir)
        #expect(set.layers.count == 2)
        #expect(set.layers[1].blob.gateUp == .iq2xxs && set.layers[1].blob.down == .iq3xxs)
        #expect(set.strideSum == set.layers[0].blob.stride + set.layers[1].blob.stride)
        #expect(set.layers[1].path.hasSuffix("layer_01.bin"))
    }

    @Test func rejectsAStrideTheRuntimeDoesNotCompute() throws {
        let dir = try Self.makeSet(edit: { $0["stride"] = 32768 })
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: Qwen4IQExpertSet.LoadError.self) { try Self.load(dir) }
    }

    @Test func rejectsAnUnknownType() throws {
        let dir = try Self.makeSet(edit: { $0["down_type_id"] = 12 })   // Q4_K
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: Qwen4IQExpertSet.LoadError.self) { try Self.load(dir) }
    }

    @Test func rejectsAShortFile() throws {
        let dir = try Self.makeSet(fileBytesDelta: -2)
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: Qwen4IQExpertSet.LoadError.self) { try Self.load(dir) }
    }

    @Test func rejectsAPathInTheFileName() throws {
        let dir = try Self.makeSet(edit: { $0["file"] = "../layer_01.bin" })
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: Qwen4IQExpertSet.LoadError.self) { try Self.load(dir) }
    }

    /// The layout the relayout script wrote on the real GGUF, committed with
    /// the quality run, passes the runtime's own checks: Python and Swift
    /// agree on every layer's offsets and stride. The layer files are sparse
    /// stand-ins of the sizes the layout names.
    @Test func acceptsTheRelayoutScriptsRealLayout() throws {
        let real = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("results/validation-results-2026-12-10-qwen4-iq3xxs-quality/raw/iq_layout.json")
        let data = try Data(contentsOf: real)
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let layers = try #require(json["layers"] as? [String: [String: Any]])
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("iq-real-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for entry in layers.values {
            let file = try #require(entry["file"] as? String)
            let bytes = try #require(entry["file_bytes"] as? UInt64)
            let url = dir.appendingPathComponent(file)
            FileManager.default.createFile(atPath: url.path, contents: nil)
            let handle = try FileHandle(forWritingTo: url)
            try handle.truncate(atOffset: bytes)
            try handle.close()
        }
        try data.write(to: dir.appendingPathComponent(Qwen4IQExpertSet.layoutFile))
        let set = try Qwen4IQExpertSet(directory: dir, numLayers: 40, expertsPerLayer: 256,
                                       hiddenSize: 2048, intermediateSize: 512)
        #expect(set.layers.count == 40)
        #expect(set.strideSum == 47_628_288)
        #expect(set.layers[0].blob.gateUp == .iq2xxs && set.layers[0].blob.down == .iq3s)
        #expect(set.source.hasPrefix("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@44ffdcf7"))
    }
}
