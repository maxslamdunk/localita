import CryptoKit
import Foundation
import Testing
@testable import TurboFieldfareRepackCore

/// The i-quant expert installer against a fake Hugging Face file: a small
/// "GGUF" of seeded bytes and a two-layer table pointing into it.
@Suite(.serialized) struct Qwen4IQExpertInstallTests {
    static let file = "tiny-iq.gguf"
    static let experts = 4

    /// Bytes 0..<4096, seeded, as the source file.
    static let gguf: Data = {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        return Data((0..<4096).map { _ in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return UInt8(truncatingIfNeeded: state >> 56)
        })
    }()

    /// The layer file `gguf_experts_relayout.py` would write.
    static func expectedFile(_ layer: Qwen4IQExpertTable.Layer) -> Data {
        var out = Data()
        for e in 0..<experts {
            var blob = Data(count: Int(layer.stride))
            func put(_ at: UInt64, _ from: UInt64, _ count: UInt64) {
                let start = Int(from) + e * Int(count)
                blob.replaceSubrange(Int(at)..<Int(at + count), with: gguf[start..<start + Int(count)])
            }
            put(0, layer.ggufGateOffset, layer.gateUpBytes)
            put(layer.upOffset, layer.ggufUpOffset, layer.gateUpBytes)
            put(layer.downOffset, layer.ggufDownOffset, layer.downBytes)
            out.append(blob)
        }
        return out
    }

    static func layer(_ index: Int, gate: UInt64, up: UInt64, down: UInt64, gateUpBytes: UInt64,
                      downBytes: UInt64, sha: String? = nil) -> Qwen4IQExpertTable.Layer {
        func align(_ v: UInt64, _ a: UInt64) -> UInt64 { (v + a - 1) / a * a }
        let upOffset = align(gateUpBytes, 16)
        let downOffset = align(upOffset + gateUpBytes, 16)
        let stride = align(downOffset + downBytes, 128)
        var entry = Qwen4IQExpertTable.Layer(
            layer: index, file: String(format: "layer_%02d.bin", index), gateUpType: 16, downType: 21,
            ggufGateOffset: gate, ggufUpOffset: up, ggufDownOffset: down, gateUpBytes: gateUpBytes,
            downBytes: downBytes, upOffset: upOffset, downOffset: downOffset, stride: stride,
            sha256: String(repeating: "0", count: 64))
        let digest = sha ?? SHA256.hash(data: expectedFile(entry)).map { String(format: "%02x", $0) }.joined()
        entry = Qwen4IQExpertTable.Layer(
            layer: index, file: entry.file, gateUpType: 16, downType: 21, ggufGateOffset: gate,
            ggufUpOffset: up, ggufDownOffset: down, gateUpBytes: gateUpBytes, downBytes: downBytes,
            upOffset: upOffset, downOffset: downOffset, stride: stride, sha256: digest)
        return entry
    }

    static func source(badHashOnLayer0: Bool = false) -> Qwen4IQExpertSource {
        Qwen4IQExpertSource(
            repoID: "test/tiny-iq", revision: FakeHFURLProtocol.commit, file: file,
            ggufBytes: UInt64(gguf.count), source: "test", hiddenSize: 32, intermediateSize: 16,
            experts: experts, alignment: 128, partAlignment: 16,
            layers: [
                layer(0, gate: 100, up: 300, down: 500, gateUpBytes: 40, downBytes: 24,
                      sha: badHashOnLayer0 ? String(repeating: "a", count: 64) : nil),
                layer(1, gate: 700, up: 800, down: 900, gateUpBytes: 16, downBytes: 120),
            ])
    }

    static func modelDirectory() throws -> String {
        let root = NSTemporaryDirectory() + "qwen4-iq-install-\(UUID().uuidString)"
        let model = root + "/qwen4.gturbo"
        try FileManager.default.createDirectory(atPath: model, withIntermediateDirectories: true)
        return model
    }

    static func run(_ model: String, _ source: Qwen4IQExpertSource,
                    layers: [Int]? = nil) async throws -> Qwen4IQExpertInstall.Result {
        try await Qwen4IQExpertInstall.run(
            modelDirectory: model, source: source, layers: layers,
            downloadSession: fakeHFSession(), baseURL: URL(string: "https://hf.test")!,
            retryPolicy: RemoteRetryPolicy(attempts: 0, baseDelayNs: 0), concurrentRequests: 3)
    }

    init() {
        resetFakeHF()
        FakeHFURLProtocol.files = [Self.file: Self.gguf]
    }

    @Test func installWritesTheRelayoutAndTheLayoutLast() async throws {
        let model = try Self.modelDirectory()
        defer { try? FileManager.default.removeItem(atPath: (model as NSString).deletingLastPathComponent) }
        let source = Self.source()
        #expect(Qwen4IQExpertInstall.remainingBytes(modelDirectory: model, source: source) == source.totalFileBytes)

        let result = try await Self.run(model, source)

        let final = model + "/packed_experts_iq"
        #expect(result.directory == final)
        #expect(result.layersWritten == 2 && result.layersReused == 0)
        #expect(Qwen4IQExpertInstall.isInstalled(modelDirectory: model))
        #expect(Qwen4IQExpertInstall.remainingBytes(modelDirectory: model, source: source) == 0)
        for layer in source.layers {
            let written = try Data(contentsOf: URL(fileURLWithPath: final + "/" + layer.file))
            #expect(written == Self.expectedFile(layer))
        }
        let layout = try JSONSerialization.jsonObject(
            with: Data(contentsOf: URL(fileURLWithPath: final + "/iq_layout.json"))) as! [String: Any]
        #expect(layout["format"] as? String == "qwen4-iq-experts")
        #expect(layout["num_layers"] as? Int == 2)
        let layer1 = (layout["layers"] as! [String: Any])["1"] as! [String: Any]
        #expect(layer1["stride"] as? UInt64 == source.layers[1].stride)
        #expect(layer1["payload_bytes"] as? UInt64 == source.layers[1].downOffset + 120)
        let left = try FileManager.default.contentsOfDirectory(atPath: final)
        #expect(Set(left) == ["layer_00.bin", "layer_01.bin", "iq_layout.json"])
        #expect(!FileManager.default.fileExists(atPath: model + "/packed_experts_iq.partial"))
        // Only the expert tensors were fetched, by range: each layer's three
        // lie within the reader's coalescing gap, so one request each.
        #expect(FakeHFURLProtocol.requestedRanges[Self.file] == ["bytes=100-595", "bytes=700-1379"])
    }

    @Test func aSubsetStaysPartialAndAFullRunKeepsIt() async throws {
        let model = try Self.modelDirectory()
        defer { try? FileManager.default.removeItem(atPath: (model as NSString).deletingLastPathComponent) }
        let source = Self.source()

        let subset = try await Self.run(model, source, layers: [1])
        #expect(subset.directory == nil && subset.layersWritten == 1)
        #expect(!Qwen4IQExpertInstall.isInstalled(modelDirectory: model))
        let partial = model + "/packed_experts_iq.partial"
        #expect(try FileManager.default.contentsOfDirectory(atPath: partial).filter { !$0.hasPrefix(".") }
                == ["layer_01.bin"])
        #expect(Qwen4IQExpertInstall.remainingBytes(modelDirectory: model, source: source)
                == source.fileBytes(source.layers[0]))

        let full = try await Self.run(model, source)
        #expect(full.layersWritten == 1 && full.layersReused == 1)
        #expect(Qwen4IQExpertInstall.isInstalled(modelDirectory: model))

        let again = try await Self.run(model, source)
        #expect(again.layersWritten == 0 && again.bytesDownloaded == 0)
    }

    @Test func aLayerThatHashesWrongFailsAndIsNotKept() async throws {
        let model = try Self.modelDirectory()
        defer { try? FileManager.default.removeItem(atPath: (model as NSString).deletingLastPathComponent) }
        await #expect(throws: RepackError.self) { _ = try await Self.run(model, Self.source(badHashOnLayer0: true)) }
        #expect(!Qwen4IQExpertInstall.isInstalled(modelDirectory: model))
        let partial = model + "/packed_experts_iq.partial"
        #expect(!FileManager.default.fileExists(atPath: partial + "/layer_00.bin"))
        #expect(!FileManager.default.fileExists(atPath: partial + "/layer_00.bin.part"))
        try Qwen4IQExpertInstall.discardPartial(modelDirectory: model)
        #expect(!FileManager.default.fileExists(atPath: partial))
    }

    @Test func aDifferentCommitIsRefused() async throws {
        let model = try Self.modelDirectory()
        defer { try? FileManager.default.removeItem(atPath: (model as NSString).deletingLastPathComponent) }
        let source = Self.source()
        FakeHFURLProtocol.commit = "0123456789abcdef0123456789abcdef01234567"
        await #expect(throws: RepackError.self) { _ = try await Self.run(model, source) }
    }

    @Test func istaTableIsConsistent() throws {
        let ista = Qwen4IQExpertSource.ista
        try Qwen4IQExpertInstall.validate(ista)
        #expect(ista.layers.count == 40)
        #expect(ista.layers.map(\.layer) == Array(0..<40))
        #expect(ista.layers.reduce(0) { $0 + $1.stride } == 47_628_288)
        #expect(ista.totalFileBytes == 47_628_288 * 256)
    }
}
