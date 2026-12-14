import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Qwen4's fitted next-layer guess file: the loader finds each target layer's
/// BF16 matrix where `fit_qwen4_guess.py` writes it, and the router's logits
/// kernel scores it as it scores a router.
@Suite struct Qwen4NextLayerGuessTests {
    private static let layers = 3
    private static let experts = 64
    private static let hidden = 256

    private static func randomLayers(seed: UInt64) -> [[UInt16]] {
        var rng = SplitMix64(seed: seed)
        return (1..<layers).map { _ in
            (0..<experts * hidden).map { _ in Quantization.bf16Bits(rng.uniform(-0.05, 0.05)) }
        }
    }

    private static func write(_ layers: [[UInt16]], header fields: [UInt32]? = nil,
                              dropLast: Int = 0) throws -> URL {
        var data = Data(Qwen4NextLayerGuess.magic)
        let header = fields ?? [UInt32(Self.layers), UInt32(experts), UInt32(hidden), 1,
                                UInt32(Self.layers - 1)]
        for v in header { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        data.append(Data(count: Qwen4NextLayerGuess.headerBytes - data.count))
        for layer in layers { layer.withUnsafeBytes { data.append(contentsOf: $0) } }
        data.removeLast(dropLast)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-next-layer-guess-\(UUID().uuidString).bin")
        try data.write(to: url)
        return url
    }

    private static func load(_ url: URL, device: MTLDevice) throws -> Qwen4NextLayerGuess {
        try Qwen4NextLayerGuess(fileURL: url, numLayers: layers, numExperts: experts,
                                hidden: hidden, device: device)
    }

    @Test func guessLogitsMatchTheReference() throws {
        let layers = Self.randomLayers(seed: 0x9E55_0004)
        let url = try Self.write(layers)
        defer { try? FileManager.default.removeItem(at: url) }
        let context = try MetalContext()
        let guess = try Self.load(url, device: context.device)
        let router = try Qwen4Router(context: context)

        var rng = SplitMix64(seed: 0x51DE_CA75)
        let x = (0..<Self.hidden).map { _ in Float(rng.uniform(-1, 1)) }
        let xBuffer = try #require(context.device.makeBuffer(
            bytes: x, length: x.count * 4, options: .storageModeShared))
        let out = try #require(context.device.makeBuffer(
            length: Self.experts * 4, options: .storageModeShared))

        for target in 1..<Self.layers {
            let cb = try #require(context.queue.makeCommandBuffer())
            router.encodeLogits(commandBuffer: cb, weights: guess.buffer,
                                weightsOffset: guess.weightsOffset(targetLayer: target),
                                x: xBuffer, logits: out,
                                numExperts: UInt32(Self.experts), d: UInt32(Self.hidden))
            cb.commit()
            cb.waitUntilCompleted()

            let w = layers[target - 1]
            let got = out.contents().bindMemory(to: Float.self, capacity: Self.experts)
            var worst: Float = 0
            var largest: Float = 0
            for e in 0..<Self.experts {
                var ref: Float = 0
                for i in 0..<Self.hidden {
                    ref += Quantization.bf16ToFloat(w[e * Self.hidden + i]) * x[i]
                }
                worst = max(worst, abs(got[e] - ref))
                largest = max(largest, abs(ref))
            }
            #expect(largest > 0.05)
            #expect(worst <= 1e-4 * largest)
        }
        #expect(guess.sha256.count == 64)
    }

    @Test func rejectsFileForAnotherModel() throws {
        let device = try MetalContext().device
        let layers = Self.randomLayers(seed: 1)
        let wrongHeader = try Self.write(layers, header: [UInt32(Self.layers), UInt32(Self.experts / 2),
                                                          UInt32(Self.hidden * 2), 1, UInt32(Self.layers - 1)])
        let truncated = try Self.write(layers, dropLast: 2)
        defer {
            try? FileManager.default.removeItem(at: wrongHeader)
            try? FileManager.default.removeItem(at: truncated)
        }
        #expect(throws: ModelError.self) { _ = try Self.load(wrongHeader, device: device) }
        #expect(throws: ModelError.self) { _ = try Self.load(truncated, device: device) }
    }
}
