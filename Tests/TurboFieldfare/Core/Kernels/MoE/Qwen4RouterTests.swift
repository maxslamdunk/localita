import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// `qwen4_router_logits_bf16` and `qwen4_router_topk8_softmax` against
/// `Qwen4MoERef` at the real shape (256 experts × 2048).
@Suite(.serialized) struct Qwen4RouterTests {
    static let experts = 256
    static let d = 2048
    /// FP32 math over BF16 weights the reference reads identically: only the
    /// reduction order differs.
    static let tolerance = Tolerance.identity

    struct Output {
        let logits: [Float]
        let indices: [Int]
        let weights: [Float]
    }

    static func run(weightBits: [UInt16], x: [Float], experts: Int = experts) throws -> Output {
        let context = try MetalContext()
        let router = try Qwen4Router(context: context)
        let device = context.device
        let w = try #require(device.makeBuffer(bytes: weightBits, length: weightBits.count * 2,
                                               options: .storageModeShared))
        let xb = try #require(device.makeBuffer(bytes: x, length: x.count * 4,
                                                options: .storageModeShared))
        let logits = try #require(device.makeBuffer(length: experts * 4, options: .storageModeShared))
        let idx = try #require(device.makeBuffer(length: 32, options: .storageModeShared))
        let wts = try #require(device.makeBuffer(length: 32, options: .storageModeShared))
        let cb = try #require(context.queue.makeCommandBuffer())
        router.encode(commandBuffer: cb, weights: w, x: xb, logits: logits,
                      outIndices: idx, outWeights: wts,
                      numExperts: UInt32(experts), d: UInt32(x.count))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let l = Array(UnsafeBufferPointer(
            start: logits.contents().assumingMemoryBound(to: Float.self), count: experts))
        let i = Array(UnsafeBufferPointer(
            start: idx.contents().assumingMemoryBound(to: UInt32.self), count: 8)).map { Int($0) }
        let ws = Array(UnsafeBufferPointer(
            start: wts.contents().assumingMemoryBound(to: Float.self), count: 8))
        return Output(logits: l, indices: i, weights: ws)
    }

    @Test func matchesReference() throws {
        let tree = SeedTree(0x4_0B7E_0001)
        var wRNG = tree.key("w")
        // Per-expert bias in the row spreads the logits so the top 8 is not a
        // near tie the reduction order could flip.
        let rows = (0..<Self.experts).map { e -> [Float] in
            let bias = wRNG.uniform(-0.02, 0.02)
            return (0..<Self.d).map { _ in wRNG.uniform(-0.03, 0.03) + bias }
        }
        let bits = rows.flatMap { $0.map(Quantization.bf16Bits) }
        var xRNG = tree.key("x")
        let x = (0..<Self.d).map { _ in xRNG.uniform(0, 1) }

        let refLogits = Qwen4MoERef.routerLogits(weightsBF16: bits, x: x,
                                                 numExperts: Self.experts, d: Self.d)
        let ref = Qwen4MoERef.routerTopK(logits: refLogits)
        let out = try Self.run(weightBits: bits, x: x)

        #expect(RelError.compute(actual: out.logits, reference: refLogits) < Self.tolerance)
        #expect(out.indices == ref.indices)
        let wErr = RelError.maxAbsDiff(out.weights, ref.weights)
        Margin.recordAbsolute(wErr, label: "router weights")
        #expect(wErr < 1e-5)
        #expect(abs(out.weights.reduce(0, +) - 1) < 1e-5)
    }

    /// Identical rows give bit-identical logits; at the 8th/9th boundary the
    /// lower expert index wins, as in the reference.
    @Test func boundaryTieGoesToLowerIndex() throws {
        var rng = SplitMix64(seed: 0x4_0B7E_0002)
        let pattern = (0..<Self.d).map { _ in rng.uniform(0.2, 1.0) }
        var gains = (0..<Self.experts).map { _ in rng.uniform(0.0, 0.1) }
        let leaders = [250, 3, 77, 128, 9, 201, 64]
        for (rank, e) in leaders.enumerated() { gains[e] = 1.0 - Float(rank) * 0.05 }
        gains[40] = 0.5
        gains[100] = 0.5
        let bits = gains.flatMap { g in pattern.map { Quantization.bf16Bits($0 * g) } }
        let x = (0..<Self.d).map { _ in rng.uniform(0.5, 1.5) }

        let out = try Self.run(weightBits: bits, x: x)
        #expect(out.logits[40].bitPattern == out.logits[100].bitPattern)
        let refLogits = Qwen4MoERef.routerLogits(weightsBF16: bits, x: x,
                                                 numExperts: Self.experts, d: Self.d)
        let ref = Qwen4MoERef.routerTopK(logits: refLogits)
        #expect(ref.indices == leaders + [40])
        #expect(out.indices == ref.indices)
    }

    /// Fewer experts than 256 (the kernel's lanes see padding) still selects
    /// correctly, with negative logits.
    @Test func smallExpertCount() throws {
        let experts = 40, d = 128
        var rng = SplitMix64(seed: 0x4_0B7E_0003)
        let bits = (0..<(experts * d)).map { _ in Quantization.bf16Bits(rng.uniform(-0.2, 0.2)) }
        let x = (0..<d).map { _ in rng.uniform(-1, 1) }
        let refLogits = Qwen4MoERef.routerLogits(weightsBF16: bits, x: x, numExperts: experts, d: d)
        let ref = Qwen4MoERef.routerTopK(logits: refLogits)
        let out = try Self.run(weightBits: bits, x: x, experts: experts)
        #expect(RelError.compute(actual: out.logits, reference: refLogits) < Self.tolerance)
        #expect(out.indices == ref.indices)
        #expect(RelError.maxAbsDiff(out.weights, ref.weights) < 1e-5)
    }
}
