import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Compares the `qwen4_deltanet_*` kernels (via `Qwen4GatedDeltaNet`) against
/// `Qwen4DeltaNetRef`, the FP32 transcription of transformers'
/// `torch_recurrent_gated_delta_rule` plus conv, L2 norm, beta/g and the gated
/// norm. Inputs are FP16 and weights BF16 on both sides, so the only
/// differences are the kernel's reduction order, its `sᵀq + delta·(k·q)`
/// output identity, fast-math exp/rsqrt, and the FP16 output rounding.
@Suite(.serialized) struct Qwen4GatedDeltaNetTests {

    /// Named tolerances for this suite.
    enum Bound {
        /// Gated-norm output, FP16, against the FP32 reference.
        static let out: Float = Tolerance.fp16Reduction
        /// Core (pre-norm) output and recurrent state: FP32 against FP32 over
        /// up to ~40 carried steps, with fast-math exp in the decay.
        static let fp32Recurrence: Float = 1e-4
    }

    typealias Ref = Qwen4DeltaNetRef

    // MARK: - Fixtures

    struct Inputs {
        var qkv: [Float16]
        var z: [Float16]
        var a: [Float16]
        var b: [Float16]
        var tokens: Int
    }

    struct WeightBits {
        var conv: [UInt16]
        var aLog: [UInt16]
        var dtBias: [UInt16]
        var norm: [UInt16]

        var reference: Ref.Weights {
            Ref.Weights(convWeight: conv.map(Quantization.bf16ToFloat),
                        aLog: aLog.map(Quantization.bf16ToFloat),
                        dtBias: dtBias.map(Quantization.bf16ToFloat),
                        normWeight: norm.map(Quantization.bf16ToFloat))
        }
    }

    static func makeWeights(seed: UInt64) -> WeightBits {
        let tree = SeedTree(seed)
        var r = tree.key("conv")
        let conv = (0..<(Ref.qkvDim * Ref.convKernel)).map { _ in Quantization.bf16Bits(r.uniform(-0.6, 0.6)) }
        r = tree.key("A_log")
        // A in roughly [0.01, 2.7]: decays from ~1 (long memory) to strong.
        let aLog = (0..<Ref.numValueHeads).map { _ in Quantization.bf16Bits(r.uniform(-4.6, 1.0)) }
        r = tree.key("dt_bias")
        let dtBias = (0..<Ref.numValueHeads).map { _ in Quantization.bf16Bits(r.uniform(-3.0, 1.0)) }
        r = tree.key("norm")
        let norm = (0..<Ref.headDim).map { _ in Quantization.bf16Bits(r.uniform(0.5, 1.5)) }
        return WeightBits(conv: conv, aLog: aLog, dtBias: dtBias, norm: norm)
    }

    static func makeInputs(tokens: Int, seed: UInt64) -> Inputs {
        let tree = SeedTree(seed)
        var r = tree.key("qkv")
        let qkv = (0..<(tokens * Ref.qkvDim)).map { _ in Float16(r.uniform(-2.0, 2.0)) }
        r = tree.key("z")
        let z = (0..<(tokens * Ref.valueDim)).map { _ in Float16(r.uniform(-3.0, 3.0)) }
        r = tree.key("a")
        let a = (0..<(tokens * Ref.numValueHeads)).map { _ in Float16(r.uniform(-2.0, 2.0)) }
        r = tree.key("b")
        let b = (0..<(tokens * Ref.numValueHeads)).map { _ in Float16(r.uniform(-3.0, 3.0)) }
        return Inputs(qkv: qkv, z: z, a: a, b: b, tokens: tokens)
    }

    static func runReference(_ inputs: Inputs, weights: Ref.Weights,
                             state: inout Ref.State) -> Ref.Output {
        Ref.run(qkv: inputs.qkv.map(Float.init), z: inputs.z.map(Float.init),
                a: inputs.a.map(Float.init), b: inputs.b.map(Float.init),
                weights: weights, state: &state)
    }

    /// GPU side: one wrapper, inputs uploaded once, runs any token range
    /// `[start, start + count)` through buffer offsets.
    final class Harness {
        let ctx: MetalContext
        let kernel: Qwen4GatedDeltaNet
        let state: Qwen4DeltaNetState
        let scratch: Qwen4DeltaNetScratch
        let weights: Qwen4DeltaNetWeights
        let qkv, z, a, b, out: MTLBuffer
        let layer: Int

        init(inputs: Inputs, weights w: WeightBits, layerCount: Int = 1,
             layer: Int = 0, maxTokens: Int) throws {
            ctx = try MetalContext()
            kernel = try Qwen4GatedDeltaNet(context: ctx)
            state = try Qwen4DeltaNetState(device: ctx.device, layerCount: layerCount)
            scratch = try Qwen4DeltaNetScratch(device: ctx.device, maxTokens: maxTokens)
            self.layer = layer
            let dev = ctx.device
            qkv = Fp16Buffer.make(dev, halves: inputs.qkv)!
            z = Fp16Buffer.make(dev, halves: inputs.z)!
            a = Fp16Buffer.make(dev, halves: inputs.a)!
            b = Fp16Buffer.make(dev, halves: inputs.b)!
            out = Fp16Buffer.make(dev, count: inputs.tokens * Ref.valueDim)!
            func bf16(_ bits: [UInt16]) -> MTLBuffer {
                bits.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                                      options: .storageModeShared)! }
            }
            weights = Qwen4DeltaNetWeights(convWeight: bf16(w.conv), aLog: bf16(w.aLog),
                                           dtBias: bf16(w.dtBias), normWeight: bf16(w.norm))
        }

        /// Runs tokens `[start, start + count)` in one encode and waits.
        func run(start: Int, count: Int) {
            let h = MemoryLayout<Float16>.size
            let cb = ctx.queue.makeCommandBuffer()!
            kernel.encode(commandBuffer: cb, tokenCount: count,
                          qkv: qkv, qkvOffset: start * Ref.qkvDim * h,
                          z: z, zOffset: start * Ref.valueDim * h,
                          a: a, aOffset: start * Ref.numValueHeads * h,
                          b: b, bOffset: start * Ref.numValueHeads * h,
                          weights: weights, state: state, layer: layer,
                          scratch: scratch,
                          out: out, outOffset: start * Ref.valueDim * h)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed, "command buffer: \(cb.status.rawValue) \(String(describing: cb.error))")
        }

        func output(tokens: Int) -> [Float] { Fp16Buffer.read(out, count: tokens * Ref.valueDim) }

        /// Core output of the most recent encode, `count` tokens.
        func core(count: Int) -> [Float] { Self.readFloats(scratch.coreOut, offset: 0, count: count * Ref.valueDim) }

        func convState(layer l: Int? = nil) -> [Float] {
            let base = state.convState.contents() + state.convStateOffset(layer: l ?? layer)
            let p = base.bindMemory(to: Float16.self, capacity: Ref.convHistory * Ref.qkvDim)
            return (0..<(Ref.convHistory * Ref.qkvDim)).map { Float(p[$0]) }
        }

        func recurrentState(layer l: Int? = nil) -> [Float] {
            Self.readFloats(state.recurrentState, offset: state.recurrentStateOffset(layer: l ?? layer),
                            count: Ref.numValueHeads * Ref.headDim * Ref.headDim)
        }

        static func readFloats(_ buf: MTLBuffer, offset: Int, count: Int) -> [Float] {
            let p = (buf.contents() + offset).bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: p, count: count))
        }
    }

    static func expectStateMatches(_ h: Harness, _ ref: Ref.State, _ label: String) {
        #expect(h.convState() == ref.conv, "\(label): conv state differs")
        let rel = RelError.compute(actual: h.recurrentState(), reference: ref.recurrent)
        #expect(rel < Bound.fp32Recurrence, "\(label): recurrent state relErr=\(rel)")
    }

    // MARK: - Tests

    /// Decode, one token per encode, over 8 steps with carried state, on
    /// layer 1 of a 2-layer state (layer 0 must stay zero).
    @Test func decodeStepsMatchReference() throws {
        let steps = 8
        let w = Self.makeWeights(seed: 0x4D01)
        let inputs = Self.makeInputs(tokens: steps, seed: 0x4D02)
        let h = try Harness(inputs: inputs, weights: w, layerCount: 2, layer: 1, maxTokens: 1)

        var refState = Ref.State.zero
        let ref = Self.runReference(inputs, weights: w.reference, state: &refState)

        var worstCore: Float = 0
        for t in 0..<steps {
            h.run(start: t, count: 1)
            let refCore = Array(ref.core[(t * Ref.valueDim)..<((t + 1) * Ref.valueDim)])
            let rel = RelError.compute(actual: h.core(count: 1), reference: refCore)
            worstCore = max(worstCore, rel)
        }
        #expect(worstCore < Bound.fp32Recurrence, "core relErr=\(worstCore)")
        let relOut = RelError.compute(actual: h.output(tokens: steps), reference: ref.out)
        #expect(relOut < Bound.out, "out relErr=\(relOut)")
        Self.expectStateMatches(h, refState, "decode")

        #expect(h.convState(layer: 0).allSatisfy { $0 == 0 }, "layer 0 conv state touched")
        #expect(h.recurrentState(layer: 0).allSatisfy { $0 == 0 }, "layer 0 recurrent state touched")
    }

    /// Prefill of 37 tokens in one encode from a zero state.
    @Test func prefillMatchesReference() throws {
        let tokens = 37
        let w = Self.makeWeights(seed: 0x4D11)
        let inputs = Self.makeInputs(tokens: tokens, seed: 0x4D12)
        let h = try Harness(inputs: inputs, weights: w, maxTokens: tokens)

        var refState = Ref.State.zero
        let ref = Self.runReference(inputs, weights: w.reference, state: &refState)

        h.run(start: 0, count: tokens)
        let relCore = RelError.compute(actual: h.core(count: tokens), reference: ref.core)
        #expect(relCore < Bound.fp32Recurrence, "core relErr=\(relCore)")
        let relOut = RelError.compute(actual: h.output(tokens: tokens), reference: ref.out)
        #expect(relOut < Bound.out, "out relErr=\(relOut)")
        Self.expectStateMatches(h, refState, "prefill")
    }

    /// Prefill of 19 tokens, then 6 decode steps: the state hand-off.
    /// The reference runs all 25 tokens in one call.
    @Test func prefillThenDecodeMatchesReference() throws {
        let prefill = 19, decode = 6, tokens = prefill + decode
        let w = Self.makeWeights(seed: 0x4D21)
        let inputs = Self.makeInputs(tokens: tokens, seed: 0x4D22)
        let h = try Harness(inputs: inputs, weights: w, maxTokens: prefill)

        var refState = Ref.State.zero
        let ref = Self.runReference(inputs, weights: w.reference, state: &refState)

        h.run(start: 0, count: prefill)
        for t in prefill..<tokens {
            h.run(start: t, count: 1)
        }
        let relOut = RelError.compute(actual: h.output(tokens: tokens), reference: ref.out)
        #expect(relOut < Bound.out, "out relErr=\(relOut)")
        let lastCore = Array(ref.core[((tokens - 1) * Ref.valueDim)...])
        let relCore = RelError.compute(actual: h.core(count: 1), reference: lastCore)
        #expect(relCore < Bound.fp32Recurrence, "last core relErr=\(relCore)")
        Self.expectStateMatches(h, refState, "prefill+decode")
    }

    /// Prefill(T) is bitwise equal to T decode steps on the GPU, output and
    /// state, because nothing per token depends on T.
    @Test func prefillEqualsRepeatedDecodeBitwise() throws {
        let tokens = 13
        let w = Self.makeWeights(seed: 0x4D31)
        let inputs = Self.makeInputs(tokens: tokens, seed: 0x4D32)

        let p = try Harness(inputs: inputs, weights: w, maxTokens: tokens)
        p.run(start: 0, count: tokens)
        let d = try Harness(inputs: inputs, weights: w, maxTokens: 1)
        for t in 0..<tokens { d.run(start: t, count: 1) }

        let po = Fp16Buffer.readHalf(p.out, count: tokens * Ref.valueDim).map(\.bitPattern)
        let dout = Fp16Buffer.readHalf(d.out, count: tokens * Ref.valueDim).map(\.bitPattern)
        #expect(po == dout, "outputs differ")
        #expect(p.convState() == d.convState(), "conv state differs")
        #expect(p.recurrentState().map(\.bitPattern) == d.recurrentState().map(\.bitPattern),
                "recurrent state differs")
    }

    /// After `reset()` (CPU) or `encodeReset` (GPU), a run equals a run from
    /// a fresh state, bitwise, and the buffers read zero.
    @Test func resetRestoresFreshState() throws {
        let tokens = 9
        let w = Self.makeWeights(seed: 0x4D41)
        let inputs = Self.makeInputs(tokens: tokens, seed: 0x4D42)
        let h = try Harness(inputs: inputs, weights: w, maxTokens: tokens)

        h.run(start: 0, count: tokens)
        let freshOut = Fp16Buffer.readHalf(h.out, count: tokens * Ref.valueDim).map(\.bitPattern)
        let freshState = h.recurrentState().map(\.bitPattern)
        #expect(h.recurrentState().contains { $0 != 0 }, "state did not move")

        h.state.reset()
        #expect(h.convState().allSatisfy { $0 == 0 })
        #expect(h.recurrentState().allSatisfy { $0 == 0 })
        h.run(start: 0, count: tokens)
        #expect(Fp16Buffer.readHalf(h.out, count: tokens * Ref.valueDim).map(\.bitPattern) == freshOut,
                "output after reset() differs from fresh")
        #expect(h.recurrentState().map(\.bitPattern) == freshState)

        let cb = h.ctx.queue.makeCommandBuffer()!
        h.state.encodeReset(commandBuffer: cb)
        cb.commit(); cb.waitUntilCompleted()
        #expect(h.convState().allSatisfy { $0 == 0 })
        #expect(h.recurrentState().allSatisfy { $0 == 0 })
        h.run(start: 0, count: tokens)
        #expect(Fp16Buffer.readHalf(h.out, count: tokens * Ref.valueDim).map(\.bitPattern) == freshOut,
                "output after encodeReset differs from fresh")
    }
}
