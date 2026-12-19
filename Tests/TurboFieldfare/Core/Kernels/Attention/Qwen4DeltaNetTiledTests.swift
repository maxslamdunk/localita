import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Format 2.0's DeltaNet instantiations (`qwen4_deltanet_recurrent_v2`,
/// `qwen4_deltanet_gated_norm_v2`): the same logical layer, laid out as 1.x
/// (grouped value heads, BF16 `A_log`) and as ISTA's GGUF (llama.cpp's tiled
/// value heads, F32 `ssm_a = -exp(A_log)`, F32 `dt_bias` and norm), gives the
/// same output and state once the heads are put back in grouped order, and
/// both match `Qwen4DeltaNetRef`.
///
/// GGUF value head n is MLX value head `(n % 16) * 2 + n / 16`, and reads key
/// head `n % 16` (docs/QWEN4_ISTA_MIGRATION.md, Part 1).
@Suite(.serialized) struct Qwen4DeltaNetTiledTests {
    typealias Ref = Qwen4DeltaNetRef
    typealias Base = Qwen4GatedDeltaNetTests

    /// MLX (grouped) value head of GGUF (tiled) value head n.
    static func grouped(_ n: Int) -> Int { (n % 16) * 2 + n / 16 }

    /// Rows of `width` per value head, per token, from grouped to tiled.
    static func tile<T>(_ x: [T], tokens: Int, width: Int, base: Int = 0, stride: Int) -> [T] {
        var out = x
        for t in 0..<tokens {
            for n in 0..<Ref.numValueHeads {
                let src = t * stride + base + grouped(n) * width
                let dst = t * stride + base + n * width
                for i in 0..<width { out[dst + i] = x[src + i] }
            }
        }
        return out
    }

    /// The inverse of `tile` on a `[tokens, 32 * width]` array.
    static func untile<T>(_ x: [T], tokens: Int, width: Int) -> [T] {
        var out = x
        for t in 0..<tokens {
            for n in 0..<Ref.numValueHeads {
                let src = t * 32 * width + n * width
                let dst = t * 32 * width + grouped(n) * width
                for i in 0..<width { out[dst + i] = x[src + i] }
            }
        }
        return out
    }

    struct Run {
        var core: [Float]
        var out: [Float]
        var state: [Float]
    }

    static func floats(_ dev: MTLDevice, _ v: [Float]) -> MTLBuffer {
        v.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    }
    static func bf16(_ dev: MTLDevice, _ v: [UInt16]) -> MTLBuffer {
        v.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    }

    /// Runs `inputs` through one wrapper of `format` in `chunks` encodes.
    static func run(_ ctx: MetalContext, format: Qwen4WeightFormat, inputs: Base.Inputs,
                    weights: Qwen4DeltaNetWeights, chunks: [(Int, Int)]) throws -> Run {
        let kernel = try Qwen4GatedDeltaNet(context: ctx, format: format)
        let tokens = inputs.tokens
        let state = try Qwen4DeltaNetState(device: ctx.device, layerCount: 1)
        let scratch = try Qwen4DeltaNetScratch(device: ctx.device, maxTokens: tokens)
        let dev = ctx.device
        let qkv = Fp16Buffer.make(dev, halves: inputs.qkv)!
        let z = Fp16Buffer.make(dev, halves: inputs.z)!
        let a = Fp16Buffer.make(dev, halves: inputs.a)!
        let b = Fp16Buffer.make(dev, halves: inputs.b)!
        let out = Fp16Buffer.make(dev, count: tokens * Ref.valueDim)!
        var core = [Float]()
        let h = 2
        for (start, count) in chunks {
            let cb = ctx.queue.makeCommandBuffer()!
            kernel.encode(commandBuffer: cb, tokenCount: count,
                          qkv: qkv, qkvOffset: start * Ref.qkvDim * h,
                          z: z, zOffset: start * Ref.valueDim * h,
                          a: a, aOffset: start * Ref.numValueHeads * h,
                          b: b, bOffset: start * Ref.numValueHeads * h,
                          weights: weights, state: state, layer: 0, scratch: scratch,
                          out: out, outOffset: start * Ref.valueDim * h)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            core += Base.Harness.readFloats(scratch.coreOut, offset: 0, count: count * Ref.valueDim)
        }
        return Run(core: core, out: Fp16Buffer.read(out, count: tokens * Ref.valueDim),
                   state: Base.Harness.readFloats(state.recurrentState, offset: 0,
                                                  count: Ref.numValueHeads * Ref.headDim * Ref.headDim))
    }

    /// Prefill of 19 tokens then 3 decode steps, in both layouts.
    @Test func tiledLayoutMatchesGroupedLayout() throws {
        let ctx = try MetalContext()
        let tokens = 22
        let chunks = [(0, 19), (19, 1), (20, 1), (21, 1)]
        let w = Base.makeWeights(seed: 0x4D71)
        let inputs = Base.makeInputs(tokens: tokens, seed: 0x4D72)
        let dev = ctx.device

        // 1.x: grouped layout, BF16 weights.
        let w1 = Qwen4DeltaNetWeights(convWeight: Self.bf16(dev, w.conv), aLog: Self.bf16(dev, w.aLog),
                                      dtBias: Self.bf16(dev, w.dtBias), normWeight: Self.bf16(dev, w.norm))
        let grouped = try Self.run(ctx, format: .mlx, inputs: inputs, weights: w1, chunks: chunks)

        // 2.0: tiled value heads everywhere they appear, F32 vectors.
        let K = Ref.keyDim
        var tiledInputs = inputs
        tiledInputs.qkv = Self.tile(inputs.qkv, tokens: tokens, width: Ref.headDim, base: 2 * K,
                                    stride: Ref.qkvDim)
        tiledInputs.z = Self.tile(inputs.z, tokens: tokens, width: Ref.headDim, stride: Ref.valueDim)
        tiledInputs.a = Self.tile(inputs.a, tokens: tokens, width: 1, stride: Ref.numValueHeads)
        tiledInputs.b = Self.tile(inputs.b, tokens: tokens, width: 1, stride: Ref.numValueHeads)
        // Conv weight [8192, 4]: v channels 4096 + 128 n + i, four taps each.
        let conv = Self.tile(w.conv, tokens: 1, width: Ref.headDim * Ref.convKernel,
                             base: 2 * K * Ref.convKernel, stride: Ref.qkvDim * Ref.convKernel)
        let ssmA = (0..<32).map { -exp(Quantization.bf16ToFloat(w.aLog[Self.grouped($0)])) }
        let dt = (0..<32).map { Quantization.bf16ToFloat(w.dtBias[Self.grouped($0)]) }
        let w2 = Qwen4DeltaNetWeights(convWeight: Self.bf16(dev, conv), aLog: Self.floats(dev, ssmA),
                                      dtBias: Self.floats(dev, dt),
                                      normWeight: Self.floats(dev, w.norm.map(Quantization.bf16ToFloat)))
        let tiled = try Self.run(ctx, format: .gguf, inputs: tiledInputs, weights: w2, chunks: chunks)

        let core2 = Self.untile(tiled.core, tokens: tokens, width: Ref.headDim)
        let out2 = Self.untile(tiled.out, tokens: tokens, width: Ref.headDim)
        let state2 = Self.untile(tiled.state, tokens: 1, width: Ref.headDim * Ref.headDim)

        var refState = Ref.State.zero
        let ref = Base.runReference(inputs, weights: w.reference, state: &refState)

        for (label, run) in [("grouped", Run(core: grouped.core, out: grouped.out, state: grouped.state)),
                             ("tiled", Run(core: core2, out: out2, state: state2))] {
            let relCore = RelError.compute(actual: run.core, reference: ref.core)
            #expect(relCore < Base.Bound.fp32Recurrence, "\(label) core relErr=\(relCore)")
            let relOut = RelError.compute(actual: run.out, reference: ref.out)
            #expect(relOut < Base.Bound.out, "\(label) out relErr=\(relOut)")
            let relState = RelError.compute(actual: run.state, reference: refState.recurrent)
            #expect(relState < Base.Bound.fp32Recurrence, "\(label) state relErr=\(relState)")
        }
        // The two layouts against each other: the same math up to ssm_a's
        // exp (CPU here, fast-math GPU in 1.x).
        let relCross = RelError.compute(actual: core2, reference: grouped.core)
        #expect(relCross < Base.Bound.fp32Recurrence, "tiled vs grouped core relErr=\(relCross)")
        // The tiled order is not the grouped one: running the tiled inputs
        // through the 1.x pairing must differ.
        #expect(tiled.core != grouped.core)
    }
}
