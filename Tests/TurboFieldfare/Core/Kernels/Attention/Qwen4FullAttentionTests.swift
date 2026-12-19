import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

fileprivate func bf16Buffer(_ device: MTLDevice, _ bits: [UInt16]) -> MTLBuffer {
    bits.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
fileprivate func halfRounded(_ values: [Float]) -> [Float] { values.map { Float(Float16($0)) } }

/// Qwen4 full attention (q/k prep, the reused attention cores, output gate)
/// against `Qwen4FullAttentionRef`.
@Suite(.serialized) struct Qwen4FullAttentionTests {
    typealias Ref = Qwen4FullAttentionRef
    static let qgWidth = 16 * 512, kvWidth = 2 * 256, qWidth = 16 * 256

    struct Inputs {
        var qg: [Float], k: [Float], v: [Float]
        var qNormBits: [UInt16], kNormBits: [UInt16]
        var qNorm: [Float], kNorm: [Float]
    }

    static func makeInputs(tokens: Int, label: String) -> Inputs {
        var rng = SeedTree(0x4A77).key(label)
        let qg = halfRounded((0..<(tokens * qgWidth)).map { _ in rng.uniform(-2, 2) })
        let k = halfRounded((0..<(tokens * kvWidth)).map { _ in rng.uniform(-2, 2) })
        let v = halfRounded((0..<(tokens * kvWidth)).map { _ in rng.uniform(-1.5, 1.5) })
        let qb = (0..<256).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) }
        let kb = (0..<256).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) }
        return Inputs(qg: qg, k: k, v: v, qNormBits: qb, kNormBits: kb,
                      qNorm: qb.map(Quantization.bf16ToFloat), kNorm: kb.map(Quantization.bf16ToFloat))
    }

    /// Reference prep for tokens at positions start ..< start + tokens:
    /// q `[T, 16, 256]`, and the K/V rows of those positions.
    static func refPrep(_ inp: Inputs, tokens: Int, start: Int) -> (q: [Float], k: [Float], v: [Float]) {
        var q = [Float](), k = [Float](), v = [Float]()
        for t in 0..<tokens {
            let step = Ref.prep(qg: Array(inp.qg[(t * qgWidth)..<((t + 1) * qgWidth)]),
                                k: Array(inp.k[(t * kvWidth)..<((t + 1) * kvWidth)]),
                                v: Array(inp.v[(t * kvWidth)..<((t + 1) * kvWidth)]),
                                qNorm: inp.qNorm, kNorm: inp.kNorm, position: start + t)
            q += step.q; k += step.k; v += step.v
        }
        return (q, k, v)
    }

    /// Prep at small and large positions (RoPE angles up to ~2,000 rad):
    /// q, the K rows (normed, roped) and the V rows (copied) in the cache, and
    /// that dims 64–255 are not rotated.
    @Test(arguments: [(0, 5), (1_990, 3)])
    func qkPrepMatchesReference(start: Int, tokens: Int) throws {
        let ctx = try MetalContext()
        let attn = try Qwen4FullAttention(context: ctx)
        let inp = Self.makeInputs(tokens: tokens, label: "qwen4-attn-prep-\(start)")
        let capacity = start + tokens
        let qgBuf = Fp16Buffer.make(ctx.device, values: inp.qg)!
        let kBuf = Fp16Buffer.make(ctx.device, values: inp.k)!
        let vBuf = Fp16Buffer.make(ctx.device, values: inp.v)!
        let qOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
        let kCache = Fp16Buffer.make(ctx.device, count: capacity * Self.kvWidth)!
        let vCache = Fp16Buffer.make(ctx.device, count: capacity * Self.kvWidth)!
        let cb = ctx.queue.makeCommandBuffer()!
        attn.encodeQKPrep(commandBuffer: cb, qg: qgBuf, k: kBuf, v: vBuf,
                          qNorm: bf16Buffer(ctx.device, inp.qNormBits),
                          kNorm: bf16Buffer(ctx.device, inp.kNormBits),
                          qOut: qOut, kCache: kCache, vCache: vCache,
                          tokenCount: tokens, startPosition: start)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let ref = Self.refPrep(inp, tokens: tokens, start: start)
        let q = Fp16Buffer.read(qOut, count: tokens * Self.qWidth)
        #expect(RelError.compute(actual: q, reference: ref.q) < Tolerance.fp16Reduction)
        let kRows = Array(Fp16Buffer.read(kCache, count: capacity * Self.kvWidth)[(start * Self.kvWidth)...])
        #expect(RelError.compute(actual: kRows, reference: ref.k) < Tolerance.fp16Reduction)
        let vRows = Array(Fp16Buffer.read(vCache, count: capacity * Self.kvWidth)[(start * Self.kvWidth)...])
        #expect(vRows == inp.v)

        // At position 0 RoPE is the identity, so q is just the norm; at any
        // position dims 64..<256 must equal the un-roped norm.
        for t in 0..<tokens {
            for h in [0, 15] {
                var head = Array(inp.qg[(t * Self.qgWidth + h * 512)..<(t * Self.qgWidth + h * 512 + 256)])
                head = Ref.normRope(head, weight: inp.qNorm, position: 0)
                let got = Array(q[(t * Self.qWidth + h * 256)..<(t * Self.qWidth + (h + 1) * 256)])
                let lo = start + t == 0 ? 0 : 64
                #expect(RelError.compute(actual: Array(got[lo...]), reference: Array(head[lo...]))
                        < Tolerance.fp16Reduction)
            }
        }
    }

    /// Format 2.0's F32 `attn_{q,k}_norm`: `qwen4_attn_qk_prep_f32` gives the
    /// BF16 kernel's q and K/V rows bit for bit on the same values.
    @Test func f32NormsMatchBF16Bitwise() throws {
        let ctx = try MetalContext()
        let tokens = 4, start = 777
        let inp = Self.makeInputs(tokens: tokens, label: "qwen4-attn-prep-f32")
        let capacity = start + tokens
        func run(_ format: Qwen4WeightFormat) throws -> (q: [Float16], k: [Float16], v: [Float16]) {
            let attn = try Qwen4FullAttention(context: ctx, format: format)
            let qOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
            let kCache = Fp16Buffer.make(ctx.device, count: capacity * Self.kvWidth)!
            let vCache = Fp16Buffer.make(ctx.device, count: capacity * Self.kvWidth)!
            func norm(_ bits: [UInt16]) -> MTLBuffer {
                if format == .mlx { return bf16Buffer(ctx.device, bits) }
                return bits.map(Quantization.bf16ToFloat).withUnsafeBytes {
                    ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
                }
            }
            let cb = ctx.queue.makeCommandBuffer()!
            attn.encodeQKPrep(commandBuffer: cb, qg: Fp16Buffer.make(ctx.device, values: inp.qg)!,
                              k: Fp16Buffer.make(ctx.device, values: inp.k)!,
                              v: Fp16Buffer.make(ctx.device, values: inp.v)!,
                              qNorm: norm(inp.qNormBits), kNorm: norm(inp.kNormBits),
                              qOut: qOut, kCache: kCache, vCache: vCache,
                              tokenCount: tokens, startPosition: start)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            return (Fp16Buffer.readHalf(qOut, count: tokens * Self.qWidth),
                    Fp16Buffer.readHalf(kCache, count: capacity * Self.kvWidth),
                    Fp16Buffer.readHalf(vCache, count: capacity * Self.kvWidth))
        }
        let a = try run(.mlx), b = try run(.gguf)
        #expect(a.q.map(\.bitPattern) == b.q.map(\.bitPattern))
        #expect(a.k.map(\.bitPattern) == b.k.map(\.bitPattern))
        #expect(a.v.map(\.bitPattern) == b.v.map(\.bitPattern))
        #expect(a.q.contains { $0 != 0 })
    }

    /// End to end over a sequence: prefill positions 0..<prefill in one
    /// T > 1 call (PrefillAttention), then decode steps one token at a time
    /// (split-KV Attention). Every query row's gated output is compared with
    /// reference attention over the reference K/V (rounded to FP16 as the
    /// cache stores them).
    @Test(arguments: [(9, 3), (40, 2)])
    func prefillThenDecodeMatchesReference(prefill: Int, decodeSteps: Int) throws {
        let ctx = try MetalContext()
        let attn = try Qwen4FullAttention(context: ctx)
        let core = try Attention(context: ctx)
        let prefillCore = try PrefillAttention(context: ctx)
        let total = prefill + decodeSteps
        let inp = Self.makeInputs(tokens: total, label: "qwen4-attn-seq-\(prefill)")
        let ref = Self.refPrep(inp, tokens: total, start: 0)
        let kRef = halfRounded(ref.k), vRef = halfRounded(ref.v), qRef = halfRounded(ref.q)

        let kCache = Fp16Buffer.make(ctx.device, count: total * Self.kvWidth)!
        let vCache = Fp16Buffer.make(ctx.device, count: total * Self.kvWidth)!
        let qNormBuf = bf16Buffer(ctx.device, inp.qNormBits)
        let kNormBuf = bf16Buffer(ctx.device, inp.kNormBits)

        func run(start: Int, tokens: Int) -> [Float] {
            let qg = Array(inp.qg[(start * Self.qgWidth)..<((start + tokens) * Self.qgWidth)])
            let qgBuf = Fp16Buffer.make(ctx.device, values: qg)!
            let kBuf = Fp16Buffer.make(ctx.device,
                                       values: Array(inp.k[(start * Self.kvWidth)..<((start + tokens) * Self.kvWidth)]))!
            let vBuf = Fp16Buffer.make(ctx.device,
                                       values: Array(inp.v[(start * Self.kvWidth)..<((start + tokens) * Self.kvWidth)]))!
            let qOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
            let aOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
            let gOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
            let cb = ctx.queue.makeCommandBuffer()!
            attn.encodeQKPrep(commandBuffer: cb, qg: qgBuf, k: kBuf, v: vBuf, qNorm: qNormBuf, kNorm: kNormBuf,
                              qOut: qOut, kCache: kCache, vCache: vCache,
                              tokenCount: tokens, startPosition: start)
            attn.encodeAttention(commandBuffer: cb, attention: core, prefillAttention: prefillCore,
                                 q: qOut, kCache: kCache, vCache: vCache, out: aOut,
                                 tokenCount: tokens, startPosition: start)
            attn.encodeOutputGate(commandBuffer: cb, attn: aOut, qg: qgBuf, out: gOut, tokenCount: tokens)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            return Fp16Buffer.read(gOut, count: tokens * Self.qWidth)
        }

        var outputs = run(start: 0, tokens: prefill)
        for step in 0..<decodeSteps { outputs += run(start: prefill + step, tokens: 1) }

        for t in 0..<total {
            let q = Array(qRef[(t * Self.qWidth)..<((t + 1) * Self.qWidth)])
            let a = Ref.attend(q: q, kCache: kRef, vCache: vRef, seqLen: t + 1)
            let expected = Ref.outputGate(attn: a, qg: Array(inp.qg[(t * Self.qgWidth)..<((t + 1) * Self.qgWidth)]))
            let got = Array(outputs[(t * Self.qWidth)..<((t + 1) * Self.qWidth)])
            #expect(RelError.compute(actual: got, reference: expected) < Tolerance.fp16ChainedReduction,
                    "token \(t) (\(t < prefill ? "prefill" : "decode"))")
        }
    }
}
