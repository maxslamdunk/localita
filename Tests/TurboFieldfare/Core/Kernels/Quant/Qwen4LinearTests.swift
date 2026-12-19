import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// `qwen4_linear.metal` against CPU references: the 8-bit T-token matmul
/// against `DequantInt8GemvRef` token by token, the 8-bit stream embedding
/// against a direct dequant, and the glue kernels elementwise.
@Suite(.serialized) struct Qwen4LinearTests {

    private struct Weights {
        let rows: [Quantization.Int8AffineRow]
        let w: MTLBuffer, s: MTLBuffer, b: MTLBuffer
    }

    private static func makeWeights(_ ctx: MetalContext, m: Int, n: Int, rng: inout SplitMix64) -> Weights {
        let groups = n / Quantization.groupSize
        var rows: [Quantization.Int8AffineRow] = []
        var packed = [UInt8](repeating: 0, count: m * n)
        var scales = [UInt16](repeating: 0, count: m * groups)
        var biases = [UInt16](repeating: 0, count: m * groups)
        for r in 0..<m {
            let row = Quantization.quantizeInt8Affine((0..<n).map { _ in rng.uniform(-1.0, 1.0) })
            rows.append(row)
            for i in 0..<n { packed[r * n + i] = row.packed[i] }
            for g in 0..<groups {
                scales[r * groups + g] = row.scales[g]
                biases[r * groups + g] = row.biases[g]
            }
        }
        let w = ctx.device.makeBuffer(bytes: packed, length: packed.count, options: .storageModeShared)!
        let s = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
        let b = ctx.device.makeBuffer(bytes: biases, length: biases.count * 2, options: .storageModeShared)!
        return Weights(rows: rows, w: w, s: s, b: b)
    }

    private static func run(_ ctx: MetalContext, _ body: (MTLCommandBuffer) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        body(cb)
        cb.commit()
        cb.waitUntilCompleted()
    }

    @Test(arguments: [(200, 512, 13), (64, 2048, 8), (260, 8192, 3), (31, 128, 1)])
    func matmulMatchesPerTokenGEMVReference(shape: (Int, Int, Int)) throws {
        let (m, n, t) = shape
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        var rng = SeedTree(0x5A1).key("qwen4-mm-\(m)-\(n)-\(t)")
        let weights = Self.makeWeights(ctx, m: m, n: n, rng: &rng)
        let x16 = (0..<(t * n)).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let xBuf = Fp16Buffer.make(ctx.device, halves: x16)!
        let yBuf = Fp16Buffer.make(ctx.device, count: t * m)!
        Self.run(ctx) { cb in
            lin.encodeMatmul(commandBuffer: cb, weights: weights.w, scales: weights.s, biases: weights.b,
                             x: xBuf, y: yBuf, m: m, n: n, t: t)
        }
        let got = Fp16Buffer.read(yBuf, count: t * m)
        var worst: Float = 0
        for tok in 0..<t {
            let x = x16[(tok * n)..<((tok + 1) * n)].map { Float($0) }
            let ref = DequantInt8GemvRef.apply(weightRows: weights.rows, x: x, n: n)
            let rel = RelError.compute(actual: Array(got[(tok * m)..<((tok + 1) * m)]), reference: ref)
            worst = max(worst, rel)
        }
        #expect(worst < Tolerance.fp16Reduction, "m=\(m) n=\(n) t=\(t) rel=\(worst)")
    }

    /// One token takes `qwen4_int8_gemv_f16`: shapes from the model (HC up's
    /// 256 columns leave half the lanes idle; 260 and 1003 rows end mid
    /// simdgroup), at a 16-byte weight offset and at offsets that fall back.
    @Test(arguments: [(1003, 2048, 0, 0), (260, 8192, 16, 0), (8192, 2048, 4096, 8),
                      (13, 256, 0, 0), (2048, 4096, 32, 64), (9, 512, 2, 0), (9, 512, 0, 2)])
    func oneTokenMatchesGEMVReference(shape: (Int, Int, Int, Int)) throws {
        let (m, n, wOffset, xOffset) = shape
        #expect(Qwen4Linear.usesGEMV(weightsOffset: wOffset, xOffset: xOffset)
                == (wOffset % 16 == 0 && xOffset % 8 == 0))
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        var rng = SeedTree(0x5A5).key("qwen4-gemv-\(m)-\(n)-\(wOffset)-\(xOffset)")
        let weights = Self.makeWeights(ctx, m: m, n: n, rng: &rng)
        // The same bytes, `wOffset` into a larger buffer.
        let shifted = ctx.device.makeBuffer(length: wOffset + m * n, options: .storageModeShared)!
        memcpy(shifted.contents() + wOffset, weights.w.contents(), m * n)
        let pad = xOffset / 2
        let x16 = (0..<(pad + n)).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let xBuf = Fp16Buffer.make(ctx.device, halves: x16)!
        let yBuf = Fp16Buffer.make(ctx.device, count: m)!
        Self.run(ctx) { cb in
            lin.encodeMatmul(commandBuffer: cb, weights: shifted, weightsOffset: wOffset,
                             scales: weights.s, biases: weights.b,
                             x: xBuf, xOffset: xOffset, y: yBuf, m: m, n: n, t: 1)
        }
        let got = Fp16Buffer.read(yBuf, count: m)
        let x = x16[pad...].map { Float($0) }
        let ref = DequantInt8GemvRef.apply(weightRows: weights.rows, x: x, n: n)
        let rel = RelError.compute(actual: got, reference: ref)
        #expect(rel < Tolerance.fp16Reduction, "m=\(m) n=\(n) rel=\(rel)")
    }

    /// Prefill chunks take `qwen4_mpp_int8_affine_f16` on the matrix units:
    /// model shapes, partial token and row tiles, a 4-byte weight offset,
    /// strides, and shapes that must fall back (n not a multiple of 128, a
    /// 2-byte weight offset, too few tokens). Each against the CPU reference.
    @Test(arguments: [(200, 512, 64, 0, 0, 0), (260, 8192, 100, 0, 0, 0), (64, 2048, 16, 0, 0, 0),
                      (1003, 2048, 256, 4, 0, 0), (40, 256, 33, 0, 64, 24), (8192, 2048, 70, 4096, 0, 0),
                      (40, 192, 64, 0, 0, 0), (40, 256, 64, 2, 0, 0), (40, 256, 15, 0, 0, 0)])
    func prefillChunkMatchesReference(shape: (Int, Int, Int, Int, Int, Int)) throws {
        let (m, n, t, wOffset, xPad, yPad) = shape
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        let expectMPP = Qwen4Linear.usesMPP(t: t, n: n, weightsOffset: wOffset)
        #expect(expectMPP == (t >= 16 && n % 128 == 0 && wOffset % 4 == 0))
        // Where Gemma's tensor-op kernels run, this one must too.
        #expect(lin.hasMPP == MPPPrefillInt4QMM(context: ctx).isAvailable)
        guard lin.hasMPP || !expectMPP else { return }
        var rng = SeedTree(0x5A6).key("qwen4-mpp-\(m)-\(n)-\(t)-\(wOffset)-\(xPad)")
        let weights = Self.makeWeights(ctx, m: m, n: n, rng: &rng)
        let shifted = ctx.device.makeBuffer(length: wOffset + m * n, options: .storageModeShared)!
        memcpy(shifted.contents() + wOffset, weights.w.contents(), m * n)
        let (xStride, yStride) = (n + xPad, m + yPad)
        let x16 = (0..<(t * xStride)).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let xBuf = Fp16Buffer.make(ctx.device, halves: x16)!
        let sentinel = Float16(7)
        let yBuf = Fp16Buffer.make(ctx.device, halves: [Float16](repeating: sentinel, count: t * yStride))!
        Self.run(ctx) { cb in
            lin.encodeMatmul(commandBuffer: cb, weights: shifted, weightsOffset: wOffset,
                             scales: weights.s, biases: weights.b,
                             x: xBuf, y: yBuf, m: m, n: n, t: t, xStride: xStride, yStride: yStride)
        }
        let got = Fp16Buffer.read(yBuf, count: t * yStride)
        var worst: Float = 0
        for tok in 0..<t {
            let x = x16[(tok * xStride)..<(tok * xStride + n)].map { Float($0) }
            let ref = DequantInt8GemvRef.apply(weightRows: weights.rows, x: x, n: n)
            worst = max(worst, RelError.compute(actual: Array(got[(tok * yStride)..<(tok * yStride + m)]),
                                                reference: ref))
            for pad in m..<yStride { #expect(got[tok * yStride + pad] == Float(sentinel)) }
        }
        #expect(worst < Tolerance.fp16Reduction, "m=\(m) n=\(n) t=\(t) mpp=\(expectMPP) rel=\(worst)")
    }

    @Test func matmulHonoursStrides() throws {
        let (m, n, t) = (40, 256, 9)
        let (xStride, yStride) = (n + 64, m + 24)
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        var rng = SeedTree(0x5A2).key("qwen4-mm-strides")
        let weights = Self.makeWeights(ctx, m: m, n: n, rng: &rng)
        let x16 = (0..<(t * xStride)).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let xBuf = Fp16Buffer.make(ctx.device, halves: x16)!
        let sentinel = Float16(7)
        let yBuf = Fp16Buffer.make(ctx.device, halves: [Float16](repeating: sentinel, count: t * yStride))!
        Self.run(ctx) { cb in
            lin.encodeMatmul(commandBuffer: cb, weights: weights.w, scales: weights.s, biases: weights.b,
                             x: xBuf, y: yBuf, m: m, n: n, t: t, xStride: xStride, yStride: yStride)
        }
        let got = Fp16Buffer.read(yBuf, count: t * yStride)
        for tok in 0..<t {
            let x = x16[(tok * xStride)..<(tok * xStride + n)].map { Float($0) }
            let ref = DequantInt8GemvRef.apply(weightRows: weights.rows, x: x, n: n)
            let rel = RelError.compute(actual: Array(got[(tok * yStride)..<(tok * yStride + m)]), reference: ref)
            #expect(rel < Tolerance.fp16Reduction, "token \(tok) rel=\(rel)")
            for pad in m..<yStride { #expect(got[tok * yStride + pad] == Float(sentinel)) }
        }
    }

    @Test func embedFillsEveryStream() throws {
        let (vocab, d, streams) = (37, 256, 4)
        let tokens: [UInt32] = [5, 0, 36, 5, 17]
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        var rng = SeedTree(0x5A3).key("qwen4-embed")
        let weights = Self.makeWeights(ctx, m: vocab, n: d, rng: &rng)
        let tokBuf = ctx.device.makeBuffer(bytes: tokens, length: tokens.count * 4, options: .storageModeShared)!
        let xBuf = ctx.device.makeBuffer(length: tokens.count * streams * d * 4, options: .storageModeShared)!
        Self.run(ctx) { cb in
            lin.encodeEmbed(commandBuffer: cb, table: weights.w, scales: weights.s, biases: weights.b,
                            tokens: tokBuf, x: xBuf, t: tokens.count, d: d, streams: streams)
        }
        let x = xBuf.contents().bindMemory(to: Float.self, capacity: tokens.count * streams * d)
        for (t, tok) in tokens.enumerated() {
            let row = weights.rows[Int(tok)]
            for i in 0..<d {
                let g = i / Quantization.groupSize
                let want = Float(row.packed[i]) * Float(bf16Bits: row.scales[g]) + Float(bf16Bits: row.biases[g])
                for s in 0..<streams {
                    let v = x[(t * streams + s) * d + i]
                    #expect(abs(v - want) <= 1e-6 * max(1, abs(want)), "t=\(t) s=\(s) i=\(i)")
                }
            }
        }
    }

    /// Format 2.0: BF16 embedding rows (`token_embd.bin`, read with pread),
    /// widened into every stream. Exact. The rows start 2 bytes in, the
    /// smallest offset the wrapper allows.
    @Test(arguments: [1, 5])
    func embedBF16FillsEveryStream(tokens: Int) throws {
        let (d, streams) = (2048, 4)
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        var rng = SeedTree(0x5A4).key("qwen4-embed-bf16-\(tokens)")
        let bits = (0..<(tokens * d)).map { _ in Quantization.bf16Bits(rng.uniform(-0.2, 0.2)) }
        let padded: [UInt16] = [0x7FC0] + bits
        let rows = ctx.device.makeBuffer(bytes: padded, length: padded.count * 2, options: .storageModeShared)!
        let xBuf = ctx.device.makeBuffer(length: tokens * streams * d * 4, options: .storageModeShared)!
        Self.run(ctx) { cb in
            lin.encodeEmbedBF16(commandBuffer: cb, rows: rows, rowsOffset: 2, x: xBuf, t: tokens, d: d,
                                streams: streams)
        }
        let x = Array(UnsafeBufferPointer(start: xBuf.contents().bindMemory(to: Float.self,
                                                                             capacity: tokens * streams * d),
                                          count: tokens * streams * d))
        var want = [Float]()
        for t in 0..<tokens {
            let row = bits[(t * d)..<((t + 1) * d)].map(Quantization.bf16ToFloat)
            for _ in 0..<streams { want += row }
        }
        #expect(x == want)
    }

    @Test func glueKernels() throws {
        let (t, d) = (3, 2048)
        let ctx = try MetalContext()
        let lin = try Qwen4Linear(context: ctx)
        var rng = SeedTree(0x5A4).key("qwen4-glue")
        let g16 = (0..<(t * d)).map { _ in Float16(rng.uniform(-4.0, 4.0)) }
        let u16 = (0..<(t * d)).map { _ in Float16(rng.uniform(-2.0, 2.0)) }
        let gate16 = (0..<(t * 2)).map { _ in Float16(rng.uniform(-3.0, 3.0)) }
        let y0 = (0..<(t * d)).map { _ in rng.uniform(-1.0, 1.0) }
        let gBuf = Fp16Buffer.make(ctx.device, halves: g16)!
        let uBuf = Fp16Buffer.make(ctx.device, halves: u16)!
        let gateBuf = Fp16Buffer.make(ctx.device, halves: gate16)!
        let actBuf = Fp16Buffer.make(ctx.device, count: t * d)!
        let wideBuf = ctx.device.makeBuffer(length: t * d * 4, options: .storageModeShared)!
        let yBuf = ctx.device.makeBuffer(bytes: y0, length: t * d * 4, options: .storageModeShared)!
        Self.run(ctx) { cb in
            lin.encodeSiluMul(commandBuffer: cb, gate: gBuf, up: uBuf, out: actBuf, count: t * d)
            lin.encodeWiden(commandBuffer: cb, src: gBuf, dst: wideBuf, count: t * d)
            lin.encodeSharedAdd(commandBuffer: cb, y: yBuf, sd: uBuf, gate: gateBuf, gateStride: 2, t: t, d: d)
        }
        let act = Fp16Buffer.read(actBuf, count: t * d)
        let wide = wideBuf.contents().bindMemory(to: Float.self, capacity: t * d)
        let y = yBuf.contents().bindMemory(to: Float.self, capacity: t * d)
        func sigmoid(_ v: Float) -> Float { 1 / (1 + exp(-v)) }
        for i in 0..<(t * d) {
            let g = Float(g16[i]), u = Float(u16[i])
            let wantAct = Float(Float16(g * sigmoid(g) * u))
            #expect(abs(act[i] - wantAct) <= 2e-3 * max(1, abs(wantAct)))
            #expect(wide[i] == g)
            let wantY = y0[i] + sigmoid(Float(gate16[(i / d) * 2])) * u
            #expect(abs(y[i] - wantY) <= 1e-5 * max(1, abs(wantY)))
        }
    }
}

private extension Float {
    init(bf16Bits bits: UInt16) { self = Float(bitPattern: UInt32(bits) << 16) }
}
