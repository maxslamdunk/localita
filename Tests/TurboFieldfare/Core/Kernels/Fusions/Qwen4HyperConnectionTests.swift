import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

fileprivate func floatBuffer(_ device: MTLDevice, _ values: [Float]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
fileprivate func floatBuffer(_ device: MTLDevice, count: Int) -> MTLBuffer {
    device.makeBuffer(length: max(4, count * 4), options: .storageModeShared)!
}
fileprivate func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
    Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
}
fileprivate func bf16Buffer(_ device: MTLDevice, _ bits: [UInt16]) -> MTLBuffer {
    bits.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
fileprivate func byteBuffer(_ device: MTLDevice, _ bytes: [UInt8]) -> MTLBuffer {
    bytes.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
/// BF16-rounded random weights: (bits for the GPU, floats for the reference).
fileprivate func bf16Weights(_ rng: inout SplitMix64, _ count: Int, _ lo: Float, _ hi: Float) -> ([UInt16], [Float]) {
    let bits = (0..<count).map { _ in Quantization.bf16Bits(rng.uniform(lo, hi)) }
    return (bits, bits.map(Quantization.bf16ToFloat))
}
fileprivate func halfRounded(_ values: [Float]) -> [Float] { values.map { Float(Float16($0)) } }

/// Qwen4 hyper-connection kernels against `Qwen4HyperConnectionRef`.
@Suite(.serialized) struct Qwen4HyperConnectionTests {
    static let D = 2048, S = 4, R = 256, W = 8192

    /// Norm, down activation, mix (with and without inject) and inject, each
    /// fed the same inputs as the reference, for T tokens.
    @Test(arguments: [1, 3])
    func piecewiseKernelsMatchReference(tokens: Int) throws {
        let ctx = try MetalContext()
        let hc = try Qwen4HyperConnection(context: ctx)
        var rng = SeedTree(0x4C01).key("qwen4-hc-piecewise-\(tokens)")
        let x = (0..<(tokens * Self.W)).map { _ in rng.uniform(-2, 2) }
        let (wBits, w) = bf16Weights(&rng, Self.W, 0.5, 1.5)
        let d = halfRounded((0..<(tokens * 260)).map { _ in rng.uniform(-6, 6) })
        let up = halfRounded((0..<(tokens * Self.W)).map { _ in rng.uniform(-4, 4) })
        let o = halfRounded((0..<(tokens * Self.D)).map { _ in rng.uniform(-3, 3) })

        let xBuf = floatBuffer(ctx.device, x)
        let wBuf = bf16Buffer(ctx.device, wBits)
        let nBuf = Fp16Buffer.make(ctx.device, count: tokens * Self.W)!
        let invBuf = floatBuffer(ctx.device, count: tokens * Self.S)
        let dBuf = Fp16Buffer.make(ctx.device, values: d)!
        let aBuf = Fp16Buffer.make(ctx.device, count: tokens * Self.R)!
        let upBuf = Fp16Buffer.make(ctx.device, values: up)!
        let hBuf = Fp16Buffer.make(ctx.device, count: tokens * Self.D)!
        let injBuf = floatBuffer(ctx.device, count: tokens * Self.S)
        let hFinalBuf = Fp16Buffer.make(ctx.device, count: tokens * Self.D)!
        // The final mixer's d has 256 rows: take the first 256 of each token.
        let dFinal = (0..<tokens).flatMap { t in d[(t * 260)..<(t * 260 + 256)] }
        let dFinalBuf = Fp16Buffer.make(ctx.device, values: dFinal)!
        let oBuf = Fp16Buffer.make(ctx.device, values: o)!

        let cb = ctx.queue.makeCommandBuffer()!
        hc.encodeNorm(commandBuffer: cb, x: xBuf, hcNorm: wBuf, n: nBuf, invRms: invBuf, tokenCount: tokens)
        hc.encodeDownAct(commandBuffer: cb, d: dBuf, a: aBuf, tokenCount: tokens)
        hc.encodeMix(commandBuffer: cb, x: xBuf, hcNorm: wBuf, invRms: invBuf, up: upBuf, d: dBuf,
                     h: hBuf, inject: injBuf, tokenCount: tokens)
        hc.encodeMix(commandBuffer: cb, x: xBuf, hcNorm: wBuf, invRms: invBuf, up: upBuf, d: dFinalBuf,
                     h: hFinalBuf, inject: nil, tokenCount: tokens, dStride: 256)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let (nRef, invRef) = Qwen4HyperConnectionRef.norm(x: x, weight: w, tokens: tokens)
        #expect(RelError.compute(actual: Fp16Buffer.read(nBuf, count: tokens * Self.W), reference: nRef)
                < Tolerance.fp16Reduction)
        #expect(RelError.compute(actual: readFloats(invBuf, count: tokens * Self.S), reference: invRef)
                < Tolerance.identity)
        let aRef = Qwen4HyperConnectionRef.downAct(d: d, tokens: tokens, dRows: 260)
        #expect(RelError.compute(actual: Fp16Buffer.read(aBuf, count: tokens * Self.R), reference: aRef)
                < Tolerance.fp16Reduction)
        let (hRef, injRef) = Qwen4HyperConnectionRef.mix(n: nRef, up: up, d: d, tokens: tokens, dRows: 260)
        #expect(RelError.compute(actual: Fp16Buffer.read(hBuf, count: tokens * Self.D), reference: hRef)
                < Tolerance.fp16Reduction)
        #expect(RelError.compute(actual: readFloats(injBuf, count: tokens * Self.S), reference: injRef)
                < Tolerance.identity)
        // Without inject the mix is identical (it reads only d[:, 256:260] for inject).
        #expect(Fp16Buffer.readHalf(hFinalBuf, count: tokens * Self.D)
                == Fp16Buffer.readHalf(hBuf, count: tokens * Self.D))

        // Inject with FP16 and FP32 o.
        let injected = Qwen4HyperConnectionRef.inject(x: x, inject: injRef, o: o, tokens: tokens)
        for useFloat in [false, true] {
            let xb = floatBuffer(ctx.device, x)
            let ob = useFloat ? floatBuffer(ctx.device, o) : oBuf
            let cb2 = ctx.queue.makeCommandBuffer()!
            hc.encodeInject(commandBuffer: cb2, x: xb, inject: injBuf, o: ob, oIsFloat: useFloat,
                            tokenCount: tokens)
            cb2.commit(); cb2.waitUntilCompleted()
            #expect(RelError.compute(actual: readFloats(xb, count: tokens * Self.W), reference: injected)
                    < Tolerance.identity)
        }
    }

    /// Format 2.0's F32 `hc_*_norm`: `qwen4_hc_norm_f32` and `qwen4_hc_mix_f32`
    /// give the BF16 kernels' output bit for bit on BF16-representable
    /// weights, and match the reference on arbitrary F32 weights.
    @Test(arguments: [1, 5])
    func f32NormWeightsMatchBF16AndReference(tokens: Int) throws {
        let ctx = try MetalContext()
        let hc16 = try Qwen4HyperConnection(context: ctx)
        let hc32 = try Qwen4HyperConnection(context: ctx, format: .gguf)
        var rng = SeedTree(0x4C02).key("qwen4-hc-f32-\(tokens)")
        let x = (0..<(tokens * Self.W)).map { _ in rng.uniform(-2, 2) }
        let (wBits, w) = bf16Weights(&rng, Self.W, 0.5, 1.5)
        let wF32 = (0..<Self.W).map { _ in rng.uniform(0.5, 1.5) }
        let d = halfRounded((0..<(tokens * 260)).map { _ in rng.uniform(-6, 6) })
        let up = halfRounded((0..<(tokens * Self.W)).map { _ in rng.uniform(-4, 4) })

        func run(_ hc: Qwen4HyperConnection, _ weight: MTLBuffer) -> (n: [UInt16], h: [UInt16], inj: [Float]) {
            let xBuf = floatBuffer(ctx.device, x)
            let nBuf = Fp16Buffer.make(ctx.device, count: tokens * Self.W)!
            let invBuf = floatBuffer(ctx.device, count: tokens * Self.S)
            let hBuf = Fp16Buffer.make(ctx.device, count: tokens * Self.D)!
            let injBuf = floatBuffer(ctx.device, count: tokens * Self.S)
            let cb = ctx.queue.makeCommandBuffer()!
            hc.encodeNorm(commandBuffer: cb, x: xBuf, hcNorm: weight, n: nBuf, invRms: invBuf, tokenCount: tokens)
            hc.encodeMix(commandBuffer: cb, x: xBuf, hcNorm: weight, invRms: invBuf,
                         up: Fp16Buffer.make(ctx.device, values: up)!, d: Fp16Buffer.make(ctx.device, values: d)!,
                         h: hBuf, inject: injBuf, tokenCount: tokens)
            cb.commit(); cb.waitUntilCompleted()
            return (Fp16Buffer.readHalf(nBuf, count: tokens * Self.W).map(\.bitPattern),
                    Fp16Buffer.readHalf(hBuf, count: tokens * Self.D).map(\.bitPattern),
                    readFloats(injBuf, count: tokens * Self.S))
        }
        let a = run(hc16, bf16Buffer(ctx.device, wBits))
        let b = run(hc32, floatBuffer(ctx.device, w))
        #expect(a.n == b.n)
        #expect(a.h == b.h)
        #expect(a.inj == b.inj)

        let c = run(hc32, floatBuffer(ctx.device, wF32))
        let (nRef, _) = Qwen4HyperConnectionRef.norm(x: x, weight: wF32, tokens: tokens)
        let (hRef, injRef) = Qwen4HyperConnectionRef.mix(n: nRef, up: up, d: d, tokens: tokens, dRows: 260)
        #expect(RelError.compute(actual: c.n.map { Float(Float16(bitPattern: $0)) }, reference: nRef)
                < Tolerance.fp16Reduction)
        #expect(RelError.compute(actual: c.h.map { Float(Float16(bitPattern: $0)) }, reference: hRef)
                < Tolerance.fp16Reduction)
        #expect(RelError.compute(actual: c.inj, reference: injRef) < Tolerance.identity)
    }

    @Test func broadcastCopiesEmbeddingToEveryStream() throws {
        let ctx = try MetalContext()
        let hc = try Qwen4HyperConnection(context: ctx)
        var rng = SeedTree(0x4C02).key("qwen4-hc-broadcast")
        let tokens = 2
        let e = halfRounded((0..<(tokens * Self.D)).map { _ in rng.uniform(-1, 1) })
        let eBuf = Fp16Buffer.make(ctx.device, values: e)!
        let xBuf = floatBuffer(ctx.device, count: tokens * Self.W)
        let cb = ctx.queue.makeCommandBuffer()!
        hc.encodeBroadcast(commandBuffer: cb, e: eBuf, x: xBuf, tokenCount: tokens)
        cb.commit(); cb.waitUntilCompleted()
        let expected = (0..<tokens).flatMap { t in
            (0..<Self.S).flatMap { _ in e[(t * Self.D)..<((t + 1) * Self.D)] }
        }
        #expect(readFloats(xBuf, count: tokens * Self.W) == expected)
    }

    /// The whole hyper-connection with the real 8-bit GEMV between the
    /// kernels: norm → W_down (260 × 8192) → act → W_up (8192 × 256) → mix,
    /// against the dense FP64 reference on the dequantized weights. Also the
    /// final mixer (256 rows, no inject).
    @Test(arguments: [false, true])
    func composedWithInt8GEMVMatchesReference(finalMixer: Bool) throws {
        let ctx = try MetalContext()
        let hc = try Qwen4HyperConnection(context: ctx)
        let gemv = try DequantInt8GEMV(context: ctx)
        var rng = SeedTree(0x4C03).key("qwen4-hc-composed-\(finalMixer)")
        let dRows = finalMixer ? 256 : 260

        func quantized(rows: Int, cols: Int, amplitude: Float)
            -> (w: [UInt8], s: [UInt16], b: [UInt16], dense: [Float]) {
            var w = [UInt8](), s = [UInt16](), b = [UInt16](), dense = [Float]()
            for _ in 0..<rows {
                let row = (0..<cols).map { _ in rng.uniform(-amplitude, amplitude) }
                let q = Quantization.quantizeInt8Affine(row)
                w += q.packed; s += q.scales; b += q.biases
                dense += Quantization.dequantizeInt8Affine(q, n: cols)
            }
            return (w, s, b, dense)
        }
        let down = quantized(rows: dRows, cols: Self.W, amplitude: 0.04)
        let upW = quantized(rows: Self.W, cols: Self.R, amplitude: 0.25)
        let x = (0..<Self.W).map { _ in rng.uniform(-3, 3) }
        let (normBits, norm) = bf16Weights(&rng, Self.W, 0.5, 1.5)

        let xBuf = floatBuffer(ctx.device, x)
        let normBuf = bf16Buffer(ctx.device, normBits)
        let nBuf = Fp16Buffer.make(ctx.device, count: Self.W)!
        let invBuf = floatBuffer(ctx.device, count: Self.S)
        let dBuf = Fp16Buffer.make(ctx.device, count: dRows)!
        let aBuf = Fp16Buffer.make(ctx.device, count: Self.R)!
        let uBuf = Fp16Buffer.make(ctx.device, count: Self.W)!
        let hBuf = Fp16Buffer.make(ctx.device, count: Self.D)!
        let injBuf = floatBuffer(ctx.device, count: Self.S)

        let cb = ctx.queue.makeCommandBuffer()!
        hc.encodeNorm(commandBuffer: cb, x: xBuf, hcNorm: normBuf, n: nBuf, invRms: invBuf, tokenCount: 1)
        gemv.encode(commandBuffer: cb, weights: byteBuffer(ctx.device, down.w),
                    scales: bf16Buffer(ctx.device, down.s), biases: bf16Buffer(ctx.device, down.b),
                    x: nBuf, y: dBuf, m: UInt32(dRows), n: UInt32(Self.W))
        hc.encodeDownAct(commandBuffer: cb, d: dBuf, a: aBuf, tokenCount: 1, dStride: UInt32(dRows))
        gemv.encode(commandBuffer: cb, weights: byteBuffer(ctx.device, upW.w),
                    scales: bf16Buffer(ctx.device, upW.s), biases: bf16Buffer(ctx.device, upW.b),
                    x: aBuf, y: uBuf, m: UInt32(Self.W), n: UInt32(Self.R))
        hc.encodeMix(commandBuffer: cb, x: xBuf, hcNorm: normBuf, invRms: invBuf, up: uBuf, d: dBuf,
                     h: hBuf, inject: finalMixer ? nil : injBuf, tokenCount: 1, dStride: UInt32(dRows))
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let (hRef, injRef) = Qwen4HyperConnectionRef.apply(x: x, hcNorm: norm, wDown: down.dense,
                                                           wUp: upW.dense, tokens: 1, dRows: dRows)
        #expect(RelError.compute(actual: Fp16Buffer.read(hBuf, count: Self.D), reference: hRef)
                < Tolerance.fp16ChainedReduction)
        if !finalMixer {
            #expect(RelError.compute(actual: readFloats(injBuf, count: Self.S), reference: injRef)
                    < Tolerance.fp16ChainedReduction)
        }
    }
}
