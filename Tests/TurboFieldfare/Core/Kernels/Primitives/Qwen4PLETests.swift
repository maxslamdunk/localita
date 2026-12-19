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
fileprivate func halfRounded(_ values: [Float]) -> [Float] { values.map { Float(Float16($0)) } }

/// Qwen4 n-gram PLE kernels against `Qwen4PLERef`.
@Suite(.serialized) struct Qwen4PLETests {
    typealias Ref = Qwen4PLERef
    static let C = 8192, D = 2048

    /// 16 records per token from `Quantization.quantizeInt4Affine`, dequantized
    /// by the kernel and by the reference. Bit-exact: both are one FMA per
    /// value from the same BF16 scale and bias, rounded once to FP16.
    @Test func dequantRowsMatchReference() throws {
        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        var rng = SeedTree(0x9E10).key("qwen4-ple-dequant")
        let tokens = 3
        var bytes = [UInt8]()
        var expected = [Float]()
        for _ in 0..<(tokens * 16) {
            let record = Ref.makeRecord((0..<128).map { _ in rng.uniform(-0.2, 0.2) })
            bytes += record
            expected += Ref.dequantRecord(record)
        }
        #expect(bytes.count == tokens * 16 * 72)
        let rows = bytes.withUnsafeBytes {
            ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
        let eBuf = Fp16Buffer.make(ctx.device, count: tokens * 2048)!
        let cb = ctx.queue.makeCommandBuffer()!
        ple.encodeDequantRows(commandBuffer: cb, rows: rows, e: eBuf, tokenCount: tokens)
        cb.commit(); cb.waitUntilCompleted()
        #expect(Fp16Buffer.read(eBuf, count: tokens * 2048) == halfRounded(expected))
    }

    /// Format 2.0: 136 B GGUF Q8_0 rows (`ngram.bin`), decoded by
    /// `qwen4_ple_dequant_rows_q8_0`, against `GGUFResidentReference`'s Q8_0
    /// decode rounded once to FP16. Bit-exact. The rows start at an offset of
    /// 2 bytes (the smallest alignment the wrapper allows).
    @Test func q8_0RowsMatchReference() throws {
        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx, format: .gguf)
        #expect(ple.rowBytes == 136)
        var rng = SeedTree(0x9E12).key("qwen4-ple-q8_0")
        let tokens = 5
        let bytes = Qwen4GGUFLinearTests.randomRows(.q8_0, rows: tokens * 16, cols: 128, rng: &rng)
        #expect(bytes.count == tokens * 16 * 136)
        let expected = GGUFResidentType.q8_0.dequantize(bytes, rows: tokens * 16, cols: 128)
        let padded = [0, 0] + bytes
        let rows = padded.withUnsafeBytes {
            ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
        let eBuf = Fp16Buffer.make(ctx.device, count: tokens * 2048)!
        let cb = ctx.queue.makeCommandBuffer()!
        ple.encodeDequantRows(commandBuffer: cb, rows: rows, rowsOffset: 2, e: eBuf, tokenCount: tokens)
        cb.commit(); cb.waitUntilCompleted()
        #expect(Fp16Buffer.read(eBuf, count: tokens * 2048) == halfRounded(expected))
    }

    /// Format 2.0's F32 PLE norms (`ple_norm_{key,query,conv}`) holding the
    /// same values as the BF16 ones give the 1.x kernels' output bit for bit:
    /// both instantiations widen to the same float.
    @Test(arguments: [(7, true), (1, true)])
    func f32NormsMatchBF16Bitwise(tokens: Int, warmState: Bool) throws {
        let ctx = try MetalContext()
        let inp = Self.makeInputs(tokens: tokens, warmState: warmState, label: "qwen4-ple-f32-\(tokens)")
        let bf16 = Self.runGPU(ctx, try Qwen4PLE(context: ctx), inp, tokens: tokens, stepwise: false)
        let f32 = Self.runGPU(ctx, try Qwen4PLE(context: ctx, format: .gguf), inp, tokens: tokens,
                              stepwise: false, f32Norms: true)
        #expect(f32.x == bf16.x)
        #expect(f32.state == bf16.state)
        #expect(bf16.x != inp.x)
    }

    struct Inputs {
        var key: [Float], value: [Float], x: [Float]
        var nk: [UInt16], nq: [UInt16], nc: [UInt16], w: [UInt16]
        var state: [Float]
    }

    static func makeInputs(tokens: Int, warmState: Bool, label: String) -> Inputs {
        var rng = SeedTree(0x9E11).key(label)
        func bf16(_ n: Int, _ lo: Float, _ hi: Float) -> [UInt16] {
            (0..<n).map { _ in Quantization.bf16Bits(rng.uniform(lo, hi)) }
        }
        let key = halfRounded((0..<(tokens * C)).map { _ in rng.uniform(-2, 2) })
        let value = halfRounded((0..<(tokens * D)).map { _ in rng.uniform(-1, 1) })
        let x = (0..<(tokens * C)).map { _ in rng.uniform(-3, 3) }
        let state = warmState ? (0..<(Ref.stateLength * C)).map { _ in rng.uniform(-1.5, 1.5) }
                              : [Float](repeating: 0, count: Ref.stateLength * C)
        return Inputs(key: key, value: value, x: x,
                      nk: bf16(C, 0.5, 1.5), nq: bf16(C, 0.5, 1.5), nc: bf16(C, 0.5, 1.5),
                      w: bf16(C * 4, -0.6, 0.6), state: state)
    }

    /// Runs gate + conv over `tokens`, either in one call or one token per
    /// command buffer (decode), and returns the new X and state.
    static func runGPU(_ ctx: MetalContext, _ ple: Qwen4PLE, _ inp: Inputs, tokens: Int,
                       stepwise: Bool, f32Norms: Bool = false) -> (x: [Float], state: [Float]) {
        let xBuf = floatBuffer(ctx.device, inp.x)
        let keyBuf = Fp16Buffer.make(ctx.device, values: inp.key)!
        let valueBuf = Fp16Buffer.make(ctx.device, values: inp.value)!
        let stateBuf = floatBuffer(ctx.device, inp.state)
        let coefBuf = floatBuffer(ctx.device, count: tokens * 8)
        func norm(_ bits: [UInt16]) -> MTLBuffer {
            f32Norms ? floatBuffer(ctx.device, bits.map(Quantization.bf16ToFloat)) : bf16Buffer(ctx.device, bits)
        }
        let nk = norm(inp.nk), nq = norm(inp.nq)
        let nc = norm(inp.nc), w = bf16Buffer(ctx.device, inp.w)
        let chunks: [(Int, Int)] = stepwise ? (0..<tokens).map { ($0, 1) } : [(0, tokens)]
        for (start, count) in chunks {
            let cb = ctx.queue.makeCommandBuffer()!
            ple.encodeGate(commandBuffer: cb,
                           key: keyBuf, keyOffset: start * C * 2,
                           value: valueBuf, valueOffset: start * D * 2,
                           x: xBuf, xOffset: start * C * 4,
                           normKey: nk, normQuery: nq, coef: coefBuf, tokenCount: count)
            ple.encodeConvAdd(commandBuffer: cb,
                              value: valueBuf, valueOffset: start * D * 2,
                              coef: coefBuf, normConv: nc, convWeight: w, convState: stateBuf,
                              x: xBuf, xOffset: start * C * 4, tokenCount: count)
            cb.commit(); cb.waitUntilCompleted()
        }
        return (readFloats(xBuf, count: tokens * C), readFloats(stateBuf, count: Ref.stateLength * C))
    }

    /// Prefill in one call and decode one token at a time, from a zero state
    /// and from a warm one, against the reference; and the two GPU paths
    /// against each other (same math per token, so bit-identical).
    @Test(arguments: [(12, false), (5, true), (1, true)])
    func gateAndConvMatchReference(tokens: Int, warmState: Bool) throws {
        let ctx = try MetalContext()
        let ple = try Qwen4PLE(context: ctx)
        let inp = Self.makeInputs(tokens: tokens, warmState: warmState, label: "qwen4-ple-\(tokens)-\(warmState)")
        let ref = Ref.apply(key: inp.key, value: inp.value, x: inp.x,
                            normKey: inp.nk.map(Quantization.bf16ToFloat),
                            normQuery: inp.nq.map(Quantization.bf16ToFloat),
                            normConv: inp.nc.map(Quantization.bf16ToFloat),
                            convWeight: inp.w.map(Quantization.bf16ToFloat),
                            state: inp.state, tokens: tokens)
        let oneShot = Self.runGPU(ctx, ple, inp, tokens: tokens, stepwise: false)
        let stepwise = Self.runGPU(ctx, ple, inp, tokens: tokens, stepwise: true)

        // The PLE delta, so the comparison is not diluted by X itself.
        let refDelta = zip(ref.x, inp.x).map { $0 - $1 }
        let gpuDelta = zip(oneShot.x, inp.x).map { $0 - $1 }
        #expect(RelError.compute(actual: gpuDelta, reference: refDelta) < Tolerance.identity)
        #expect(RelError.compute(actual: oneShot.state, reference: ref.state) < Tolerance.identity)
        #expect(stepwise.x == oneShot.x)
        #expect(stepwise.state == oneShot.state)
    }
}
