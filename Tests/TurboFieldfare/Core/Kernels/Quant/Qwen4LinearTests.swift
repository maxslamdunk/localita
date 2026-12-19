import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// `qwen4_linear.metal` against CPU references: the BF16 stream embedding
/// exactly, and the glue kernels elementwise. (The projections are GGUF,
/// tested in `Qwen4GGUFLinearTests`.)
@Suite(.serialized) struct Qwen4LinearTests {

    private static func run(_ ctx: MetalContext, _ body: (MTLCommandBuffer) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        body(cb)
        cb.commit()
        cb.waitUntilCompleted()
    }

    /// BF16 embedding rows (`token_embd.bin`, read with pread),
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
