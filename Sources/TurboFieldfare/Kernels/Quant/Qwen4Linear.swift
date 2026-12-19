import Foundation
import Metal

/// Mirrors `struct Qwen4LinearParams` in `qwen4_linear.metal`.
struct Qwen4LinearParams: Sendable, Equatable {
    var m: UInt32
    var n: UInt32
    var t: UInt32
    var xStride: UInt32
    var yStride: UInt32
}

/// Wrapper for `qwen4_linear.metal`: the runner's glue around the GGUF
/// projections (`Qwen4GGUFLinear`). The BF16 embedding rows into the
/// hyper-connection streams, FP16 → FP32 widening, SiLU-multiply and the
/// gated shared-expert add.
final class Qwen4Linear {
    private let psoEmbedBF16: MTLComputePipelineState
    private let psoWiden: MTLComputePipelineState
    private let psoSiluMul: MTLComputePipelineState
    private let psoSharedAdd: MTLComputePipelineState

    init(context: MetalContext) throws {
        psoEmbedBF16 = try context.pipeline("qwen4_embed_bf16_streams")
        psoWiden = try context.pipeline("qwen4_f16_to_f32")
        psoSiluMul = try context.pipeline("qwen4_silu_mul_f16")
        psoSharedAdd = try context.pipeline("qwen4_shared_add")
    }

    private static func threads(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState, _ count: Int) {
        let width = min(256, pso.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// `X[t, s, :] = rows[t, :]` widened from BF16, for each of
    /// `streams` streams. `rows` holds the `t` tokens' embedding rows, BF16
    /// `[t, d]`, in token order (read from `token_embd.bin`); its offset must
    /// be even. `X` FP32 `[t, streams, d]`. Exact.
    func encodeEmbedBF16(commandBuffer: MTLCommandBuffer,
                         rows: MTLBuffer, rowsOffset: Int = 0,
                         x: MTLBuffer, xOffset: Int = 0,
                         t: Int, d: Int = 2048, streams: Int = 4) {
        precondition(rowsOffset % 2 == 0 && t > 0)
        var p = Qwen4LinearParams(m: UInt32(streams), n: UInt32(d), t: UInt32(t), xStride: 0, yStride: 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoEmbedBF16)
        enc.setBuffer(rows, offset: rowsOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBytes(&p, length: MemoryLayout<Qwen4LinearParams>.stride, index: 2)
        Self.threads(enc, psoEmbedBF16, t * d)
        enc.endEncoding()
    }

    /// FP16 → FP32, `count` elements.
    func encodeWiden(commandBuffer: MTLCommandBuffer,
                     src: MTLBuffer, srcOffset: Int = 0,
                     dst: MTLBuffer, dstOffset: Int = 0,
                     count: Int) {
        var c = UInt32(count)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoWiden)
        enc.setBuffer(src, offset: srcOffset, index: 0)
        enc.setBuffer(dst, offset: dstOffset, index: 1)
        enc.setBytes(&c, length: 4, index: 2)
        Self.threads(enc, psoWiden, count)
        enc.endEncoding()
    }

    /// `out = silu(g) * u`, FP16, `count` elements.
    func encodeSiluMul(commandBuffer: MTLCommandBuffer,
                       gate: MTLBuffer, gateOffset: Int = 0,
                       up: MTLBuffer, upOffset: Int = 0,
                       out: MTLBuffer, outOffset: Int = 0,
                       count: Int) {
        var c = UInt32(count)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoSiluMul)
        enc.setBuffer(gate, offset: gateOffset, index: 0)
        enc.setBuffer(up, offset: upOffset, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        enc.setBytes(&c, length: 4, index: 3)
        Self.threads(enc, psoSiluMul, count)
        enc.endEncoding()
    }

    /// `y[t, i] += sigmoid(gate[t * gateStride]) * sd[t, i]`; `y` FP32 and
    /// `sd` FP16, both `[t, d]`; `gate` FP16.
    func encodeSharedAdd(commandBuffer: MTLCommandBuffer,
                         y: MTLBuffer, yOffset: Int = 0,
                         sd: MTLBuffer, sdOffset: Int = 0,
                         gate: MTLBuffer, gateOffset: Int = 0,
                         gateStride: Int = 1,
                         t: Int, d: Int = 2048) {
        var p = Qwen4LinearParams(m: UInt32(d), n: 0, t: UInt32(t), xStride: UInt32(gateStride), yStride: 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoSharedAdd)
        enc.setBuffer(y, offset: yOffset, index: 0)
        enc.setBuffer(sd, offset: sdOffset, index: 1)
        enc.setBuffer(gate, offset: gateOffset, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4LinearParams>.stride, index: 3)
        Self.threads(enc, psoSharedAdd, t * d)
        enc.endEncoding()
    }
}
