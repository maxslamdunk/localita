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

/// Wrapper for `qwen4_linear.metal`: the 8-bit T-token matmul, the 8-bit
/// embedding into the hyper-connection streams, and the runner's glue.
///
/// Quantized weights are MLX affine 8-bit, group 64: `W` is `m × n` bytes,
/// `scales` and `biases` BF16 `m × n/64`.
final class Qwen4Linear {
    static let groupSize = 64

    /// Lets one-token products take `qwen4_int8_gemv_f16`. Off only to A/B
    /// it against the T-token matmul.
    var gemvEnabled = true

    /// Lets prefill chunks of at least `mppMinTokens` take
    /// `qwen4_mpp_int8_affine_f16` on the matrix units, where the device has
    /// them. Off only to A/B it against the T-token matmul.
    var mppEnabled = true
    static let mppMinTokens = 16
    /// Nil where the device or toolchain has no tensor ops.
    private let psoMPP: MTLComputePipelineState?

    private let psoMatmul: MTLComputePipelineState
    private let psoGemv: MTLComputePipelineState
    private let psoEmbed: MTLComputePipelineState
    private let psoEmbedBF16: MTLComputePipelineState
    private let psoWiden: MTLComputePipelineState
    private let psoSiluMul: MTLComputePipelineState
    private let psoSharedAdd: MTLComputePipelineState

    init(context: MetalContext) throws {
        psoMatmul = try context.pipeline("qwen4_int8_mm_f16")
        psoGemv = try context.pipeline("qwen4_int8_gemv_f16")
        psoEmbed = try context.pipeline("qwen4_embed_int8_streams")
        psoEmbedBF16 = try context.pipeline("qwen4_embed_bf16_streams")
        psoWiden = try context.pipeline("qwen4_f16_to_f32")
        psoSiluMul = try context.pipeline("qwen4_silu_mul_f16")
        psoSharedAdd = try context.pipeline("qwen4_shared_add")
        psoMPP = (try? MetalContext.privateLibrary(device: context.device, module: "tensorops"))
            .flatMap { $0.makeFunction(name: "qwen4_mpp_int8_affine_f16") }
            .flatMap { try? context.device.makeComputePipelineState(function: $0) }
    }

    /// Whether this device can run the matrix-unit prefill kernel at all.
    var hasMPP: Bool { psoMPP != nil }

    private static func threads(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState, _ count: Int) {
        let width = min(256, pso.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// `y[t, r] = W · x[t]` for `t` tokens. `x` FP16 `[t, xStride]`, `y` FP16
    /// `[t, yStride]`; strides default to `n` and `m`.
    func encodeMatmul(commandBuffer: MTLCommandBuffer,
                      weights: MTLBuffer, weightsOffset: Int = 0,
                      scales: MTLBuffer, scalesOffset: Int = 0,
                      biases: MTLBuffer, biasesOffset: Int = 0,
                      x: MTLBuffer, xOffset: Int = 0,
                      y: MTLBuffer, yOffset: Int = 0,
                      m: Int, n: Int, t: Int,
                      xStride: Int? = nil, yStride: Int? = nil) {
        precondition(n % Self.groupSize == 0 && m > 0 && t > 0)
        var p = Qwen4LinearParams(m: UInt32(m), n: UInt32(n), t: UInt32(t),
                                  xStride: UInt32(xStride ?? n), yStride: UInt32(yStride ?? m))
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        // One token takes the GEMV, whose `uint4` weight loads need a 16-byte
        // aligned weight offset and `half4` x loads an 8-byte aligned x.
        let gemv = gemvEnabled && t == 1 && Self.usesGEMV(weightsOffset: weightsOffset, xOffset: xOffset)
        // Prefill chunks take the matrix units, whose `uchar4` weight loads
        // need a 4-byte aligned weight offset, in 128-column tiles.
        let mpp = !gemv && mppEnabled && psoMPP != nil
            && Self.usesMPP(t: t, n: n, weightsOffset: weightsOffset)
        enc.setComputePipelineState(gemv ? psoGemv : mpp ? psoMPP! : psoMatmul)
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
        enc.setBuffer(scales, offset: scalesOffset, index: 1)
        enc.setBuffer(biases, offset: biasesOffset, index: 2)
        enc.setBuffer(x, offset: xOffset, index: 3)
        enc.setBuffer(y, offset: yOffset, index: 4)
        enc.setBytes(&p, length: MemoryLayout<Qwen4LinearParams>.stride, index: 5)
        if gemv {
            enc.dispatchThreadgroups(MTLSize(width: (m + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        } else if mpp, let pso = psoMPP {
            enc.dispatchThreadgroups(MTLSize(width: (m + 63) / 64, height: (t + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: pso.threadExecutionWidth * 4,
                                                                    height: 1, depth: 1))
        } else {
            enc.dispatchThreadgroups(MTLSize(width: (m + 7) / 8, height: (t + 7) / 8, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    /// Whether a `t`-token product can take the matrix-unit kernel.
    static func usesMPP(t: Int, n: Int, weightsOffset: Int) -> Bool {
        t >= mppMinTokens && n % 128 == 0 && weightsOffset % 4 == 0
    }

    /// Whether a one-token product can take the GEMV's wide loads.
    static func usesGEMV(weightsOffset: Int, xOffset: Int) -> Bool {
        weightsOffset % 16 == 0 && xOffset % 8 == 0
    }

    /// `X[t, s, :] = dequant8(table[tokens[t]])` for each of `streams`
    /// streams. `tokens` is UInt32 `[t]`; `X` FP32 `[t, streams, d]`.
    func encodeEmbed(commandBuffer: MTLCommandBuffer,
                     table: MTLBuffer, tableOffset: Int = 0,
                     scales: MTLBuffer, scalesOffset: Int = 0,
                     biases: MTLBuffer, biasesOffset: Int = 0,
                     tokens: MTLBuffer, tokensOffset: Int = 0,
                     x: MTLBuffer, xOffset: Int = 0,
                     t: Int, d: Int = 2048, streams: Int = 4) {
        var p = Qwen4LinearParams(m: UInt32(streams), n: UInt32(d), t: UInt32(t), xStride: 0, yStride: 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoEmbed)
        enc.setBuffer(table, offset: tableOffset, index: 0)
        enc.setBuffer(scales, offset: scalesOffset, index: 1)
        enc.setBuffer(biases, offset: biasesOffset, index: 2)
        enc.setBuffer(tokens, offset: tokensOffset, index: 3)
        enc.setBuffer(x, offset: xOffset, index: 4)
        enc.setBytes(&p, length: MemoryLayout<Qwen4LinearParams>.stride, index: 5)
        Self.threads(enc, psoEmbed, t * d)
        enc.endEncoding()
    }

    /// Format 2.0: `X[t, s, :] = rows[t, :]` widened from BF16, for each of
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
