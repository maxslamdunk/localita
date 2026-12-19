import Foundation
import Metal

/// Mirrors `struct Qwen4HCParams` in `qwen4_hyper.metal`. Eight 4-byte fields;
/// change both sides together.
struct Qwen4HCParams: Sendable, Equatable {
    var tokenCount: UInt32
    var hidden: UInt32
    var streams: UInt32
    var lowrank: UInt32
    var dStride: UInt32
    var oStride: UInt32
    var hasInject: UInt32
    var eps: Float
}

/// Swift wrapper for the Qwen4 hyper-connection kernels (`qwen4_hyper.metal`).
///
/// One hyper-connection, `T` tokens at a time (decode is `T = 1`):
///
/// ```
/// encodeNorm          X, hc_norm           -> n (FP16 [T, 8192]), invRms (FP32 [T, 4])
/// DequantInt8GEMV     d = W_down · n       (FP16 [T, 260]; 256 for the final mixer)
/// encodeDownAct       d                    -> a = silu(d[:256] / 4)  (FP16 [T, 256])
/// DequantInt8GEMV     u = W_up · a         (FP16 [T, 8192])
/// encodeMix           X, invRms, u, d      -> h (FP16 [T, 2048]), inj (FP32 [T, 4])
/// (mixer or MoE)      o
/// encodeInject        X += inj ⊗ o         (o FP16 or FP32 [T, oStride])
/// ```
///
/// Buffers:
/// - `x`: the residual, FP32 `[T, streams, hidden]` (`[T, 4, 2048]`).
/// - `hcNorm`: BF16 `[streams * hidden]`, the folded `1 + w` weight.
/// - `invRms`: FP32 `[T, streams]`, written by `encodeNorm`, read by `encodeMix`.
/// - `inject`: FP32 `[T, streams]`, written by `encodeMix`, read by `encodeInject`.
final class Qwen4HyperConnection {
    static let hidden: UInt32 = 2048
    static let streams: UInt32 = 4
    static let lowrank: UInt32 = 256
    /// Rows of a layer's merged `input_mix_weight_down` (mix 256 + inject 4).
    static let layerDownRows: UInt32 = 260
    /// Rows of the final `hyper_connection_mixer.input_mix_weight_down`.
    static let finalDownRows: UInt32 = 256
    static let eps: Float = 1e-6

    private let psoNorm: MTLComputePipelineState
    private let psoDownAct: MTLComputePipelineState
    private let psoMix: MTLComputePipelineState
    private let psoInjectF16: MTLComputePipelineState
    private let psoInjectF32: MTLComputePipelineState
    private let psoBroadcastF16: MTLComputePipelineState

    /// `format` picks the norm weight's type: BF16 (1.x) or F32 (2.0).
    init(context: MetalContext, format: Qwen4WeightFormat = .mlx) throws {
        psoNorm = try context.pipeline(format.kernel("qwen4_hc_norm"))
        psoDownAct = try context.pipeline("qwen4_hc_down_act")
        psoMix = try context.pipeline(format.kernel("qwen4_hc_mix"))
        psoInjectF16 = try context.pipeline("qwen4_hc_inject_f16")
        psoInjectF32 = try context.pipeline("qwen4_hc_inject_f32")
        psoBroadcastF16 = try context.pipeline("qwen4_hc_broadcast_f16")
    }

    private static func params(tokenCount: Int,
                               dStride: UInt32 = layerDownRows,
                               oStride: UInt32 = hidden,
                               hasInject: Bool = true) -> Qwen4HCParams {
        precondition(tokenCount > 0, "tokenCount must be positive")
        return Qwen4HCParams(tokenCount: UInt32(tokenCount), hidden: hidden, streams: streams,
                             lowrank: lowrank, dStride: dStride, oStride: oStride,
                             hasInject: hasInject ? 1 : 0, eps: eps)
    }

    /// `X_s = e` for every stream. `e` is FP16 `[T, eStride]`.
    func encodeBroadcast(commandBuffer: MTLCommandBuffer,
                         e: MTLBuffer, eOffset: Int = 0, eStride: UInt32 = hidden,
                         x: MTLBuffer, xOffset: Int = 0,
                         tokenCount: Int) {
        var p = Self.params(tokenCount: tokenCount, oStride: eStride)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoBroadcastF16)
        enc.setBuffer(e, offset: eOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBytes(&p, length: MemoryLayout<Qwen4HCParams>.stride, index: 2)
        Qwen4HCAttnPLEDispatch.threads(enc, psoBroadcastF16, count: tokenCount * Int(Self.hidden))
        enc.endEncoding()
    }

    /// `n_s = rms(X_s) * hcNorm[s]` per (token, stream). Writes `n` (FP16
    /// `[T, 8192]`, the down GEMV's input) and `invRms` (FP32 `[T, 4]`).
    func encodeNorm(commandBuffer: MTLCommandBuffer,
                    x: MTLBuffer, xOffset: Int = 0,
                    hcNorm: MTLBuffer, hcNormOffset: Int = 0,
                    n: MTLBuffer, nOffset: Int = 0,
                    invRms: MTLBuffer, invRmsOffset: Int = 0,
                    tokenCount: Int) {
        var p = Self.params(tokenCount: tokenCount)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoNorm)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(hcNorm, offset: hcNormOffset, index: 1)
        enc.setBuffer(n, offset: nOffset, index: 2)
        enc.setBuffer(invRms, offset: invRmsOffset, index: 3)
        enc.setBytes(&p, length: MemoryLayout<Qwen4HCParams>.stride, index: 4)
        Qwen4HCAttnPLEDispatch.groups(enc, psoNorm, groups: tokenCount * Int(Self.streams))
        enc.endEncoding()
    }

    /// `a = silu(d[:, 0:256] / 4)` (FP16 `[T, 256]`). `dStride` is 260 for a
    /// layer's hyper-connection and 256 for the final mixer.
    func encodeDownAct(commandBuffer: MTLCommandBuffer,
                       d: MTLBuffer, dOffset: Int = 0,
                       a: MTLBuffer, aOffset: Int = 0,
                       tokenCount: Int,
                       dStride: UInt32 = layerDownRows) {
        var p = Self.params(tokenCount: tokenCount, dStride: dStride)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoDownAct)
        enc.setBuffer(d, offset: dOffset, index: 0)
        enc.setBuffer(a, offset: aOffset, index: 1)
        enc.setBytes(&p, length: MemoryLayout<Qwen4HCParams>.stride, index: 2)
        Qwen4HCAttnPLEDispatch.threads(enc, psoDownAct, count: tokenCount * Int(Self.lowrank))
        enc.endEncoding()
    }

    /// `h = mean_s(sigmoid(u_s) * n_s)` (FP16 `[T, 2048]`) with `n_s` rebuilt
    /// in FP32 from `x`, `invRms` and `hcNorm`. When `inject` is non-nil, also
    /// `inj = 2 * sigmoid(d[:, 256:260] / 4)` (FP32 `[T, 4]`). Pass
    /// `inject: nil` (and `dStride: 256`) for the final mixer.
    func encodeMix(commandBuffer: MTLCommandBuffer,
                   x: MTLBuffer, xOffset: Int = 0,
                   hcNorm: MTLBuffer, hcNormOffset: Int = 0,
                   invRms: MTLBuffer, invRmsOffset: Int = 0,
                   up: MTLBuffer, upOffset: Int = 0,
                   d: MTLBuffer, dOffset: Int = 0,
                   h: MTLBuffer, hOffset: Int = 0,
                   inject: MTLBuffer?, injectOffset: Int = 0,
                   tokenCount: Int,
                   dStride: UInt32 = layerDownRows) {
        var p = Self.params(tokenCount: tokenCount, dStride: dStride, hasInject: inject != nil)
        if inject != nil {
            precondition(dStride >= Self.lowrank + Self.streams,
                         "inject needs d rows [256, 260)")
        }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoMix)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(hcNorm, offset: hcNormOffset, index: 1)
        enc.setBuffer(invRms, offset: invRmsOffset, index: 2)
        enc.setBuffer(up, offset: upOffset, index: 3)
        enc.setBuffer(d, offset: dOffset, index: 4)
        enc.setBuffer(h, offset: hOffset, index: 5)
        // The kernel never touches buffer 6 without inject; bind h as a placeholder.
        enc.setBuffer(inject ?? h, offset: inject == nil ? hOffset : injectOffset, index: 6)
        enc.setBytes(&p, length: MemoryLayout<Qwen4HCParams>.stride, index: 7)
        Qwen4HCAttnPLEDispatch.threads(enc, psoMix, count: tokenCount * Int(Self.hidden))
        enc.endEncoding()
    }

    /// `X_s += inj_s * o` with `o` FP16 `[T, oStride]` (attention / DeltaNet
    /// output) or, with `oIsFloat`, FP32.
    func encodeInject(commandBuffer: MTLCommandBuffer,
                      x: MTLBuffer, xOffset: Int = 0,
                      inject: MTLBuffer, injectOffset: Int = 0,
                      o: MTLBuffer, oOffset: Int = 0,
                      oStride: UInt32 = hidden,
                      oIsFloat: Bool = false,
                      tokenCount: Int) {
        var p = Self.params(tokenCount: tokenCount, oStride: oStride)
        let pso = oIsFloat ? psoInjectF32 : psoInjectF16
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(inject, offset: injectOffset, index: 1)
        enc.setBuffer(o, offset: oOffset, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4HCParams>.stride, index: 3)
        Qwen4HCAttnPLEDispatch.threads(enc, pso, count: tokenCount * Int(Self.hidden))
        enc.endEncoding()
    }
}
