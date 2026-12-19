import Foundation
import Metal

/// Mirrors `struct Qwen4AttnParams` in `qwen4_attention.metal`. Fourteen
/// 4-byte fields; change both sides together.
struct Qwen4AttnParams: Sendable, Equatable {
    var tokenCount: UInt32
    var startPosition: UInt32
    var numQHeads: UInt32
    var numKVHeads: UInt32
    var headDim: UInt32
    var ropeDims: UInt32
    var qgTokenStride: UInt32
    var kTokenStride: UInt32
    var vTokenStride: UInt32
    var qOutTokenStride: UInt32
    var attnTokenStride: UInt32
    var outTokenStride: UInt32
    var ropeTheta: Float
    var eps: Float
}

/// Qwen4 full attention between the 8-bit projections (`qwen4_attention.metal`
/// plus the shared attention core).
///
/// ```
/// GEMVs (integrator)  qg = W_q h (FP16 [T, 8192] = 16 heads × [q 256 | gate 256])
///                     k  = W_k h (FP16 [T, 512]), v = W_v h (FP16 [T, 512])
/// encodeQKPrep        q  = rope(rms(q) * q_norm)      -> FP16 [T, 16, 256]
///                     K[pos] = rope(rms(k) * k_norm), V[pos] = v  (KV cache)
/// encodeAttention     Attention.encodeFull (T == 1) or
///                     PrefillAttention.encodeCausal (T > 1), scale 1/16
/// encodeOutputGate    o  = attn * sigmoid(gate)       -> FP16 [T, 4096]
/// GEMV (integrator)   W_o o
/// ```
///
/// KV cache: two FP16 buffers `[capacity, 2, 256]` (position-major, then kv
/// head), the layout `Attention` and `PrefillAttention` read. Token `t` of a
/// call is written at position `startPosition + t`; `capacity` must exceed
/// the last position (2,048 tokens in v1 is 2 MiB per buffer per layer).
/// RoPE uses the absolute position, so decode passes `startPosition` = the
/// number of tokens already cached.
final class Qwen4FullAttention {
    static let numQHeads: UInt32 = 16
    static let numKVHeads: UInt32 = 2
    static let headDim: UInt32 = 256
    static let ropeDims: UInt32 = 64
    static let ropeTheta: Float = 10_000_000
    static let scale: Float = 1.0 / 16.0
    static let eps: Float = 1e-6
    /// Elements per token of `q_proj`'s output (q and gate, interleaved per head).
    static let qgWidth: UInt32 = numQHeads * headDim * 2
    /// Elements per token of `k_proj` / `v_proj` output and of one KV row.
    static let kvWidth: UInt32 = numKVHeads * headDim
    /// Elements per token of q, the attention output and the gated output.
    static let qWidth: UInt32 = numQHeads * headDim

    private let psoPrep: MTLComputePipelineState
    private let psoGate: MTLComputePipelineState

    /// `format` picks the q/k norm weights' type: BF16 (1.x) or F32 (2.0).
    init(context: MetalContext, format: Qwen4WeightFormat = .mlx) throws {
        psoPrep = try context.pipeline(format.kernel("qwen4_attn_qk_prep"))
        psoGate = try context.pipeline("qwen4_attn_output_gate")
    }

    private static func params(tokenCount: Int, startPosition: Int,
                               qgStride: UInt32 = qgWidth,
                               kStride: UInt32 = kvWidth,
                               vStride: UInt32 = kvWidth) -> Qwen4AttnParams {
        precondition(tokenCount > 0, "tokenCount must be positive")
        precondition(startPosition >= 0, "startPosition must be non-negative")
        return Qwen4AttnParams(tokenCount: UInt32(tokenCount),
                               startPosition: UInt32(startPosition),
                               numQHeads: numQHeads, numKVHeads: numKVHeads,
                               headDim: headDim, ropeDims: ropeDims,
                               qgTokenStride: qgStride, kTokenStride: kStride,
                               vTokenStride: vStride,
                               qOutTokenStride: qWidth,
                               attnTokenStride: qWidth, outTokenStride: qWidth,
                               ropeTheta: ropeTheta, eps: eps)
    }

    /// Splits q from `qg`, norms and ropes q and k, and appends k and v to the
    /// cache at `startPosition ..< startPosition + tokenCount`.
    func encodeQKPrep(commandBuffer: MTLCommandBuffer,
                      qg: MTLBuffer, qgOffset: Int = 0,
                      k: MTLBuffer, kOffset: Int = 0,
                      v: MTLBuffer, vOffset: Int = 0,
                      qNorm: MTLBuffer, qNormOffset: Int = 0,
                      kNorm: MTLBuffer, kNormOffset: Int = 0,
                      qOut: MTLBuffer, qOutOffset: Int = 0,
                      kCache: MTLBuffer, kCacheOffset: Int = 0,
                      vCache: MTLBuffer, vCacheOffset: Int = 0,
                      tokenCount: Int,
                      startPosition: Int) {
        var p = Self.params(tokenCount: tokenCount, startPosition: startPosition)
        let rowBytes = Int(Self.kvWidth) * MemoryLayout<Float16>.size
        precondition(kCache.length - kCacheOffset >= (startPosition + tokenCount) * rowBytes
                     && vCache.length - vCacheOffset >= (startPosition + tokenCount) * rowBytes,
                     "KV cache too small for position \(startPosition + tokenCount - 1)")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoPrep)
        enc.setBuffer(qg, offset: qgOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(qNorm, offset: qNormOffset, index: 3)
        enc.setBuffer(kNorm, offset: kNormOffset, index: 4)
        enc.setBuffer(qOut, offset: qOutOffset, index: 5)
        enc.setBuffer(kCache, offset: kCacheOffset, index: 6)
        enc.setBuffer(vCache, offset: vCacheOffset, index: 7)
        enc.setBytes(&p, length: MemoryLayout<Qwen4AttnParams>.stride, index: 8)
        Qwen4HCAttnPLEDispatch.groups(
            enc, psoPrep, groups: tokenCount * Int(Self.numQHeads + Self.numKVHeads))
        enc.endEncoding()
    }

    /// The prefill attention path Qwen4 asks for: the TensorOps kernel at
    /// head_dim 256. On iOS the request is explicit, so a phone whose stack
    /// cannot build it stops loudly instead of running the scalar tiled
    /// kernel; the Mac prefers it and falls back.
    static var defaultPrefillPath: RuntimePrefillAttentionPath {
        #if os(iOS)
        .fullTensorOps2DValidityV2
        #else
        .fullTensorOps2DPreferred
        #endif
    }

    /// Causal GQA over positions `0 ..< startPosition + tokenCount` of the
    /// cache. `T == 1` uses the split-KV decode kernel; `T > 1` the prefill
    /// kernel `prefillPath` selects (TensorOps by default, `.causalTiled`
    /// for A/B runs). `out` is FP16 `[T, 16, 256]`. `grouped` picks the
    /// grouped vector decode kernel, bit-identical to the other.
    func encodeAttention(commandBuffer: MTLCommandBuffer,
                         attention: Attention,
                         prefillAttention: PrefillAttention?,
                         q: MTLBuffer, qOffset: Int = 0,
                         kCache: MTLBuffer, kCacheOffset: Int = 0,
                         vCache: MTLBuffer, vCacheOffset: Int = 0,
                         out: MTLBuffer, outOffset: Int = 0,
                         tokenCount: Int,
                         startPosition: Int,
                         grouped: Bool = true,
                         prefillPath: RuntimePrefillAttentionPath = Qwen4FullAttention.defaultPrefillPath) {
        precondition(tokenCount > 0, "tokenCount must be positive")
        if tokenCount == 1 {
            attention.encodeFull(commandBuffer: commandBuffer,
                                 q: q, qOffset: qOffset,
                                 k: kCache, kOffset: kCacheOffset,
                                 v: vCache, vOffset: vCacheOffset,
                                 out: out, outOffset: outOffset,
                                 headDim: Self.headDim,
                                 numQHeads: Self.numQHeads,
                                 numKVHeads: Self.numKVHeads,
                                 seqLen: UInt32(startPosition + 1),
                                 scale: Self.scale,
                                 useGroupedVector: grouped)
            return
        }
        guard let prefillAttention else {
            preconditionFailure("T > 1 needs a PrefillAttention")
        }
        let params = Self.prefillParams(tokenCount: tokenCount, startPosition: startPosition)
        prefillAttention.encodeCausal(commandBuffer: commandBuffer,
                                      q: q, qOffset: qOffset,
                                      k: kCache, kOffset: kCacheOffset,
                                      v: vCache, vOffset: vCacheOffset,
                                      out: out, outOffset: outOffset,
                                      params: params,
                                      layerKind: .full,
                                      path: prefillPath)
    }

    /// The prefill attention arguments for a chunk of `tokenCount` queries
    /// starting at `startPosition`, as `encodeAttention` passes them.
    static func prefillParams(tokenCount: Int, startPosition: Int) -> PrefillAttentionParams {
        PrefillAttentionParams(
            startPosition: UInt32(startPosition),
            queryCount: UInt32(tokenCount),
            headDim: Self.headDim,
            numQHeads: Self.numQHeads,
            numKVHeads: Self.numKVHeads,
            kvValidCount: UInt32(startPosition + tokenCount),
            slidingWindow: 0,
            kvTokenStrideElements: Self.kvWidth,
            qTokenStrideElements: Self.qWidth,
            oTokenStrideElements: Self.qWidth,
            scale: Self.scale)
    }

    /// `out = attn * sigmoid(gate)`, gate read from `qg`. FP16 `[T, 4096]`.
    func encodeOutputGate(commandBuffer: MTLCommandBuffer,
                          attn: MTLBuffer, attnOffset: Int = 0,
                          qg: MTLBuffer, qgOffset: Int = 0,
                          out: MTLBuffer, outOffset: Int = 0,
                          tokenCount: Int) {
        var p = Self.params(tokenCount: tokenCount, startPosition: 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoGate)
        enc.setBuffer(attn, offset: attnOffset, index: 0)
        enc.setBuffer(qg, offset: qgOffset, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4AttnParams>.stride, index: 3)
        Qwen4HCAttnPLEDispatch.threads(enc, psoGate, count: tokenCount * Int(Self.qWidth))
        enc.endEncoding()
    }
}
