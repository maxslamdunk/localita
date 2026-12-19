import Foundation
import Metal

/// Mirrors `struct Qwen4PLEParams` in `qwen4_ple.metal`. Twelve 4-byte fields;
/// change both sides together.
struct Qwen4PLEParams: Sendable, Equatable {
    var tokenCount: UInt32
    var hidden: UInt32
    var streams: UInt32
    var heads: UInt32
    var headDim: UInt32
    var recordBytes: UInt32
    var keyStride: UInt32
    var valueStride: UInt32
    var kernelSize: UInt32
    var dilation: UInt32
    var eps: Float
    var gateFloor: Float
}

/// Swift wrapper for the Qwen4 n-gram PLE kernels (`qwen4_ple.metal`).
///
/// ```
/// CPU                 Qwen4NGramHasher -> ids; Qwen4NGramTable.gather -> rows [T, 16, 72 B]
/// encodeDequantRows   rows -> e (FP16 [T, 2048])
/// DequantInt8GEMV     key = W_key e (FP16 [T, 8192]), value = W_value e (FP16 [T, 2048])
/// encodeGate          key, value, X -> coef (FP32 [T, 4, 2] = sigmoid(gate), gv rms factor)
/// encodeConvAdd       X += gv + silu(dilated conv(gvn)); updates the conv state
/// ```
///
/// - `x`: the residual, FP32 `[T, 4, 2048]`, read by the gate (as the query)
///   and updated in place by the conv step. Encode the gate first.
/// - `convState`: FP32 `[9, 8192]` (slot 0 oldest), zeroed at sequence start,
///   owned by the sequence like the KV cache. `convStateBytes` is its size.
/// - `normKey`, `normQuery`, `normConv`: BF16 `[8192]`; `convWeight`: BF16
///   `[8192, 4]` (the checkpoint's `[8192, 4, 1]`).
final class Qwen4PLE {
    static let hidden: UInt32 = 2048
    static let streams: UInt32 = 4
    static let heads: UInt32 = 16
    static let headDim: UInt32 = 128
    static let recordBytes: UInt32 = 72
    /// Format 2.0: one GGUF Q8_0 row of 128 values (4 blocks of 34 B).
    static let q8_0RecordBytes: UInt32 = 136
    static let kernelSize: UInt32 = 4
    static let dilation: UInt32 = 3
    static let stateLength: Int = Int((kernelSize - 1) * dilation)
    static let channels: Int = Int(streams * hidden)
    static let convStateBytes: Int = stateLength * channels * MemoryLayout<Float>.size
    static let eps: Float = 1e-6
    static let gateFloor: Float = 1e-6

    let format: Qwen4WeightFormat
    /// Bytes per n-gram row for this format: 72 (1.x) or 136 (2.0).
    var rowBytes: Int { Int(format == .mlx ? Self.recordBytes : Self.q8_0RecordBytes) }
    private let psoDequant: MTLComputePipelineState
    private let psoGate: MTLComputePipelineState
    private let psoConv: MTLComputePipelineState

    /// `format` picks the n-gram row decoder (1.x 72 B 4-bit records, 2.0
    /// 136 B Q8_0 rows) and the PLE norm weights' type (BF16 or F32).
    init(context: MetalContext, format: Qwen4WeightFormat = .mlx) throws {
        self.format = format
        psoDequant = try context.pipeline(format.kernel("qwen4_ple_dequant_rows", suffix: "_q8_0"))
        psoGate = try context.pipeline(format.kernel("qwen4_ple_gate"))
        psoConv = try context.pipeline(format.kernel("qwen4_ple_conv_add"))
    }

    private func params(tokenCount: Int,
                        keyStride: UInt32 = Qwen4PLE.streams * Qwen4PLE.hidden,
                        valueStride: UInt32 = Qwen4PLE.hidden) -> Qwen4PLEParams {
        precondition(tokenCount > 0, "tokenCount must be positive")
        return Qwen4PLEParams(tokenCount: UInt32(tokenCount), hidden: Self.hidden, streams: Self.streams,
                              heads: Self.heads, headDim: Self.headDim, recordBytes: UInt32(rowBytes),
                              keyStride: keyStride, valueStride: valueStride,
                              kernelSize: Self.kernelSize, dilation: Self.dilation,
                              eps: Self.eps, gateFloor: Self.gateFloor)
    }

    /// `rows` holds `T * 16` records of `rowBytes` (72 B 4-bit records in
    /// 1.x, 136 B Q8_0 rows in 2.0), token-major; `rowsOffset` must be 2-byte
    /// aligned (the 16-bit fields are read as such).
    func encodeDequantRows(commandBuffer: MTLCommandBuffer,
                           rows: MTLBuffer, rowsOffset: Int = 0,
                           e: MTLBuffer, eOffset: Int = 0,
                           tokenCount: Int) {
        precondition(rowsOffset % 2 == 0, "rows must be 2-byte aligned")
        var p = params(tokenCount: tokenCount)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoDequant)
        enc.setBuffer(rows, offset: rowsOffset, index: 0)
        enc.setBuffer(e, offset: eOffset, index: 1)
        enc.setBytes(&p, length: MemoryLayout<Qwen4PLEParams>.stride, index: 2)
        // 1.x: one thread per value; 2.0: one per 16 values (a Q8_0 half block).
        let perThread = format == .mlx ? 1 : 16
        Qwen4HCAttnPLEDispatch.threads(enc, psoDequant,
                                            count: tokenCount * Int(Self.heads * Self.headDim) / perThread)
        enc.endEncoding()
    }

    /// Per (token, stream): the key/query gate and the gv RMS factor.
    /// `coef` is FP32 `[T, 4, 2]`.
    func encodeGate(commandBuffer: MTLCommandBuffer,
                    key: MTLBuffer, keyOffset: Int = 0,
                    value: MTLBuffer, valueOffset: Int = 0,
                    x: MTLBuffer, xOffset: Int = 0,
                    normKey: MTLBuffer, normKeyOffset: Int = 0,
                    normQuery: MTLBuffer, normQueryOffset: Int = 0,
                    coef: MTLBuffer, coefOffset: Int = 0,
                    tokenCount: Int) {
        var p = params(tokenCount: tokenCount)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoGate)
        enc.setBuffer(key, offset: keyOffset, index: 0)
        enc.setBuffer(value, offset: valueOffset, index: 1)
        enc.setBuffer(x, offset: xOffset, index: 2)
        enc.setBuffer(normKey, offset: normKeyOffset, index: 3)
        enc.setBuffer(normQuery, offset: normQueryOffset, index: 4)
        enc.setBuffer(coef, offset: coefOffset, index: 5)
        enc.setBytes(&p, length: MemoryLayout<Qwen4PLEParams>.stride, index: 6)
        Qwen4HCAttnPLEDispatch.groups(enc, psoGate,
                                                groups: tokenCount * Int(Self.streams))
        enc.endEncoding()
    }

    /// `X += gv + silu(conv(gvn))` over the `T` tokens in order, then the
    /// conv state advances by `T`.
    func encodeConvAdd(commandBuffer: MTLCommandBuffer,
                       value: MTLBuffer, valueOffset: Int = 0,
                       coef: MTLBuffer, coefOffset: Int = 0,
                       normConv: MTLBuffer, normConvOffset: Int = 0,
                       convWeight: MTLBuffer, convWeightOffset: Int = 0,
                       convState: MTLBuffer, convStateOffset: Int = 0,
                       x: MTLBuffer, xOffset: Int = 0,
                       tokenCount: Int) {
        precondition(convState.length - convStateOffset >= Self.convStateBytes,
                     "conv state needs \(Self.convStateBytes) bytes")
        var p = params(tokenCount: tokenCount)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoConv)
        enc.setBuffer(value, offset: valueOffset, index: 0)
        enc.setBuffer(coef, offset: coefOffset, index: 1)
        enc.setBuffer(normConv, offset: normConvOffset, index: 2)
        enc.setBuffer(convWeight, offset: convWeightOffset, index: 3)
        enc.setBuffer(convState, offset: convStateOffset, index: 4)
        enc.setBuffer(x, offset: xOffset, index: 5)
        enc.setBytes(&p, length: MemoryLayout<Qwen4PLEParams>.stride, index: 6)
        Qwen4HCAttnPLEDispatch.threads(enc, psoConv, count: Self.channels)
        enc.endEncoding()
    }
}
