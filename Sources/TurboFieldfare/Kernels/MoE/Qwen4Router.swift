import Foundation
import Metal

/// Qwen4-35B-A3B router: `logits = W · x` with the unquantized BF16 router
/// weight `[numExperts, d]` (`mlp.gate.weight`, 256 × 2048), then top 8 and
/// the softmax of those 8 logits, which equals the full softmax renormalised
/// over the top 8 (`norm_topk_prob`; mlx-lm computes it the same way).
///
/// Buffers:
/// - `weights`: BF16 `[numExperts, d]` row-major, 8-byte-aligned offset
///   (tensors in `model_weights.bin` are 16 KB aligned).
/// - `x`: FP32 `[d]`, 16-byte-aligned offset.
/// - `logits`: FP32 `[numExperts]` scratch, caller-owned; after completion it
///   holds the raw router logits (what the Gemma path's expert skip reads).
/// - `outIndices`: UInt32 `[8]`, `outWeights`: FP32 `[8]`, in descending logit
///   order, ties to the lower expert index. Use shared storage to read them on
///   the CPU once the command buffer completes.
final class Qwen4Router {
    static let topK = 8

    private let logitsPSO: MTLComputePipelineState
    private let topKPSO: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.logitsPSO = try context.pipeline("qwen4_router_logits_bf16")
        self.topKPSO = try context.pipeline("qwen4_router_topk8_softmax")
    }

    func encodeLogits(commandBuffer: MTLCommandBuffer,
                      weights: MTLBuffer, weightsOffset: Int = 0,
                      x: MTLBuffer, xOffset: Int = 0,
                      logits: MTLBuffer, logitsOffset: Int = 0,
                      numExperts: UInt32 = 256,
                      d: UInt32 = UInt32(Qwen4ExpertLayout.hidden)) {
        precondition(d > 0 && d % 128 == 0, "Qwen4 router needs d % 128 == 0")
        precondition(numExperts >= UInt32(Self.topK) && numExperts <= 256)
        precondition(weightsOffset % 8 == 0 && xOffset % 16 == 0 && logitsOffset % 4 == 0)
        precondition(weights.length - weightsOffset >= Int(numExperts) * Int(d) * 2)
        precondition(logits.length - logitsOffset >= Int(numExperts) * 4)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var experts = numExperts, dd = d
        encoder.setComputePipelineState(logitsPSO)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(logits, offset: logitsOffset, index: 2)
        encoder.setBytes(&experts, length: 4, index: 3)
        encoder.setBytes(&dd, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(numExperts) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeTopK(commandBuffer: MTLCommandBuffer,
                    logits: MTLBuffer, logitsOffset: Int = 0,
                    outIndices: MTLBuffer, outIndicesOffset: Int = 0,
                    outWeights: MTLBuffer, outWeightsOffset: Int = 0,
                    numExperts: UInt32 = 256) {
        precondition(numExperts >= UInt32(Self.topK) && numExperts <= 256)
        precondition(outIndices.length - outIndicesOffset >= Self.topK * 4)
        precondition(outWeights.length - outWeightsOffset >= Self.topK * 4)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var experts = numExperts
        encoder.setComputePipelineState(topKPSO)
        encoder.setBuffer(logits, offset: logitsOffset, index: 0)
        encoder.setBuffer(outIndices, offset: outIndicesOffset, index: 1)
        encoder.setBuffer(outWeights, offset: outWeightsOffset, index: 2)
        encoder.setBytes(&experts, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Logits, then top 8 with renormalised weights.
    func encode(commandBuffer: MTLCommandBuffer,
                weights: MTLBuffer, weightsOffset: Int = 0,
                x: MTLBuffer, xOffset: Int = 0,
                logits: MTLBuffer, logitsOffset: Int = 0,
                outIndices: MTLBuffer, outIndicesOffset: Int = 0,
                outWeights: MTLBuffer, outWeightsOffset: Int = 0,
                numExperts: UInt32 = 256,
                d: UInt32 = UInt32(Qwen4ExpertLayout.hidden)) {
        encodeLogits(commandBuffer: commandBuffer,
                     weights: weights, weightsOffset: weightsOffset,
                     x: x, xOffset: xOffset,
                     logits: logits, logitsOffset: logitsOffset,
                     numExperts: numExperts, d: d)
        encodeTopK(commandBuffer: commandBuffer,
                   logits: logits, logitsOffset: logitsOffset,
                   outIndices: outIndices, outIndicesOffset: outIndicesOffset,
                   outWeights: outWeights, outWeightsOffset: outWeightsOffset,
                   numExperts: numExperts)
    }
}
