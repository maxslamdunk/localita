import Foundation
import TurboFieldfare

/// FP32 reference for the Qwen4-35B-A3B router (`docs/QWEN4_PORT.md`, step 6):
///
///     logits = router · h                     (BF16 weight, FP32 math)
///     p = softmax(logits); top 8; w = p_top / sum(p_top)
///
/// Dot products accumulate in Double, so the reference's own rounding is far
/// below any kernel bound. The i-quant routed experts have their own
/// reference beside their tests; the MLX affine expert reference that lived
/// here went with format 1.x on 2026-12-20.
public enum Qwen4MoERef {
    public static func silu(_ v: Float) -> Float { v / (1 + Foundation.exp(-v)) }
    public static func sigmoid(_ v: Float) -> Float { 1 / (1 + Foundation.exp(-v)) }

    // MARK: Router

    public static func routerLogits(weightsBF16: [UInt16], x: [Float],
                                    numExperts: Int, d: Int) -> [Float] {
        precondition(weightsBF16.count == numExperts * d && x.count == d)
        return (0..<numExperts).map { e in
            var acc = 0.0
            for i in 0..<d {
                acc += Double(Quantization.bf16ToFloat(weightsBF16[e * d + i])) * Double(x[i])
            }
            return Float(acc)
        }
    }

    /// Full softmax, top `k` by probability (ties to the lower index), then
    /// renormalise, as `Qwen4MoeTextTopKRouter` with `norm_topk_prob`.
    public static func routerTopK(logits: [Float], k: Int = 8) -> (indices: [Int], weights: [Float]) {
        let m = Double(logits.max()!)
        let ex = logits.map { Foundation.exp(Double($0) - m) }
        let total = ex.reduce(0, +)
        let probs = ex.map { $0 / total }
        let order = probs.indices.sorted { probs[$0] == probs[$1] ? $0 < $1 : probs[$0] > probs[$1] }
        let top = Array(order.prefix(k))
        let topSum = top.reduce(0.0) { $0 + probs[$1] }
        return (top, top.map { Float(probs[$0] / topSum) })
    }
}
