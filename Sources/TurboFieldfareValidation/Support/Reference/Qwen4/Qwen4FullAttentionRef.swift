import Foundation

/// Reference for Qwen4 full attention between the projections, transcribed
/// from `Qwen4MoeTextAttention`, `apply_rotary_pos_emb` and
/// `Qwen4MoeTextRotaryEmbedding` (text-only, so M-RoPE is plain RoPE).
///
/// Per token: `q_proj` output `qg` is `[heads, 2 * headDim]` = `[q | gate]` per
/// head. `q = rope(rms(q) * qNorm)`, `k = rope(rms(k) * kNorm)`, `v` raw.
/// RoPE is NeoX (`rotate_half`) on the first `ropeDims` dims of each head:
/// pairs `(i, i + ropeDims/2)`, `inv_freq[i] = 1 / theta^(2i / ropeDims)` in
/// FP32 as torch builds it. Attention is causal GQA with FP64 softmax.
public enum Qwen4FullAttentionRef {
    public static let numQHeads = 16
    public static let numKVHeads = 2
    public static let headDim = 256
    public static let ropeDims = 64
    public static let theta: Float = 10_000_000
    public static let scale: Double = 1.0 / 16.0
    public static let eps: Double = 1e-6

    static func sigmoid(_ x: Double) -> Double { 1 / (1 + Foundation.exp(-x)) }

    /// RMS-norm then partial NeoX RoPE of one head at `position`.
    public static func normRope(_ head: [Float], weight: [Float], position: Int) -> [Float] {
        precondition(head.count == headDim && weight.count == headDim)
        var sumSq = 0.0
        for v in head { sumSq += Double(v) * Double(v) }
        let r = 1 / (sumSq / Double(headDim) + eps).squareRoot()
        let normed = (0..<headDim).map { Double(head[$0]) * r * Double(weight[$0]) }
        var out = normed
        let half = ropeDims / 2
        for i in 0..<half {
            let invFreq: Float = 1 / Foundation.pow(theta, Float(2 * i) / Float(ropeDims))
            let angle = Double(Float(position) * invFreq)
            let c = Foundation.cos(angle), s = Foundation.sin(angle)
            out[i] = normed[i] * c - normed[i + half] * s
            out[i + half] = normed[i + half] * c + normed[i] * s
        }
        return out.map { Float($0) }
    }

    public struct Step {
        /// Roped q, `[numQHeads, headDim]`.
        public var q: [Float]
        /// Roped k and raw v for this token, `[numKVHeads, headDim]` each.
        public var k: [Float]
        public var v: [Float]
    }

    /// q/k prep for one token. `qg` is `[numQHeads * 2 * headDim]`, `k`/`v`
    /// are `[numKVHeads * headDim]`.
    public static func prep(qg: [Float], k: [Float], v: [Float],
                            qNorm: [Float], kNorm: [Float], position: Int) -> Step {
        var q = [Float]()
        q.reserveCapacity(numQHeads * headDim)
        for h in 0..<numQHeads {
            let start = h * 2 * headDim
            q += normRope(Array(qg[start..<(start + headDim)]), weight: qNorm, position: position)
        }
        var kr = [Float]()
        for h in 0..<numKVHeads {
            kr += normRope(Array(k[(h * headDim)..<((h + 1) * headDim)]), weight: kNorm,
                           position: position)
        }
        return Step(q: q, k: kr, v: v)
    }

    /// Attention of one query `[numQHeads, headDim]` over cache rows
    /// `[0, seqLen)` of `kCache`/`vCache` (`[seqLen, numKVHeads, headDim]`).
    public static func attend(q: [Float], kCache: [Float], vCache: [Float], seqLen: Int) -> [Float] {
        let group = numQHeads / numKVHeads
        var out = [Float](repeating: 0, count: numQHeads * headDim)
        for h in 0..<numQHeads {
            let kvh = h / group
            var scores = [Double](repeating: 0, count: seqLen)
            for p in 0..<seqLen {
                var dot = 0.0
                let base = (p * numKVHeads + kvh) * headDim
                for i in 0..<headDim { dot += Double(q[h * headDim + i]) * Double(kCache[base + i]) }
                scores[p] = dot * scale
            }
            let m = scores.max() ?? 0
            var denom = 0.0
            for p in 0..<seqLen { scores[p] = Foundation.exp(scores[p] - m); denom += scores[p] }
            for i in 0..<headDim {
                var acc = 0.0
                for p in 0..<seqLen {
                    acc += scores[p] * Double(vCache[(p * numKVHeads + kvh) * headDim + i])
                }
                out[h * headDim + i] = Float(acc / denom)
            }
        }
        return out
    }

    /// `attn * sigmoid(gate)` for one token; gate read from `qg`.
    public static func outputGate(attn: [Float], qg: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: numQHeads * headDim)
        for h in 0..<numQHeads {
            for i in 0..<headDim {
                let g = Double(qg[h * 2 * headDim + headDim + i])
                out[h * headDim + i] = Float(Double(attn[h * headDim + i]) * sigmoid(g))
            }
        }
        return out
    }
}
