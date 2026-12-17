import Foundation

/// Reference for Qwen4's sparse attention selection (QSA), transcribed from
/// `Qwen4ExpTextQSAIndexer` in transformers' `modeling_qwen4_exp.py` and
/// checked against mlx-vlm's `Qwen4ExpQSAIndexer`.
///
/// For the query at absolute position `p`:
///
/// - `index_qk_proj` gives `[numHeads + 1, headDim]`: 4 query heads, then one
///   raw key. Queries are `rope(rms(q) * qNorm, p)`; the raw key is cached
///   as it is.
/// - The visible tokens `0...p` form `C = (p + 1) / 4` complete 4-token
///   blocks plus an unfinished tail. Block `b`'s key is
///   `rope(rms(mean(raw[4b ..< 4b + 4])) * kNorm, 4b)`.
/// - Block score: `sum over heads of relu(q_h · K_b) / sqrt(headDim)`.
/// - With `C <= 512` every block is kept, so attention is dense causal.
///   Otherwise the top 512 blocks are kept, plus the tail `4C ... p`. The
///   query's own block is kept only if it scores into the top 512.
///
/// RoPE is the attention's: NeoX on dims `0 ..< 64`, theta 1e7. Norm weights
/// are stored folded (`1 + w`), as the runtime reads them.
///
/// Ties at the cut-off are broken toward the lower block index. The reference
/// implementations leave them to `topk`/`argpartition`, so they are
/// unspecified there.
public enum Qwen4IndexerRef {
    public static let numHeads = 4
    public static let headDim = 128
    public static let ropeDims = 64
    public static let theta: Float = 10_000_000
    public static let eps: Double = 1e-6
    public static let blockSize = 4
    public static let budgetBlocks = 512

    /// RMS-norm then partial NeoX RoPE of one `headDim` vector.
    public static func normRope(_ x: [Float], weight: [Float], position: Int) -> [Float] {
        precondition(x.count == headDim && weight.count == headDim)
        var sumSq = 0.0
        for v in x { sumSq += Double(v) * Double(v) }
        let r = 1 / (sumSq / Double(headDim) + eps).squareRoot()
        let normed = (0..<headDim).map { Double(x[$0]) * r * Double(weight[$0]) }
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

    /// The 4 roped query heads of one token, `[numHeads * headDim]`, from its
    /// `index_qk_proj` row `[(numHeads + 1) * headDim]`.
    public static func queries(qk: [Float], qNorm: [Float], position: Int) -> [Float] {
        precondition(qk.count == (numHeads + 1) * headDim)
        var q = [Float]()
        q.reserveCapacity(numHeads * headDim)
        for h in 0..<numHeads {
            q += normRope(Array(qk[(h * headDim)..<((h + 1) * headDim)]), weight: qNorm, position: position)
        }
        return q
    }

    /// The raw key of one token: the last head of its `index_qk_proj` row.
    public static func rawKey(qk: [Float]) -> [Float] {
        Array(qk[(numHeads * headDim)...])
    }

    /// Block `b`'s key from the raw keys `[tokens, headDim]` (at least
    /// `4b + 4` rows).
    public static func blockKey(rawKeys: [Float], block b: Int, kNorm: [Float]) -> [Float] {
        var mean = [Float](repeating: 0, count: headDim)
        for i in 0..<headDim {
            var s = 0.0
            for j in 0..<blockSize { s += Double(rawKeys[(b * blockSize + j) * headDim + i]) }
            mean[i] = Float(s / Double(blockSize))
        }
        return normRope(mean, weight: kNorm, position: b * blockSize)
    }

    /// Scores of blocks `0 ..< blockKeys.count / headDim` for one query.
    public static func scores(queries q: [Float], blockKeys: [Float]) -> [Double] {
        let blocks = blockKeys.count / headDim
        return (0..<blocks).map { b in
            var total = 0.0
            for h in 0..<numHeads {
                var dot = 0.0
                for i in 0..<headDim { dot += Double(q[h * headDim + i]) * Double(blockKeys[b * headDim + i]) }
                total += max(dot, 0)
            }
            return total / Double(headDim).squareRoot()
        }
    }

    /// The kept blocks, ascending, or nil when every block is kept (dense).
    /// Ties at the cut-off go to the lower index.
    public static func select<S: BinaryFloatingPoint>(scores: [S], budget: Int = budgetBlocks) -> [Int]? {
        guard scores.count > budget else { return nil }
        let order = scores.indices.sorted { a, b in
            scores[a] != scores[b] ? scores[a] > scores[b] : a < b
        }
        return Array(order.prefix(budget)).sorted()
    }

    /// The keys the query at `position` attends to: every position when
    /// `selected` is nil, else the selected blocks' tokens then the tail.
    public static func visibleKeys(position: Int, selected: [Int]?) -> [Int] {
        guard let selected else { return Array(0...position) }
        let complete = (position + 1) / blockSize
        var keys = selected.flatMap { b in (0..<blockSize).map { b * blockSize + $0 } }
        keys += Array(stride(from: complete * blockSize, through: position, by: 1))
        return keys
    }

    /// Attention of one query `[16, 256]` over the listed rows of
    /// `kCache`/`vCache` (`[positions, 2, 256]`), FP64 softmax.
    public static func attend(q: [Float], kCache: [Float], vCache: [Float], keys: [Int]) -> [Float] {
        let heads = Qwen4FullAttentionRef.numQHeads, kvHeads = Qwen4FullAttentionRef.numKVHeads
        let hd = Qwen4FullAttentionRef.headDim
        let group = heads / kvHeads
        var out = [Float](repeating: 0, count: heads * hd)
        for h in 0..<heads {
            let kvh = h / group
            var s = keys.map { p -> Double in
                var dot = 0.0
                let base = (p * kvHeads + kvh) * hd
                for i in 0..<hd { dot += Double(q[h * hd + i]) * Double(kCache[base + i]) }
                return dot * Qwen4FullAttentionRef.scale
            }
            let m = s.max() ?? 0
            var denom = 0.0
            for j in s.indices { s[j] = Foundation.exp(s[j] - m); denom += s[j] }
            for i in 0..<hd {
                var acc = 0.0
                for (j, p) in keys.enumerated() { acc += s[j] * Double(vCache[(p * kvHeads + kvh) * hd + i]) }
                out[h * hd + i] = Float(acc / denom)
            }
        }
        return out
    }
}
