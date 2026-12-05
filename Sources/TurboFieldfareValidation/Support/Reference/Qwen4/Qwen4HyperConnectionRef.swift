import Foundation

/// FP32 (Double-accumulated) reference for the Qwen4 hyper-connection,
/// transcribed from `Qwen4MoeTextGatedResidual` (modeling_qwen4_moe.py) and
/// mlx-lm's `GatedResidual` with the merged 260-row down weight.
///
/// Layouts match the kernels: `x` is `[T, streams, hidden]`, `n` and `up` are
/// `[T, streams * hidden]`, `d` is `[T, dRows]`, `h` is `[T, hidden]`,
/// `inject` and `invRms` are `[T, streams]`. Norm weights are already `1 + w`.
public enum Qwen4HyperConnectionRef {
    public static let eps: Double = 1e-6

    static func sigmoid(_ x: Double) -> Double { 1 / (1 + Foundation.exp(-x)) }

    /// `n_s = x_s / sqrt(mean(x_s^2) + eps) * w_s` and `1 / sqrt(...)`.
    public static func norm(x: [Float], weight: [Float], tokens: Int,
                            streams: Int = 4, hidden: Int = 2048) -> (n: [Float], invRms: [Float]) {
        precondition(x.count == tokens * streams * hidden && weight.count == streams * hidden)
        var n = [Float](repeating: 0, count: x.count)
        var inv = [Float](repeating: 0, count: tokens * streams)
        for t in 0..<tokens {
            for s in 0..<streams {
                let base = (t * streams + s) * hidden
                var sumSq = 0.0
                for i in 0..<hidden { sumSq += Double(x[base + i]) * Double(x[base + i]) }
                let r = 1 / (sumSq / Double(hidden) + eps).squareRoot()
                inv[t * streams + s] = Float(r)
                for i in 0..<hidden {
                    n[base + i] = Float(Double(x[base + i]) * r * Double(weight[s * hidden + i]))
                }
            }
        }
        return (n, inv)
    }

    /// `silu(d[:, 0:lowrank] / streams)`.
    public static func downAct(d: [Float], tokens: Int, dRows: Int,
                               lowrank: Int = 256, streams: Int = 4) -> [Float] {
        precondition(d.count == tokens * dRows)
        var out = [Float](repeating: 0, count: tokens * lowrank)
        for t in 0..<tokens {
            for j in 0..<lowrank {
                let v = Double(d[t * dRows + j]) / Double(streams)
                out[t * lowrank + j] = Float(v * sigmoid(v))
            }
        }
        return out
    }

    /// `h = mean_s(sigmoid(up_s) * n_s)` and, when `dRows > lowrank`,
    /// `inject = 2 * sigmoid(d[:, lowrank:lowrank+streams] / streams)`.
    public static func mix(n: [Float], up: [Float], d: [Float], tokens: Int, dRows: Int,
                           streams: Int = 4, hidden: Int = 2048,
                           lowrank: Int = 256) -> (h: [Float], inject: [Float]) {
        precondition(n.count == tokens * streams * hidden && up.count == n.count)
        var h = [Float](repeating: 0, count: tokens * hidden)
        var inj = [Float](repeating: 0, count: tokens * streams)
        for t in 0..<tokens {
            for i in 0..<hidden {
                var acc = 0.0
                for s in 0..<streams {
                    let idx = t * streams * hidden + s * hidden + i
                    acc += sigmoid(Double(up[idx])) * Double(n[idx])
                }
                h[t * hidden + i] = Float(acc / Double(streams))
            }
            if dRows >= lowrank + streams {
                for s in 0..<streams {
                    inj[t * streams + s] = Float(2 * sigmoid(Double(d[t * dRows + lowrank + s]) / Double(streams)))
                }
            }
        }
        return (h, inj)
    }

    /// `x_s += inject_s * o`, `o` is `[T, hidden]`.
    public static func inject(x: [Float], inject: [Float], o: [Float], tokens: Int,
                              streams: Int = 4, hidden: Int = 2048) -> [Float] {
        var out = x
        for t in 0..<tokens {
            for s in 0..<streams {
                for i in 0..<hidden {
                    let idx = (t * streams + s) * hidden + i
                    out[idx] = Float(Double(x[idx]) + Double(inject[t * streams + s]) * Double(o[t * hidden + i]))
                }
            }
        }
        return out
    }

    /// The whole step with dense FP32 weights: `wDown` is `[dRows, streams*hidden]`
    /// row-major, `wUp` is `[streams*hidden, lowrank]`. Returns `h` and `inject`.
    public static func apply(x: [Float], hcNorm: [Float], wDown: [Float], wUp: [Float],
                             tokens: Int, dRows: Int, streams: Int = 4, hidden: Int = 2048,
                             lowrank: Int = 256) -> (h: [Float], inject: [Float]) {
        let width = streams * hidden
        let (n, _) = norm(x: x, weight: hcNorm, tokens: tokens, streams: streams, hidden: hidden)
        var d = [Float](repeating: 0, count: tokens * dRows)
        for t in 0..<tokens {
            for r in 0..<dRows {
                var acc = 0.0
                for c in 0..<width { acc += Double(wDown[r * width + c]) * Double(n[t * width + c]) }
                d[t * dRows + r] = Float(acc)
            }
        }
        let a = downAct(d: d, tokens: tokens, dRows: dRows, lowrank: lowrank, streams: streams)
        var up = [Float](repeating: 0, count: tokens * width)
        for t in 0..<tokens {
            for r in 0..<width {
                var acc = 0.0
                for c in 0..<lowrank { acc += Double(wUp[r * lowrank + c]) * Double(a[t * lowrank + c]) }
                up[t * width + r] = Float(acc)
            }
        }
        return mix(n: n, up: up, d: d, tokens: tokens, dRows: dRows,
                   streams: streams, hidden: hidden, lowrank: lowrank)
    }
}
