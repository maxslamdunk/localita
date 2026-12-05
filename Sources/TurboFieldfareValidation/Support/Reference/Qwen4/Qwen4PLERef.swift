import Foundation
import TurboFieldfare

/// Reference for the Qwen4 n-gram PLE after the hash, transcribed from
/// `Qwen4MoeTextPLELayer.forward` and `causal_conv1d_fn` (dilation 3) in the
/// straightforward order: build `gv` and `gvn` for every token, prepend the
/// conv state, convolve, add. The kernel instead recomputes `gv`/`gvn` from
/// two per-(token, stream) scalars, so the two do not share staging.
public enum Qwen4PLERef {
    public static let hidden = 2048
    public static let streams = 4
    public static let heads = 16
    public static let headDim = 128
    public static let recordBytes = 72
    public static let kernelSize = 4
    public static let dilation = 3
    public static let stateLength = (kernelSize - 1) * dilation
    public static let eps: Double = 1e-6

    static func sigmoid(_ x: Double) -> Double { 1 / (1 + Foundation.exp(-x)) }

    /// One 72 B record -> 128 floats.
    public static func dequantRecord(_ record: [UInt8]) -> [Float] {
        precondition(record.count == recordBytes)
        func bf16(_ offset: Int) -> Float {
            Quantization.bf16ToFloat(UInt16(record[offset]) | (UInt16(record[offset + 1]) << 8))
        }
        let scales = [bf16(64), bf16(66)]
        let biases = [bf16(68), bf16(70)]
        return (0..<headDim).map { j in
            let b = record[j / 2]
            let q = (j % 2 == 0) ? Float(b & 0x0F) : Float(b >> 4)
            return q * scales[j / 64] + biases[j / 64]
        }
    }

    /// Builds a 72 B record from 128 values via `Quantization.quantizeInt4Affine`.
    public static func makeRecord(_ values: [Float]) -> [UInt8] {
        precondition(values.count == headDim)
        let row = Quantization.quantizeInt4Affine(values)
        var out = row.packed
        for s in row.scales { out += [UInt8(s & 0xFF), UInt8(s >> 8)] }
        for b in row.biases { out += [UInt8(b & 0xFF), UInt8(b >> 8)] }
        return out
    }

    /// PLE output added to `x` for `T` tokens.
    /// - `key`: `[T, streams*hidden]` (the key GEMV output, before its norm)
    /// - `value`: `[T, hidden]`; `x`: `[T, streams, hidden]`
    /// - norms: `[streams*hidden]`; `convWeight`: `[streams*hidden, kernelSize]`
    /// - `state`: `[stateLength, streams*hidden]`, slot 0 oldest
    /// Returns the new `x` and the new state.
    public static func apply(key: [Float], value: [Float], x: [Float],
                             normKey: [Float], normQuery: [Float], normConv: [Float],
                             convWeight: [Float], state: [Float],
                             tokens: Int) -> (x: [Float], state: [Float]) {
        let C = streams * hidden
        precondition(key.count == tokens * C && value.count == tokens * hidden && x.count == tokens * C)
        precondition(state.count == stateLength * C && convWeight.count == C * kernelSize)

        func groupedNorm(_ v: [Double], _ w: [Float]) -> [Double] {
            var out = v
            for s in 0..<streams {
                var sumSq = 0.0
                for i in 0..<hidden { sumSq += v[s * hidden + i] * v[s * hidden + i] }
                let r = 1 / (sumSq / Double(hidden) + eps).squareRoot()
                for i in 0..<hidden { out[s * hidden + i] = v[s * hidden + i] * r * Double(w[s * hidden + i]) }
            }
            return out
        }

        var gv = [[Double]](repeating: [], count: tokens)
        var gvn = [[Double]](repeating: [], count: tokens)
        for t in 0..<tokens {
            let kn = groupedNorm(key[(t * C)..<((t + 1) * C)].map(Double.init), normKey)
            let qn = groupedNorm(x[(t * C)..<((t + 1) * C)].map(Double.init), normQuery)
            var g = [Double](repeating: 0, count: C)
            for s in 0..<streams {
                var dot = 0.0
                for i in 0..<hidden { dot += kn[s * hidden + i] * qn[s * hidden + i] }
                var gate = dot / Double(hidden).squareRoot()
                let sign: Double = gate > 0 ? 1 : (gate < 0 ? -1 : 0)
                gate = max(abs(gate), 1e-6).squareRoot() * sign
                let sg = sigmoid(gate)
                for i in 0..<hidden { g[s * hidden + i] = sg * Double(value[t * hidden + i]) }
            }
            gv[t] = g
            gvn[t] = groupedNorm(g, normConv)
        }

        var out = x
        for ch in 0..<C {
            // Full input sequence for this channel: state then the new tokens.
            var seq = (0..<stateLength).map { Double(state[$0 * C + ch]) }
            for t in 0..<tokens { seq.append(gvn[t][ch]) }
            for t in 0..<tokens {
                var acc = 0.0
                for k in 0..<kernelSize {
                    // Output t reads seq positions t + k*dil (seq index 0 is t - 9).
                    acc += Double(convWeight[ch * kernelSize + k]) * seq[t + k * dilation]
                }
                let c = acc * sigmoid(acc)
                out[t * C + ch] = Float(Double(x[t * C + ch]) + gv[t][ch] + c)
            }
        }
        var newState = [Float](repeating: 0, count: stateLength * C)
        for ch in 0..<C {
            var seq = (0..<stateLength).map { Double(state[$0 * C + ch]) }
            for t in 0..<tokens { seq.append(gvn[t][ch]) }
            for j in 0..<stateLength { newState[j * C + ch] = Float(seq[seq.count - stateLength + j]) }
        }
        return (out, newState)
    }
}
