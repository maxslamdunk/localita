import Foundation

/// FP32 CPU reference for the Gated DeltaNet mixer core of Qwen4-35B-A3B
/// (docs/QWEN4_PORT.md, "Gated DeltaNet (decode)"), from the four input
/// projections' outputs to the gated-norm output that feeds `out_proj`.
///
/// Follows transformers' `Qwen4MoeTextGatedDeltaNet.forward` step by step:
/// `causal_conv1d_update` (cat state + inputs, depthwise conv, SiLU), split,
/// `l2norm` of q and k, `q / sqrt(128)`, `beta = sigmoid(b)`,
/// `g = -exp(A_log) * softplus(a + dt_bias)`, `torch_recurrent_gated_delta_rule`
/// (decay, kv_mem, delta, rank-1 update, then `o = (S * q).sum(k)` from the
/// *updated* state), and `Qwen4MoeTextRMSNormGated` with a sigmoid gate.
///
/// It deliberately does not share the kernel's shortcuts: the kernel computes
/// `o = sᵀq + delta · (k·q)` in one reduction round, this reference does the
/// literal second pass over the updated state.
public enum Qwen4DeltaNetRef {
    public static let numKeyHeads = 16
    public static let numValueHeads = 32
    public static let headDim = 128
    public static let keyDim = 2048
    public static let valueDim = 4096
    public static let qkvDim = 8192
    public static let convKernel = 4
    public static let convHistory = 3
    public static let eps: Float = 1e-6

    /// BF16 parameters, already widened to Float.
    public struct Weights: Sendable {
        /// `[8192 * 4]`, `w[ch * 4 + i]`; i = 3 multiplies the current input.
        public var convWeight: [Float]
        public var aLog: [Float]        // [32]
        public var dtBias: [Float]      // [32]
        public var normWeight: [Float]  // [128]

        public init(convWeight: [Float], aLog: [Float], dtBias: [Float], normWeight: [Float]) {
            precondition(convWeight.count == qkvDim * convKernel)
            precondition(aLog.count == numValueHeads && dtBias.count == numValueHeads)
            precondition(normWeight.count == headDim)
            self.convWeight = convWeight
            self.aLog = aLog
            self.dtBias = dtBias
            self.normWeight = normWeight
        }
    }

    /// Carried state of one layer.
    public struct State: Sendable, Equatable {
        /// `[3 * 8192]`, the previous 3 qkv inputs, oldest first.
        public var conv: [Float]
        /// `[32 * 128 * 128]`, `S[j][k][v]` at `(j * 128 + k) * 128 + v`.
        public var recurrent: [Float]

        public init(conv: [Float], recurrent: [Float]) {
            precondition(conv.count == convHistory * qkvDim)
            precondition(recurrent.count == numValueHeads * headDim * headDim)
            self.conv = conv
            self.recurrent = recurrent
        }

        public static var zero: State {
            State(conv: [Float](repeating: 0, count: convHistory * qkvDim),
                  recurrent: [Float](repeating: 0, count: numValueHeads * headDim * headDim))
        }
    }

    public struct Output: Sendable {
        /// `[T * 4096]`, the delta-rule output before the gated norm.
        public var core: [Float]
        /// `[T * 4096]`, after the gated norm: the input to `out_proj`.
        public var out: [Float]
    }

    @inline(__always) static func sigmoid(_ x: Float) -> Float { 1 / (1 + Foundation.exp(-x)) }

    /// `torch.nn.functional.softplus`, beta 1, threshold 20.
    @inline(__always) static func softplus(_ x: Float) -> Float {
        x > 20 ? x : Foundation.log1p(Foundation.exp(x))
    }

    /// Runs T tokens, carrying `state`. `qkv` is `[T * 8192]`, `z` `[T * 4096]`,
    /// `a` and `b` `[T * 32]`, all token-major.
    public static func run(qkv: [Float], z: [Float], a: [Float], b: [Float],
                           weights: Weights, state: inout State) -> Output {
        precondition(qkv.count % qkvDim == 0)
        let T = qkv.count / qkvDim
        precondition(z.count == T * valueDim && a.count == T * numValueHeads
                     && b.count == T * numValueHeads)

        var core = [Float](repeating: 0, count: T * valueDim)
        var out = [Float](repeating: 0, count: T * valueDim)
        let groups = numValueHeads / numKeyHeads
        let qScale = 1 / Float(headDim).squareRoot()

        for t in 0..<T {
            // causal_conv1d_update: cat([state, x_t]), conv, keep the last 3.
            var c = [Float](repeating: 0, count: qkvDim)
            for ch in 0..<qkvDim {
                let x = qkv[t * qkvDim + ch]
                let x0 = state.conv[ch], x1 = state.conv[qkvDim + ch]
                let x2 = state.conv[2 * qkvDim + ch]
                let w = ch * convKernel
                var acc: Float = 0
                acc += weights.convWeight[w + 0] * x0
                acc += weights.convWeight[w + 1] * x1
                acc += weights.convWeight[w + 2] * x2
                acc += weights.convWeight[w + 3] * x
                c[ch] = acc * sigmoid(acc)  // SiLU
                state.conv[ch] = x1
                state.conv[qkvDim + ch] = x2
                state.conv[2 * qkvDim + ch] = x
            }

            // Split, l2norm q and k per head, q / sqrt(head_dim).
            var q = Array(c[0..<keyDim])
            var k = Array(c[keyDim..<(2 * keyDim)])
            let v = Array(c[(2 * keyDim)..<qkvDim])
            for h in 0..<numKeyHeads {
                let base = h * headDim
                var sq: Float = 0, sk: Float = 0
                for d in 0..<headDim {
                    sq += q[base + d] * q[base + d]
                    sk += k[base + d] * k[base + d]
                }
                let iq = 1 / (sq + eps).squareRoot()
                let ik = 1 / (sk + eps).squareRoot()
                for d in 0..<headDim {
                    q[base + d] = q[base + d] * iq
                    k[base + d] = k[base + d] * ik
                }
            }
            for i in 0..<keyDim { q[i] = q[i] * qScale }

            // torch_recurrent_gated_delta_rule, one step, each v head.
            for j in 0..<numValueHeads {
                let kh = j / groups  // repeat_interleave
                let beta = sigmoid(b[t * numValueHeads + j])
                let g = -Foundation.exp(weights.aLog[j]) * softplus(a[t * numValueHeads + j] + weights.dtBias[j])
                let decay = Foundation.exp(g)
                let sBase = j * headDim * headDim

                for i in 0..<(headDim * headDim) {
                    state.recurrent[sBase + i] *= decay
                }
                var kvMem = [Float](repeating: 0, count: headDim)
                for kd in 0..<headDim {
                    let kk = k[kh * headDim + kd]
                    for vd in 0..<headDim {
                        kvMem[vd] += state.recurrent[sBase + kd * headDim + vd] * kk
                    }
                }
                var delta = [Float](repeating: 0, count: headDim)
                for vd in 0..<headDim {
                    delta[vd] = (v[j * headDim + vd] - kvMem[vd]) * beta
                }
                for kd in 0..<headDim {
                    let kk = k[kh * headDim + kd]
                    for vd in 0..<headDim {
                        state.recurrent[sBase + kd * headDim + vd] += kk * delta[vd]
                    }
                }
                var o = [Float](repeating: 0, count: headDim)
                for kd in 0..<headDim {
                    let qq = q[kh * headDim + kd]
                    for vd in 0..<headDim {
                        o[vd] += state.recurrent[sBase + kd * headDim + vd] * qq
                    }
                }

                // Qwen4MoeTextRMSNormGated, sigmoid gate.
                var ss: Float = 0
                for vd in 0..<headDim { ss += o[vd] * o[vd] }
                let inv = 1 / (ss / Float(headDim) + eps).squareRoot()
                let outBase = t * valueDim + j * headDim
                for vd in 0..<headDim {
                    core[outBase + vd] = o[vd]
                    out[outBase + vd] = weights.normWeight[vd] * (o[vd] * inv)
                        * sigmoid(z[outBase + vd])
                }
            }
        }
        return Output(core: core, out: out)
    }
}
