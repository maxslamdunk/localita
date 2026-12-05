import Foundation
import TurboFieldfare

/// MLX affine 5-bit packing, group 64, BF16 scale and bias per group
/// (`docs/QWEN4_PORT.md`, "Quantization in the source"). Eight values per five
/// bytes: value `j` of a pack sits at bits `[5j, 5j + 5)` of the 40-bit
/// little-endian integer formed by its five bytes. A 512-wide row is 320 B.
public enum Qwen4Int5 {
    public static let groupSize = Quantization.groupSize

    public struct Row {
        public let packed: [UInt8]   // n * 5 / 8 bytes
        public let scales: [UInt16]  // n / 64 BF16 bits
        public let biases: [UInt16]  // n / 64 BF16 bits

        public init(packed: [UInt8], scales: [UInt16], biases: [UInt16]) {
            self.packed = packed
            self.scales = scales
            self.biases = biases
        }
    }

    /// Packs 5-bit codes (each `< 32`); `codes.count` must be a multiple of 8.
    public static func pack(_ codes: [UInt8]) -> [UInt8] {
        precondition(codes.count % 8 == 0)
        var out = [UInt8](repeating: 0, count: codes.count / 8 * 5)
        for p in 0..<(codes.count / 8) {
            var bits: UInt64 = 0
            for j in 0..<8 {
                let c = codes[p * 8 + j]
                precondition(c < 32, "5-bit code out of range: \(c)")
                bits |= UInt64(c) << UInt64(5 * j)
            }
            for b in 0..<5 {
                out[p * 5 + b] = UInt8(truncatingIfNeeded: bits >> UInt64(8 * b))
            }
        }
        return out
    }

    /// Unpacks `count` 5-bit codes (a multiple of 8) starting at `offset`.
    public static func unpack(_ packed: [UInt8], offset: Int = 0, count: Int) -> [UInt8] {
        precondition(count % 8 == 0)
        precondition(offset + count / 8 * 5 <= packed.count)
        var out = [UInt8](repeating: 0, count: count)
        for p in 0..<(count / 8) {
            var bits: UInt64 = 0
            for b in 0..<5 {
                bits |= UInt64(packed[offset + p * 5 + b]) << UInt64(8 * b)
            }
            for j in 0..<8 {
                out[p * 8 + j] = UInt8((bits >> UInt64(5 * j)) & 31)
            }
        }
        return out
    }

    /// Affine 5-bit quantize, `w ≈ q * scale + bias`, `q ∈ [0, 31]`, from the
    /// per-group min/max with scale and bias rounded to BF16 first (as
    /// `Quantization.quantizeInt4Affine`). Test-fixture only: MLX's own
    /// quantizer picks the edges differently, which no dequant depends on.
    public static func quantize(_ row: [Float]) -> Row {
        precondition(row.count % groupSize == 0)
        let nGroups = row.count / groupSize
        var codes = [UInt8](repeating: 0, count: row.count)
        var scales = [UInt16](repeating: 0, count: nGroups)
        var biases = [UInt16](repeating: 0, count: nGroups)
        for g in 0..<nGroups {
            let slice = row[(g * groupSize)..<((g + 1) * groupSize)]
            let lo = slice.min()!, hi = slice.max()!
            let sBits = Quantization.bf16Bits(hi == lo ? 1 : (hi - lo) / 31)
            let bBits = Quantization.bf16Bits(lo)
            scales[g] = sBits
            biases[g] = bBits
            let s = Quantization.bf16ToFloat(sBits)
            let b = Quantization.bf16ToFloat(bBits)
            for k in 0..<groupSize {
                let q = Int(((row[g * groupSize + k] - b) / s).rounded())
                codes[g * groupSize + k] = UInt8(max(0, min(31, q)))
            }
        }
        return Row(packed: pack(codes), scales: scales, biases: biases)
    }

    public static func dequantize(_ r: Row, n: Int) -> [Float] {
        precondition(n * 5 / 8 == r.packed.count)
        let codes = unpack(r.packed, count: n)
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let g = i / groupSize
            out[i] = Float(codes[i]) * Quantization.bf16ToFloat(r.scales[g])
                + Quantization.bf16ToFloat(r.biases[g])
        }
        return out
    }
}

/// FP32 reference for the Qwen4-35B-A3B MoE block (`docs/QWEN4_PORT.md`, step 6):
///
///     logits = router · h                     (BF16 weight, FP32 math)
///     p = softmax(logits); top 8; w = p_top / sum(p_top)
///     routed = sum_k w_k · down_k(silu(gate_k h) * up_k h)
///     shared = sigmoid(sg · h) · down_s(silu(gate_s h) * up_s h)
///     y = routed + shared
///
/// Routed experts are read straight from blobs laid out as
/// `Qwen4ExpertLayout` (4-bit gate/up, 5-bit down). Dot products accumulate
/// in Double, so the reference's own rounding is far below any kernel bound.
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

    // MARK: Expert blobs

    /// Lays out one expert blob from quantized rows. `gate`/`up` have `f` rows
    /// of length `d`, `down` has `d` rows of length `f`.
    public static func makeExpertBlob(gate: [Quantization.Int4AffineRow],
                                      up: [Quantization.Int4AffineRow],
                                      down: [Qwen4Int5.Row],
                                      d: Int, f: Int) -> [UInt8] {
        precondition(gate.count == f && up.count == f && down.count == d)
        let o = Qwen4ExpertLayout.offsets(d: d, f: f)
        var blob = [UInt8](repeating: 0, count: Qwen4ExpertLayout.stride(d: d, f: f))
        func put(_ bytes: [UInt8], at offset: Int) {
            blob.replaceSubrange(offset..<(offset + bytes.count), with: bytes)
        }
        func put16(_ values: [UInt16], at offset: Int) {
            for (i, v) in values.enumerated() {
                blob[offset + 2 * i] = UInt8(v & 0xFF)
                blob[offset + 2 * i + 1] = UInt8(v >> 8)
            }
        }
        put(gate.flatMap(\.packed), at: Int(o.gateWOff))
        put16(gate.flatMap(\.scales), at: Int(o.gateSOff))
        put16(gate.flatMap(\.biases), at: Int(o.gateBOff))
        put(up.flatMap(\.packed), at: Int(o.upWOff))
        put16(up.flatMap(\.scales), at: Int(o.upSOff))
        put16(up.flatMap(\.biases), at: Int(o.upBOff))
        put(down.flatMap(\.packed), at: Int(o.downWOff))
        put16(down.flatMap(\.scales), at: Int(o.downSOff))
        put16(down.flatMap(\.biases), at: Int(o.downBOff))
        return blob
    }

    /// A random but well-formed expert blob: uniform codes, and per-group BF16
    /// scales in `scaleRange` with biases near `-scale * (levels - 1) / 2`, so
    /// weights are roughly zero-mean with magnitude ~`scale * levels / 2`.
    /// Much faster than quantizing random floats at the real shape.
    public static func randomExpertBlob(rng: inout SplitMix64, d: Int, f: Int,
                                        scaleRange: ClosedRange<Float> = 0.002...0.006) -> [UInt8] {
        let o = Qwen4ExpertLayout.offsets(d: d, f: f)
        var blob = [UInt8](repeating: 0, count: Qwen4ExpertLayout.stride(d: d, f: f))
        func fillRandom(_ offset: Int, _ count: Int) {
            var i = 0
            while i < count {
                var r = rng.next()
                for _ in 0..<8 where i < count {
                    blob[offset + i] = UInt8(truncatingIfNeeded: r)
                    r >>= 8
                    i += 1
                }
            }
        }
        func fillAffine(scales: Int, biases: Int, groups: Int, levels: Float) {
            for g in 0..<groups {
                let s = rng.uniform(scaleRange.lowerBound, scaleRange.upperBound)
                let b = -s * (levels - 1) / 2 * rng.uniform(0.8, 1.2)
                let sb = Quantization.bf16Bits(s), bb = Quantization.bf16Bits(b)
                blob[scales + 2 * g] = UInt8(sb & 0xFF); blob[scales + 2 * g + 1] = UInt8(sb >> 8)
                blob[biases + 2 * g] = UInt8(bb & 0xFF); blob[biases + 2 * g + 1] = UInt8(bb >> 8)
            }
        }
        let gateUpGroups = f * d / Quantization.groupSize
        fillRandom(Int(o.gateWOff), f * d / 2)
        fillAffine(scales: Int(o.gateSOff), biases: Int(o.gateBOff), groups: gateUpGroups, levels: 16)
        fillRandom(Int(o.upWOff), f * d / 2)
        fillAffine(scales: Int(o.upSOff), biases: Int(o.upBOff), groups: gateUpGroups, levels: 16)
        fillRandom(Int(o.downWOff), d * f * 5 / 8)   // every bit pattern is a valid 5-bit code
        fillAffine(scales: Int(o.downSOff), biases: Int(o.downBOff), groups: gateUpGroups, levels: 32)
        return blob
    }

    // MARK: Routed experts

    /// `silu(gate · x) * (up · x)`, length `f`, from one blob.
    public static func expertActivations(blob: [UInt8], x: [Float], d: Int, f: Int) -> [Float] {
        let o = Qwen4ExpertLayout.offsets(d: d, f: f)
        let gate = int4Gemv(blob, w: Int(o.gateWOff), s: Int(o.gateSOff), b: Int(o.gateBOff),
                            rows: f, cols: d, x: x)
        let up = int4Gemv(blob, w: Int(o.upWOff), s: Int(o.upSOff), b: Int(o.upBOff),
                          rows: f, cols: d, x: x)
        return zip(gate, up).map { silu($0) * $1 }
    }

    /// One expert's output, length `d`.
    public static func expertFFN(blob: [UInt8], x: [Float], d: Int, f: Int) -> [Float] {
        let o = Qwen4ExpertLayout.offsets(d: d, f: f)
        let act = expertActivations(blob: blob, x: x, d: d, f: f)
        return int5Gemv(blob, w: Int(o.downWOff), s: Int(o.downSOff), b: Int(o.downBOff),
                        rows: d, cols: f, x: act)
    }

    /// `sum_k weights[k] * expertFFN(blobs[k])`, accumulated in Double.
    public static func routed(blobs: [[UInt8]], weights: [Float], x: [Float],
                              d: Int, f: Int) -> [Float] {
        precondition(blobs.count == weights.count)
        var acc = [Double](repeating: 0, count: d)
        for (blob, w) in zip(blobs, weights) where w != 0 {
            let out = expertFFN(blob: blob, x: x, d: d, f: f)
            for i in 0..<d { acc[i] += Double(w) * Double(out[i]) }
        }
        return acc.map { Float($0) }
    }

    /// One expert dequantized to FP32 once, for references that run it over
    /// many tokens (prefill). Same math as `expertFFN`.
    public struct DequantizedExpert {
        public let d: Int
        public let f: Int
        let gate: [Float]   // [f, d]
        let up: [Float]     // [f, d]
        let down: [Float]   // [d, f]

        public init(blob: [UInt8], d: Int, f: Int) {
            self.d = d
            self.f = f
            let o = Qwen4ExpertLayout.offsets(d: d, f: f)
            func dq4(_ w: Int, _ s: Int, _ b: Int) -> [Float] {
                let groups = d / Quantization.groupSize
                return (0..<(f * d)).map { i in
                    let r = i / d, c = i % d, g = r * groups + c / Quantization.groupSize
                    let byte = blob[w + i / 2]
                    let q = (i & 1) == 0 ? byte & 0x0F : byte >> 4
                    return Float(q) * Qwen4MoERef.bf16(blob, s + 2 * g) + Qwen4MoERef.bf16(blob, b + 2 * g)
                }
            }
            self.gate = dq4(Int(o.gateWOff), Int(o.gateSOff), Int(o.gateBOff))
            self.up = dq4(Int(o.upWOff), Int(o.upSOff), Int(o.upBOff))
            let codes = Qwen4Int5.unpack(blob, offset: Int(o.downWOff), count: d * f)
            let groups = f / Quantization.groupSize
            self.down = (0..<(d * f)).map { i in
                let g = (i / f) * groups + (i % f) / Quantization.groupSize
                return Float(codes[i]) * Qwen4MoERef.bf16(blob, Int(o.downSOff) + 2 * g)
                    + Qwen4MoERef.bf16(blob, Int(o.downBOff) + 2 * g)
            }
        }

        public func ffn(_ x: [Float]) -> [Float] {
            precondition(x.count == d)
            let act: [Float] = gate.withUnsafeBufferPointer { g in
                up.withUnsafeBufferPointer { u in
                    (0..<f).map { r in
                        var ga = 0.0, ua = 0.0
                        for c in 0..<d {
                            ga += Double(g[r * d + c]) * Double(x[c])
                            ua += Double(u[r * d + c]) * Double(x[c])
                        }
                        return Qwen4MoERef.silu(Float(ga)) * Float(ua)
                    }
                }
            }
            return down.withUnsafeBufferPointer { w in
                (0..<d).map { r in
                    var acc = 0.0
                    for c in 0..<f { acc += Double(w[r * f + c]) * Double(act[c]) }
                    return Float(acc)
                }
            }
        }
    }

    // MARK: Shared expert

    /// `sigmoid(sg · x) * down(silu(gate x) * up x)`, all 8-bit affine
    /// (`mlp.shared_expert.*`, `mlp.shared_expert_gate`).
    public static func sharedExpert(gate: [Quantization.Int8AffineRow],
                                    up: [Quantization.Int8AffineRow],
                                    down: [Quantization.Int8AffineRow],
                                    sharedGate: Quantization.Int8AffineRow,
                                    x: [Float]) -> [Float] {
        let d = x.count
        let f = gate.count
        func gemv(_ rows: [Quantization.Int8AffineRow], _ v: [Float], _ n: Int) -> [Float] {
            rows.map { row in
                let w = Quantization.dequantizeInt8Affine(row, n: n)
                var acc = 0.0
                for i in 0..<n { acc += Double(w[i]) * Double(v[i]) }
                return Float(acc)
            }
        }
        let act = zip(gemv(gate, x, d), gemv(up, x, d)).map { silu($0) * $1 }
        let out = gemv(down, act, f)
        let g = sigmoid(gemv([sharedGate], x, d)[0])
        return out.map { g * $0 }
    }

    // MARK: Private

    static func bf16(_ blob: [UInt8], _ offset: Int) -> Float {
        Quantization.bf16ToFloat(UInt16(blob[offset]) | (UInt16(blob[offset + 1]) << 8))
    }

    private static func int4Gemv(_ blob: [UInt8], w: Int, s: Int, b: Int,
                                 rows: Int, cols: Int, x: [Float]) -> [Float] {
        let groups = cols / Quantization.groupSize
        return blob.withUnsafeBufferPointer { p in
            (0..<rows).map { r in
                var acc = 0.0
                for g in 0..<groups {
                    let scale = Double(bf16(blob, s + 2 * (r * groups + g)))
                    let bias = Double(bf16(blob, b + 2 * (r * groups + g)))
                    for k in 0..<Quantization.groupSize {
                        let i = g * Quantization.groupSize + k
                        let byte = p[w + r * cols / 2 + i / 2]
                        let q = (i & 1) == 0 ? byte & 0x0F : byte >> 4
                        acc += (Double(q) * scale + bias) * Double(x[i])
                    }
                }
                return Float(acc)
            }
        }
    }

    private static func int5Gemv(_ blob: [UInt8], w: Int, s: Int, b: Int,
                                 rows: Int, cols: Int, x: [Float]) -> [Float] {
        let groups = cols / Quantization.groupSize
        let rowBytes = cols * 5 / 8
        return (0..<rows).map { r in
            let codes = Qwen4Int5.unpack(blob, offset: w + r * rowBytes, count: cols)
            var acc = 0.0
            for g in 0..<groups {
                let scale = Double(bf16(blob, s + 2 * (r * groups + g)))
                let bias = Double(bf16(blob, b + 2 * (r * groups + g)))
                for k in 0..<Quantization.groupSize {
                    let i = g * Quantization.groupSize + k
                    acc += (Double(codes[i]) * scale + bias) * Double(x[i])
                }
            }
            return Float(acc)
        }
    }
}
