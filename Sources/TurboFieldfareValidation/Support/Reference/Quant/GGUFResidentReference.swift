import Foundation

/// The GGUF types of the resident (non-expert) tensors in ISTA-DASLab's Qwen4
/// IQ3_XXS build, and a CPU dequant for each. Ported from llama.cpp's
/// `dequantize_row_*` (`ggml/src/ggml-quants.c`, MIT License, Copyright (c)
/// 2023-2026 The ggml authors) and `ggml_bf16_to_fp32_row`.
///
/// Values are computed as llama.cpp does, in FP32 with the same operation
/// order, so a block decodes to the same floats bit for bit
/// (`GGUFResidentGoldenBlocks`). BF16 is treated as a 16-value pseudo-block
/// of 32 bytes, as the GPU loader treats it.
public enum GGUFResidentType: UInt32, CaseIterable, Sendable {
    // Raw values are ggml's `enum ggml_type`.
    case q8_0 = 8
    case q4K = 12
    case q5K = 13
    case q6K = 14
    case iq4xs = 23
    case bf16 = 30

    public var blockValues: Int {
        switch self {
        case .q8_0: 32
        case .bf16: 16
        default: 256
        }
    }

    public var blockBytes: Int {
        switch self {
        case .q8_0: 34
        case .q4K: 144
        case .q5K: 176
        case .q6K: 210
        case .iq4xs: 136
        case .bf16: 32
        }
    }

    public var name: String {
        switch self {
        case .q8_0: "Q8_0"
        case .q4K: "Q4_K"
        case .q5K: "Q5_K"
        case .q6K: "Q6_K"
        case .iq4xs: "IQ4_XS"
        case .bf16: "BF16"
        }
    }

    /// The suffix of this type's GPU kernels (`qwen4_gguf_gemv_<suffix>`, ...).
    public var kernelSuffix: String {
        switch self {
        case .q8_0: "q8_0"
        case .q4K: "q4k"
        case .q5K: "q5k"
        case .q6K: "q6k"
        case .iq4xs: "iq4xs"
        case .bf16: "bf16"
        }
    }

    /// Bytes of one row of `cols` weights; `cols` must be a multiple of `blockValues`.
    public func rowBytes(cols: Int) -> Int {
        precondition(cols % blockValues == 0)
        return cols / blockValues * blockBytes
    }

    /// IQ4_NL / IQ4_XS's 16-entry codebook (`kvalues_iq4nl`).
    public static let iq4nlValues: [Int8] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ]

    /// Decodes one block at `block` into `out[0..<blockValues]`.
    public func dequantizeBlock(_ block: UnsafeRawPointer, into out: UnsafeMutablePointer<Float>) {
        let b = block.assumingMemoryBound(to: UInt8.self)
        func u16(_ off: Int) -> UInt16 { block.loadUnaligned(fromByteOffset: off, as: UInt16.self) }
        func f16(_ off: Int) -> Float { Float(Float16(bitPattern: u16(off))) }
        // get_scale_min_k4: the 6-bit scale and min of sub-block j from K-quants' 12 scale bytes at 4.
        func scaleMin(_ j: Int) -> (Float, Float) {
            let q = b + 4
            if j < 4 { return (Float(q[j] & 63), Float(q[j + 4] & 63)) }
            return (Float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)),
                    Float((q[j + 4] >> 4) | ((q[j] >> 6) << 4)))
        }

        switch self {
        case .q8_0:
            let d = f16(0)
            for j in 0..<32 { out[j] = Float(Int8(bitPattern: b[2 + j])) * d }

        case .q4K:
            // d | dmin | scales[12] | qs[128]; per 64 values, 32 low nibbles then 32 high.
            let d = f16(0), dmin = f16(2)
            var y = 0
            for j in 0..<4 {
                let (sc1, m1) = scaleMin(2 * j), (sc2, m2) = scaleMin(2 * j + 1)
                let d1 = d * sc1, mm1 = dmin * m1, d2 = d * sc2, mm2 = dmin * m2
                let q = b + 16 + 32 * j
                for l in 0..<32 { out[y + l] = d1 * Float(q[l] & 0xF) - mm1 }
                for l in 0..<32 { out[y + 32 + l] = d2 * Float(q[l] >> 4) - mm2 }
                y += 64
            }

        case .q5K:
            // d | dmin | scales[12] | qh[32] | qs[128]; the fifth bit of value l of
            // 64-value group j is bit 2j (low nibbles) or 2j+1 (high) of qh[l].
            let d = f16(0), dmin = f16(2)
            var y = 0
            for j in 0..<4 {
                let (sc1, m1) = scaleMin(2 * j), (sc2, m2) = scaleMin(2 * j + 1)
                let d1 = d * sc1, mm1 = dmin * m1, d2 = d * sc2, mm2 = dmin * m2
                let ql = b + 48 + 32 * j, qh = b + 16
                let u1 = UInt8(1) << UInt8(2 * j), u2 = UInt8(2) << UInt8(2 * j)
                for l in 0..<32 {
                    out[y + l] = d1 * Float(Int(ql[l] & 0xF) + (qh[l] & u1 != 0 ? 16 : 0)) - mm1
                }
                for l in 0..<32 {
                    out[y + 32 + l] = d2 * Float(Int(ql[l] >> 4) + (qh[l] & u2 != 0 ? 16 : 0)) - mm2
                }
                y += 64
            }

        case .q6K:
            // ql[128] | qh[64] | scales[16] (int8) | d.
            let d = f16(208)
            for n in 0..<2 {
                let ql = b + 64 * n, qh = b + 128 + 32 * n, sc = b + 192 + 8 * n
                func s(_ i: Int) -> Float { Float(Int8(bitPattern: sc[i])) }
                for l in 0..<32 {
                    let i = l / 16
                    let q1 = Float(Int(ql[l] & 0xF | ((qh[l] >> 0) & 3) << 4) - 32)
                    let q2 = Float(Int(ql[l + 32] & 0xF | ((qh[l] >> 2) & 3) << 4) - 32)
                    let q3 = Float(Int(ql[l] >> 4 | ((qh[l] >> 4) & 3) << 4) - 32)
                    let q4 = Float(Int(ql[l + 32] >> 4 | ((qh[l] >> 6) & 3) << 4) - 32)
                    out[128 * n + l] = d * s(i) * q1
                    out[128 * n + l + 32] = d * s(i + 2) * q2
                    out[128 * n + l + 64] = d * s(i + 4) * q3
                    out[128 * n + l + 96] = d * s(i + 6) * q4
                }
            }

        case .iq4xs:
            // d | scales_h (uint16) | scales_l[4] | qs[128]; per 32 values, a 6-bit scale.
            let d = f16(0)
            let sh = Int(u16(2))
            for ib in 0..<8 {
                let ls = Int((b[4 + ib / 2] >> UInt8(4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
                let dl = d * Float(ls - 32)
                let qs = b + 8 + 16 * ib
                for j in 0..<16 {
                    out[32 * ib + j] = dl * Float(Self.iq4nlValues[Int(qs[j] & 0xF)])
                    out[32 * ib + j + 16] = dl * Float(Self.iq4nlValues[Int(qs[j] >> 4)])
                }
            }

        case .bf16:
            for j in 0..<16 { out[j] = Float(bitPattern: UInt32(u16(2 * j)) << 16) }
        }
    }

    /// Decodes `rows` rows of `cols` weights starting at `data`, row-major.
    public func dequantize(_ data: UnsafeRawPointer, rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        let blocks = rows * cols / blockValues
        out.withUnsafeMutableBufferPointer { o in
            for i in 0..<blocks {
                dequantizeBlock(data + i * blockBytes, into: o.baseAddress! + i * blockValues)
            }
        }
        return out
    }
}
