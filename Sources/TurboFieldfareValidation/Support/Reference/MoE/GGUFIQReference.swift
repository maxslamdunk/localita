import Foundation

/// The GGUF i-quant types in ISTA-DASLab's Qwen4 IQ3_XXS build's routed
/// experts, and a CPU dequant for each. A block covers 256 consecutive weights
/// of one row. Ported from llama.cpp's `dequantize_row_*`
/// (`ggml/src/ggml-quants.c`, MIT License, Copyright (c) 2023-2026 The ggml
/// authors); the codebooks are in `GGUFIQTables`.
///
/// Values are computed as llama.cpp does, in FP32 with the same operation
/// order, so a block decodes to the same floats bit for bit.
public enum GGUFIQType: UInt32, CaseIterable, Sendable {
    // Raw values are ggml's `enum ggml_type`, as GGUF tensor infos store them.
    case iq2xxs = 16
    case iq2xs = 17
    case iq3xxs = 18
    case iq3s = 21
    case iq2s = 22
    case iq1m = 29

    public static let blockValues = 256

    public var blockBytes: Int {
        switch self {
        case .iq2xxs: 66
        case .iq2xs: 74
        case .iq3xxs: 98
        case .iq3s: 110
        case .iq2s: 82
        case .iq1m: 56
        }
    }

    public var name: String {
        switch self {
        case .iq2xxs: "IQ2_XXS"
        case .iq2xs: "IQ2_XS"
        case .iq3xxs: "IQ3_XXS"
        case .iq3s: "IQ3_S"
        case .iq2s: "IQ2_S"
        case .iq1m: "IQ1_M"
        }
    }

    /// Bytes of one row of `cols` weights; `cols` must be a multiple of 256.
    public func rowBytes(cols: Int) -> Int {
        precondition(cols % Self.blockValues == 0)
        return cols / Self.blockValues * blockBytes
    }

    /// Decodes one block at `block` into `out[0..<256]`.
    public func dequantizeBlock(_ block: UnsafeRawPointer, into out: UnsafeMutablePointer<Float>) {
        let b = block.assumingMemoryBound(to: UInt8.self)
        func u16(_ off: Int) -> UInt16 { block.loadUnaligned(fromByteOffset: off, as: UInt16.self) }
        func u32(_ off: Int) -> UInt32 { block.loadUnaligned(fromByteOffset: off, as: UInt32.self) }
        func f16(_ bits: UInt16) -> Float { Float(Float16(bitPattern: bits)) }
        func sign(_ s: UInt8, _ j: Int) -> Float { (s >> UInt8(j)) & 1 == 1 ? -1 : 1 }
        func ksigns(_ s7: UInt32) -> UInt8 {
            UInt8(s7 | (UInt32(s7.nonzeroBitCount & 1) << 7))
        }
        func byte(_ v: UInt64, _ j: Int) -> Float { Float((v >> UInt64(8 * j)) & 0xFF) }
        func byte(_ v: UInt32, _ j: Int) -> Float { Float((v >> UInt32(8 * j)) & 0xFF) }
        var y = 0

        switch self {
        case .iq2xxs:
            // d | qs[32] as uint16: per 32 values, 4 grid bytes then a word of 4x7 sign bits and a 4-bit scale.
            let d = f16(u16(0))
            for ib in 0..<8 {
                let aux0 = u32(2 + 8 * ib), aux1 = u32(6 + 8 * ib)
                let db = d * (0.5 + Float(aux1 >> 28)) * 0.25
                for l in 0..<4 {
                    let grid = GGUFIQTables.iq2xxsGrid[Int((aux0 >> UInt32(8 * l)) & 0xFF)]
                    let signs = ksigns((aux1 >> UInt32(7 * l)) & 127)
                    for j in 0..<8 { out[y + j] = db * byte(grid, j) * sign(signs, j) }
                    y += 8
                }
            }
        case .iq2xs:
            // d | qs[32] as uint16 (9-bit grid index, 7 sign bits) | scales[8] (two 4-bit per 32 values).
            let d = f16(u16(0))
            for ib in 0..<8 {
                let sc = b[66 + ib]
                let db = [d * (0.5 + Float(sc & 0xF)) * 0.25, d * (0.5 + Float(sc >> 4)) * 0.25]
                for l in 0..<4 {
                    let q = u16(2 + 2 * (4 * ib + l))
                    let grid = GGUFIQTables.iq2xsGrid[Int(q & 511)]
                    let signs = ksigns(UInt32(q >> 9))
                    for j in 0..<8 { out[y + j] = db[l / 2] * byte(grid, j) * sign(signs, j) }
                    y += 8
                }
            }
        case .iq2s:
            // d | qs[32] grid low bytes | signs[32] | qh[8] (2 high bits per index) | scales[8].
            let d = f16(u16(0))
            for ib in 0..<8 {
                let sc = b[74 + ib]
                let db = [d * (0.5 + Float(sc & 0xF)) * 0.25, d * (0.5 + Float(sc >> 4)) * 0.25]
                let qh = Int(b[66 + ib])
                for l in 0..<4 {
                    let idx = Int(b[2 + 4 * ib + l]) | ((qh << (8 - 2 * l)) & 0x300)
                    let grid = GGUFIQTables.iq2sGrid[idx]
                    let signs = b[34 + 4 * ib + l]
                    for j in 0..<8 { out[y + j] = db[l / 2] * byte(grid, j) * sign(signs, j) }
                    y += 8
                }
            }
        case .iq3xxs:
            // d | qs[64] grid bytes | 8 words of 4x7 sign bits and a 4-bit scale.
            let d = f16(u16(0))
            for ib in 0..<8 {
                let aux = u32(66 + 4 * ib)
                let db = d * (0.5 + Float(aux >> 28)) * 0.5
                for l in 0..<4 {
                    let signs = ksigns((aux >> UInt32(7 * l)) & 127)
                    let g1 = GGUFIQTables.iq3xxsGrid[Int(b[2 + 8 * ib + 2 * l])]
                    let g2 = GGUFIQTables.iq3xxsGrid[Int(b[2 + 8 * ib + 2 * l + 1])]
                    for j in 0..<4 {
                        out[y + j] = db * byte(g1, j) * sign(signs, j)
                        out[y + j + 4] = db * byte(g2, j) * sign(signs, j + 4)
                    }
                    y += 8
                }
            }
        case .iq3s:
            // d | qs[64] | qh[8] (9th index bit) | signs[32] | scales[4] (4-bit, odd scale 1 + 2s).
            let d = f16(u16(0))
            for ib in 0..<8 {
                let sc = b[106 + ib / 2]
                let db = d * Float(1 + 2 * Int(ib % 2 == 0 ? sc & 0xF : sc >> 4))
                let qh = Int(b[66 + ib])
                for l in 0..<4 {
                    let g1 = GGUFIQTables.iq3sGrid[Int(b[2 + 8 * ib + 2 * l]) | ((qh << (8 - 2 * l)) & 256)]
                    let g2 = GGUFIQTables.iq3sGrid[Int(b[2 + 8 * ib + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 256)]
                    let signs = b[74 + 4 * ib + l]
                    for j in 0..<4 {
                        out[y + j] = db * byte(g1, j) * sign(signs, j)
                        out[y + j + 4] = db * byte(g2, j) * sign(signs, j + 4)
                    }
                    y += 8
                }
            }
        case .iq1m:
            // qs[32] grid low bytes | qh[16] (3 high bits + shift sign, per 8 values) |
            // scales[8] as 4 uint16: 3-bit scales, and the FP16 d in their top nibbles.
            let sc = (0..<4).map { u16(48 + 2 * $0) }
            let dBits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)
            let d = f16(dBits)
            let delta: Float = 0.125
            for ib in 0..<8 {
                let s = Int(sc[ib / 2])
                let dl1 = d * Float(2 * ((s >> (6 * (ib % 2))) & 7) + 1)
                let dl2 = d * Float(2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1)
                let qs = 4 * ib, qh0 = Int(b[32 + 2 * ib]), qh1 = Int(b[33 + 2 * ib])
                let idx = [Int(b[qs]) | ((qh0 << 8) & 0x700), Int(b[qs + 1]) | ((qh0 << 4) & 0x700),
                           Int(b[qs + 2]) | ((qh1 << 8) & 0x700), Int(b[qs + 3]) | ((qh1 << 4) & 0x700)]
                let shift = [qh0 & 0x08 != 0 ? -delta : delta, qh0 & 0x80 != 0 ? -delta : delta,
                             qh1 & 0x08 != 0 ? -delta : delta, qh1 & 0x80 != 0 ? -delta : delta]
                for l in 0..<4 {
                    let grid = GGUFIQTables.iq1sGrid[idx[l]]
                    let dl = l < 2 ? dl1 : dl2
                    for j in 0..<8 {
                        let q = Float(Int8(bitPattern: UInt8((grid >> UInt64(8 * j)) & 0xFF)))
                        out[y + j] = dl * (q + shift[l])
                    }
                    y += 8
                }
            }
        }
    }

    /// Decodes `rows` rows of `cols` weights starting at `data`, row-major.
    public func dequantize(_ data: UnsafeRawPointer, rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        let blocks = rows * cols / Self.blockValues
        out.withUnsafeMutableBufferPointer { o in
            for i in 0..<blocks {
                dequantizeBlock(data + i * blockBytes, into: o.baseAddress! + i * Self.blockValues)
            }
        }
        return out
    }
}
