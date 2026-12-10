import CryptoKit
import Foundation
import Testing
import TurboFieldfareValidationSupport

/// The CPU reference for the six GGUF IQ expert types against ggml's own
/// dequantization of real blocks from ISTA's IQ3_XXS build: bit-exact, by
/// SHA-256 of the 256 float32 results per block.
@Suite struct GGUFIQReferenceTests {
    struct Golden {
        let type: GGUFIQType
        let block: [UInt8]
        let sha256: String
        let origin: Substring
    }

    static let golden: [Golden] = GGUFIQGoldenBlocks.lines.map { line in
        let f = line.split(separator: " ")
        let hex = Array(f[1].utf8)
        let bytes = stride(from: 0, to: hex.count, by: 2).map { i in
            UInt8(String(decoding: hex[i ..< i + 2], as: UTF8.self), radix: 16)!
        }
        return Golden(type: GGUFIQType(rawValue: UInt32(f[0])!)!, block: bytes,
                      sha256: String(f[2]), origin: f[3])
    }

    @Test func blockSizesMatchTheFixture() {
        for g in Self.golden {
            #expect(g.block.count == g.type.blockBytes, "\(g.type.name) \(g.origin)")
        }
    }

    @Test(arguments: GGUFIQType.allCases)
    func bitExactAgainstGGML(type: GGUFIQType) {
        let blocks = Self.golden.filter { $0.type == type }
        #expect(blocks.count >= 32, "\(type.name): fixture has \(blocks.count) blocks")
        var mismatched: [Substring] = []
        for g in blocks {
            var out = [Float](repeating: .nan, count: GGUFIQType.blockValues)
            g.block.withUnsafeBytes { raw in
                out.withUnsafeMutableBufferPointer { type.dequantizeBlock(raw.baseAddress!, into: $0.baseAddress!) }
            }
            let digest = out.withUnsafeBytes { SHA256.hash(data: $0) }
            let hex = digest.map { String(format: "%02x", $0) }.joined()
            if hex != g.sha256 { mismatched.append(g.origin) }
        }
        #expect(mismatched.isEmpty, "\(type.name): \(mismatched.count) of \(blocks.count) blocks differ, first \(mismatched.prefix(3))")
    }
}
