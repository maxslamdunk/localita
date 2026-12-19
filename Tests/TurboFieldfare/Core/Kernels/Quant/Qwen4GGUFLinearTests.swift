import CryptoKit
import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The resident GGUF types of ISTA's Qwen4 build (ISTA migration Phase 4b):
/// the CPU reference against ggml's golden blocks, each GPU `decode16` against
/// the reference bit for bit, the GEMV and matrix-unit kernels
/// (`qwen4_gguf_linear.metal`) against the reference, and the pipeline each
/// resident shape selects.
@Suite(.serialized) struct Qwen4GGUFLinearTests {
    /// The GEMV sums in FP32 and rounds once to FP16: one rounding of a long
    /// dot product. The matrix-unit kernel also rounds each decoded weight to
    /// FP16 (relative 2^-11) before an FP32 sum, then the output once.
    static let gemvTolerance = Tolerance.fp16Reduction
    static let mppTolerance = Tolerance.fp16Reduction

    // MARK: CPU reference against ggml

    static let golden: [(type: GGUFResidentType, block: [UInt8], sha256: String)] =
        GGUFResidentGoldenBlocks.lines.map { line in
            let f = line.split(separator: " ")
            let hex = Array(f[1].utf8)
            let bytes = stride(from: 0, to: hex.count, by: 2).map { i in
                UInt8(String(decoding: hex[i ..< i + 2], as: UTF8.self), radix: 16)!
            }
            return (GGUFResidentType(rawValue: UInt32(f[0])!)!, bytes, String(f[2]))
        }

    @Test(arguments: GGUFResidentType.allCases)
    func referenceIsBitExactAgainstGGML(type: GGUFResidentType) {
        let blocks = Self.golden.filter { $0.type == type }
        #expect(blocks.count >= 32, "\(type.name): \(blocks.count) blocks")
        var mismatched = 0
        for g in blocks {
            #expect(g.block.count == type.blockBytes)
            var out = [Float](repeating: .nan, count: type.blockValues)
            g.block.withUnsafeBytes { raw in
                out.withUnsafeMutableBufferPointer { type.dequantizeBlock(raw.baseAddress!, into: $0.baseAddress!) }
            }
            let hex = out.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
            if hex != g.sha256 { mismatched += 1 }
        }
        #expect(mismatched == 0, "\(type.name): \(mismatched) of \(blocks.count) blocks differ from ggml")
    }

    /// The runtime's type table matches the reference's.
    @Test func runtimeTypesMatchTheReference() {
        #expect(Qwen4GGUFTensorType.allCases.count == GGUFResidentType.allCases.count)
        for t in Qwen4GGUFTensorType.allCases {
            let r = GGUFResidentType(rawValue: t.rawValue)
            #expect(r != nil)
            #expect(r?.blockBytes == t.blockBytes && r?.blockValues == t.blockValues
                    && r?.kernelSuffix == t.kernelSuffix, "\(t)")
        }
    }

    // MARK: Fixtures

    /// Random blocks with finite scales: random bytes, then each FP16 scale
    /// field set to a value in the range real weights use. BF16 values are
    /// Gaussian, truncated from FP32.
    static func randomRows(_ type: GGUFResidentType, rows: Int, cols: Int, rng: inout SplitMix64) -> [UInt8] {
        let n = type.rowBytes(cols: cols) * rows
        var bytes = (0..<n).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        func setHalf(_ off: Int, _ v: Float) {
            let bits = Float16(v).bitPattern
            bytes[off] = UInt8(bits & 0xFF)
            bytes[off + 1] = UInt8(bits >> 8)
        }
        let blocks = n / type.blockBytes
        for b in 0..<blocks {
            let o = b * type.blockBytes
            switch type {
            case .q4K, .q5K:
                setHalf(o, rng.uniform(1e-4, 4e-3))
                setHalf(o + 2, rng.uniform(1e-4, 4e-3))
            case .q6K: setHalf(o + 208, rng.uniform(-4e-3, 4e-3))
            case .iq4xs: setHalf(o, rng.uniform(-4e-3, 4e-3))
            case .q8_0: setHalf(o, rng.uniform(-4e-2, 4e-2))
            case .bf16:
                for j in 0..<16 {
                    let bits = (rng.uniform(-0.1, 0.1)).bitPattern >> 16
                    bytes[o + 2 * j] = UInt8(bits & 0xFF)
                    bytes[o + 2 * j + 1] = UInt8(bits >> 8)
                }
            }
        }
        return bytes
    }

    static func buffer(_ device: MTLDevice, bytes: [UInt8]) throws -> MTLBuffer {
        try #require(device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared))
    }

    static func readHalves(_ b: MTLBuffer, count: Int) -> [Float] {
        let p = b.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    /// y[t, r] = sum_k W[r, k] x[t, k] in Double.
    static func matmul(_ w: [Float], _ x: [Float16], m: Int, n: Int, t: Int) -> [Float] {
        var y = [Float](repeating: 0, count: t * m)
        for tt in 0..<t {
            for r in 0..<m {
                var s = 0.0
                for k in 0..<n { s += Double(w[r * n + k]) * Double(x[tt * n + k]) }
                y[tt * m + r] = Float(s)
            }
        }
        return y
    }

    // MARK: Loader

    @Test(arguments: GGUFResidentType.allCases)
    func loaderDecodesExactly(type: GGUFResidentType) throws {
        let context = try MetalContext()
        let rows = 16, cols = 1024
        var rng = SplitMix64(seed: 0x4B_0001 + UInt64(type.rawValue))
        let bytes = Self.randomRows(type, rows: rows, cols: cols, rng: &rng)
        let reference = bytes.withUnsafeBytes { type.dequantize($0.baseAddress!, rows: rows, cols: cols) }
        let src = try Self.buffer(context.device, bytes: bytes)
        let out = try #require(context.device.makeBuffer(length: rows * cols * 4, options: .storageModeShared))
        var p = (UInt32(rows), UInt32(cols), UInt32(type.rowBytes(cols: cols)))
        let pso = try context.pipeline("qwen4_gguf_dequant_rows_\(type.kernelSuffix)")
        let cb = try #require(context.queue.makeCommandBuffer())
        let enc = try #require(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(pso)
        enc.setBuffer(src, offset: 0, index: 0)
        enc.setBuffer(out, offset: 0, index: 1)
        enc.setBytes(&p, length: 12, index: 2)
        enc.dispatchThreads(MTLSize(width: rows * cols / 16, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let gpu = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: rows * cols),
                                            count: rows * cols))
        #expect(gpu.map(\.bitPattern) == reference.map(\.bitPattern), "\(type.name)")
    }

    // MARK: Kernels against the reference

    /// Runs `W · x` for `t` tokens through the wrapper; returns y and the reference.
    static func product(_ type: GGUFResidentType, m: Int, n: Int, t: Int, seed: UInt64) throws
        -> (gpu: [Float], reference: [Float], kernel: String) {
        let context = try MetalContext()
        let linear = try Qwen4GGUFLinear(context: context)
        let rt = try #require(Qwen4GGUFTensorType(rawValue: type.rawValue))
        var rng = SplitMix64(seed: seed)
        let bytes = randomRows(type, rows: m, cols: n, rng: &rng)
        let w = bytes.withUnsafeBytes { type.dequantize($0.baseAddress!, rows: m, cols: n) }
        let x16 = (0..<(t * n)).map { _ in Float16(rng.uniform(-1, 1)) }
        // An odd-but-even weight offset, as a GGUF tensor inside a file can have.
        let wbuf = try buffer(context.device, bytes: [0, 0] + bytes)
        let xbuf = try #require(Fp16Buffer.make(context.device, halves: x16))
        let ybuf = try #require(Fp16Buffer.make(context.device, count: t * m))
        let name = try linear.selection(t: t, m: m, n: n, type: rt)
        let cb = try #require(context.queue.makeCommandBuffer())
        try linear.encode(commandBuffer: cb, type: rt, weights: wbuf, weightsOffset: 2,
                          x: xbuf, y: ybuf, m: m, n: n, t: t)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        return (readHalves(ybuf, count: t * m), matmul(w, x16, m: m, n: n, t: t), name)
    }

    @Test(arguments: GGUFResidentType.allCases)
    func gemvMatchesReference(type: GGUFResidentType) throws {
        for (m, n) in [(72, 2048), (13, 512)] {
            let r = try Self.product(type, m: m, n: n, t: 1, seed: 0x4B_0101 + UInt64(type.rawValue))
            #expect(r.kernel == "qwen4_gguf_gemv_\(type.kernelSuffix)")
            #expect(RelError.compute(actual: r.gpu, reference: r.reference) < Self.gemvTolerance, "\(type.name) m=\(m) n=\(n)")
        }
        let small = try Self.product(type, m: 40, n: 256, t: 1, seed: 0x4B_0201 + UInt64(type.rawValue))
        #expect(small.kernel == "qwen4_gguf_gemv16_\(type.kernelSuffix)")
        #expect(RelError.compute(actual: small.gpu, reference: small.reference) < Self.gemvTolerance, "\(type.name) n=256")
    }

    @Test(arguments: GGUFResidentType.allCases)
    func mppMatchesReference(type: GGUFResidentType) throws {
        let context = try MetalContext()
        let linear = try Qwen4GGUFLinear(context: context)
        guard linear.mppUnavailableReason == nil else {
            #expect(!Qwen4IQPrefillMPPTests.mustHaveMatrixUnits(context.device))
            return
        }
        // Rows and tokens not multiples of the 64 x 64 tile.
        let r = try Self.product(type, m: 100, n: 512, t: 70, seed: 0x4B_0301 + UInt64(type.rawValue))
        #expect(r.kernel == "qwen4_gguf_mpp_\(type.kernelSuffix)")
        #expect(r.gpu.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: r.gpu, reference: r.reference) < Self.mppTolerance, "\(type.name)")
    }

    /// A fused tensor's row ranges (as Phase 5 splits `attn_qkv_gate`), each
    /// encoded into one open encoder and its own `[t, width]` destination.
    @Test(arguments: [1, 70])
    func rowRangesOfAFusedTensor(t: Int) throws {
        let context = try MetalContext()
        let linear = try Qwen4GGUFLinear(context: context)
        if t > 1, linear.mppUnavailableReason != nil { return }
        let type = GGUFResidentType.q5K, rt = Qwen4GGUFTensorType.q5K
        let m = 96, n = 512, ranges = [0..<24, 24..<40, 40..<96]
        var rng = SplitMix64(seed: 0x4B_0401 + UInt64(t))
        let bytes = Self.randomRows(type, rows: m, cols: n, rng: &rng)
        let w = bytes.withUnsafeBytes { type.dequantize($0.baseAddress!, rows: m, cols: n) }
        let x16 = (0..<(t * n)).map { _ in Float16(rng.uniform(-1, 1)) }
        let reference = Self.matmul(w, x16, m: m, n: n, t: t)
        let wbuf = try Self.buffer(context.device, bytes: [0, 0] + bytes)
        let xbuf = try #require(Fp16Buffer.make(context.device, halves: x16))
        // Each part lands one half in, to exercise an even, unaligned y offset.
        let ybufs = try ranges.map { try #require(Fp16Buffer.make(context.device, count: t * $0.count + 1)) }
        let cb = try #require(context.queue.makeCommandBuffer())
        let enc = try #require(cb.makeComputeCommandEncoder())
        for (range, ybuf) in zip(ranges, ybufs) {
            try linear.encode(encoder: enc, type: rt, weights: wbuf,
                              weightsOffset: 2 + range.lowerBound * rt.rowBytes(cols: n),
                              x: xbuf, y: ybuf, yOffset: 2, m: range.count, n: n, t: t,
                              yStride: range.count)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let tol = t == 1 ? Self.gemvTolerance : Self.mppTolerance
        for (range, ybuf) in zip(ranges, ybufs) {
            let gpu = Array(Self.readHalves(ybuf, count: t * range.count + 1).dropFirst())
            let ref = (0..<t).flatMap { tt in range.map { reference[tt * m + $0] } }
            #expect(RelError.compute(actual: gpu, reference: ref) < tol, "rows \(range) t=\(t)")
        }
        // Misaligned offsets throw before anything is encoded.
        let cb2 = try #require(context.queue.makeCommandBuffer())
        #expect(throws: Qwen4GGUFLinearError.self) {
            try linear.encode(commandBuffer: cb2, type: rt, weights: wbuf, weightsOffset: 1,
                              x: xbuf, y: ybufs[0], m: 24, n: n, t: t)
        }
        #expect(throws: Qwen4GGUFLinearError.self) {
            try linear.encode(commandBuffer: cb2, type: rt, weights: wbuf, x: xbuf, xOffset: 2,
                              y: ybufs[0], m: 24, n: n, t: t)
        }
    }

    // MARK: Pipeline selection

    /// Every resident GEMV/matmul shape of ISTA's build, layers 0-39 (M x K,
    /// GGUF ne1 x ne0), from gguf_tensors.json. The F32 router and shared gate
    /// are stored as BF16.
    static let residentShapes: [(Qwen4GGUFTensorType, Int, Int)] = [
        (.q6K, 248_320, 2048), (.q6K, 2048, 4096),
        (.q5K, 12_288, 2048), (.q5K, 8192, 2048), (.q5K, 2048, 4096),
        (.q4K, 12_288, 2048), (.q4K, 8192, 2048), (.q4K, 2048, 4096),
        (.iq4xs, 12_288, 2048), (.iq4xs, 8192, 2048), (.iq4xs, 2048, 4096),
        (.q8_0, 512, 2048), (.q8_0, 2048, 512), (.q8_0, 8192, 256), (.q8_0, 260, 8192),
        (.bf16, 512, 2048), (.bf16, 128, 2048), (.bf16, 256, 2048), (.bf16, 1, 2048),
        (.bf16, 64, 2048), (.bf16, 8192, 2048), (.bf16, 2048, 2048),
        (.bf16, 256, 8192), (.bf16, 8192, 256),
    ]

    @Test func everyResidentShapeSelectsAFastPath() throws {
        let context = try MetalContext()
        let linear = try Qwen4GGUFLinear(context: context)
        if Qwen4IQPrefillMPPTests.mustHaveMatrixUnits(context.device) {
            #expect(linear.mppUnavailableReason == nil, "\(linear.mppUnavailableReason ?? "")")
        }
        for (type, m, n) in Self.residentShapes {
            let gemv = n < 512 ? "qwen4_gguf_gemv16_" : "qwen4_gguf_gemv_"
            #expect(try linear.selection(t: 1, m: m, n: n, type: type) == gemv + type.kernelSuffix)
            for t in [2, 70, 1024] {
                if linear.mppUnavailableReason == nil {
                    #expect(try linear.selection(t: t, m: m, n: n, type: type) == "qwen4_gguf_mpp_\(type.kernelSuffix)")
                } else {
                    #expect(throws: Qwen4GGUFLinearError.self) { try linear.selection(t: t, m: m, n: n, type: type) }
                }
            }
        }
        // conv1d's 4-wide rows are not a matmul here; such a shape fails loudly.
        #expect(throws: Qwen4GGUFLinearError.self) { try linear.selection(t: 1, m: 8192, n: 4, type: .bf16) }
        #expect(throws: Qwen4GGUFLinearError.self) { try linear.selection(t: 64, m: 64, n: 48, type: .bf16) }
    }
}
