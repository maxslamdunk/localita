import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Profiling: the GGUF resident kernels (`qwen4_gguf_linear.metal`) at
/// Qwen4's resident shapes against the 8-bit floor (`Qwen4Linear`: the
/// `qwen4_int8_gemv_f16` GEMV and the `qwen4_mpp_int8_affine_f16` matmul) at
/// the same shape. Targets: results/benchmark-results-2026-12-19-qwen4-gguf-resident/targets.md.
///
/// GEMV weights rotate over enough copies (64 MiB or more) that they come
/// from memory, not the system cache. Skipped unless `QWEN4_KERNEL_BENCH` is
/// set (on the phone, `TEST_RUNNER_QWEN4_KERNEL_BENCH=1`).
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["QWEN4_KERNEL_BENCH"] != nil))
struct Qwen4GGUFLinearBench {
    let context: MetalContext
    var device: MTLDevice { context.device }
    static let pauseSeconds = Double(ProcessInfo.processInfo.environment["QWEN4_BENCH_PAUSE"] ?? "") ?? 2
    static let prefillTokens = 1024

    init() throws { context = try MetalContext() }

    /// (type, M, K), one per distinct resident shape; the head is GEMV only.
    static let shapes: [(Qwen4GGUFTensorType, Int, Int)] = [
        (.q6K, 248_320, 2048), (.q6K, 2048, 4096),
        (.q5K, 12_288, 2048), (.q5K, 8192, 2048), (.q5K, 2048, 4096),
        (.q4K, 12_288, 2048), (.q4K, 2048, 4096),
        (.iq4xs, 12_288, 2048), (.iq4xs, 8192, 2048), (.iq4xs, 2048, 4096),
        (.q8_0, 512, 2048), (.q8_0, 2048, 512), (.q8_0, 8192, 256), (.q8_0, 260, 8192),
        (.bf16, 512, 2048), (.bf16, 256, 2048), (.bf16, 8192, 2048), (.bf16, 2048, 2048),
    ]

    static func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }

    /// Median GPU seconds per product over `reps` command buffers of `perCB` products each.
    func time(reps: Int = 7, perCB: Int, encode: (MTLCommandBuffer, Int) throws -> Void) throws -> Double {
        var samples: [Double] = []
        var i = 0
        for rep in 0..<(reps + 1) {
            let cb = try #require(context.queue.makeCommandBuffer())
            for _ in 0..<perCB { try encode(cb, i); i += 1 }
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            if rep > 0 { samples.append((cb.gpuEndTime - cb.gpuStartTime) / Double(perCB)) }
        }
        return Self.median(samples)
    }

    func randomBuffer(_ bytes: Int, rng: inout SplitMix64) throws -> MTLBuffer {
        let b = try #require(device.makeBuffer(length: bytes, options: .storageModeShared))
        let p = b.contents().bindMemory(to: UInt64.self, capacity: bytes / 8)
        for i in 0..<(bytes / 8) { p[i] = rng.next() }
        return b
    }

    /// Weights with finite FP16 scales: random blocks from the test fixture, tiled.
    func ggufWeights(_ type: Qwen4GGUFTensorType, m: Int, k: Int, rng: inout SplitMix64) throws -> MTLBuffer {
        let rt = try #require(GGUFResidentType(rawValue: type.rawValue))
        let seedRows = Qwen4GGUFLinearTests.randomRows(rt, rows: 16, cols: k, rng: &rng)
        let total = type.rowBytes(cols: k) * m
        let b = try #require(device.makeBuffer(length: total, options: .storageModeShared))
        let p = b.contents().bindMemory(to: UInt8.self, capacity: total)
        seedRows.withUnsafeBytes { s in
            var off = 0
            while off < total {
                let n = min(s.count, total - off)
                memcpy(p + off, s.baseAddress!, n)
                off += n
            }
        }
        return b
    }

    @Test func residentShapes() throws {
        let gguf = try Qwen4GGUFLinear(context: context)
        let lin = try Qwen4Linear(context: context)
        var rng = SplitMix64(seed: 0x4B_B001)
        var gemvBytes = 0.0, gemvSeconds = 0.0, floorGemvSeconds = 0.0
        for (type, m, k) in Self.shapes {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let bytes = type.rowBytes(cols: k) * m
            let floorBytes = m * k + m * (k / 64) * 4
            let copies = max(1, min(32, (64 << 20) / bytes + 1))
            let ws = try (0..<copies).map { _ in try ggufWeights(type, m: m, k: k, rng: &rng) }
            let fw = try (0..<copies).map { _ in try randomBuffer(m * k, rng: &rng) }
            let fs = try (0..<copies).map { _ in try #require(device.makeBuffer(length: m * k / 64 * 2, options: .storageModeShared)) }
            let fb = try (0..<copies).map { _ in try #require(device.makeBuffer(length: m * k / 64 * 2, options: .storageModeShared)) }
            let t = Self.prefillTokens
            let x = try #require(Fp16Buffer.make(device, values: (0..<(t * k)).map { _ in rng.uniform(-1, 1) }))
            let y = try #require(device.makeBuffer(length: t * m * 2, options: .storageModePrivate))
            let perCB = max(copies, 16)

            let g = try time(perCB: perCB) { cb, i in
                try gguf.encode(commandBuffer: cb, type: type, weights: ws[i % copies], x: x, y: y, m: m, n: k, t: 1)
            }
            let f = try time(perCB: perCB) { cb, i in
                lin.encodeMatmul(commandBuffer: cb, weights: fw[i % copies], scales: fs[i % copies],
                                 biases: fb[i % copies], x: x, y: y, m: m, n: k, t: 1)
            }
            gemvBytes += Double(bytes); gemvSeconds += g; floorGemvSeconds += f
            let gbs = Double(bytes) / g / 1e9, fgbs = Double(floorBytes) / f / 1e9
            print(String(format: "[qwen4-gguf-bench] gemv %@ m=%d k=%d device=%@ ms=%.3f GBs=%.1f floor_ms=%.3f floor_GBs=%.1f ratio_GBs=%.2f speedup=%.2f",
                         type.kernelSuffix, m, k, device.name, g * 1e3, gbs, f * 1e3, fgbs, gbs / fgbs, f / g))

            guard m < 100_000, gguf.mppUnavailableReason == nil, lin.hasMPP else { continue }
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let gm = try time(reps: 5, perCB: 4) { cb, _ in
                try gguf.encode(commandBuffer: cb, type: type, weights: ws[0], x: x, y: y, m: m, n: k, t: t)
            }
            let fm = try time(reps: 5, perCB: 4) { cb, _ in
                lin.encodeMatmul(commandBuffer: cb, weights: fw[0], scales: fs[0], biases: fb[0],
                                 x: x, y: y, m: m, n: k, t: t)
            }
            let flops = 2.0 * Double(m) * Double(k) * Double(t)
            print(String(format: "[qwen4-gguf-bench] mpp %@ m=%d k=%d t=%d device=%@ ms=%.3f TFLOPs=%.3f floor_ms=%.3f floor_TFLOPs=%.3f ratio=%.2f",
                         type.kernelSuffix, m, k, t, device.name, gm * 1e3, flops / gm / 1e12, fm * 1e3, flops / fm / 1e12, fm / gm))
        }
        print(String(format: "[qwen4-gguf-bench] gemv all-shapes GBs=%.1f ms=%.2f floor_ms=%.2f",
                     gemvBytes / gemvSeconds / 1e9, gemvSeconds * 1e3, floorGemvSeconds * 1e3))
    }
}
