import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Profiling: format 2.0's kernel variants (ISTA migration Phase 5) against
/// the 1.x kernels they sit beside, at T = 1 and T = 1024. Targets:
/// results/benchmark-results-2026-12-19-qwen4-runtime-v2/targets.md.
///
/// Each pair runs on identical shapes with the same buffers apart from the
/// weight vector's type. Medians of GPU time over command buffers of many
/// dispatches. Skipped unless `QWEN4_KERNEL_BENCH` is set.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["QWEN4_KERNEL_BENCH"] != nil))
struct Qwen4FormatV2KernelBench {
    let context: MetalContext
    var device: MTLDevice { context.device }
    static let pauseSeconds = Double(ProcessInfo.processInfo.environment["QWEN4_BENCH_PAUSE"] ?? "") ?? 1

    init() throws { context = try MetalContext() }

    func time(reps: Int = 9, perCB: Int, encode: (MTLCommandBuffer) throws -> Void) throws -> Double {
        var samples: [Double] = []
        for rep in 0..<(reps + 1) {
            let cb = try #require(context.queue.makeCommandBuffer())
            for _ in 0..<perCB { try encode(cb) }
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            if rep > 0 { samples.append((cb.gpuEndTime - cb.gpuStartTime) / Double(perCB)) }
        }
        return samples.sorted()[samples.count / 2]
    }

    /// A buffer of `count` values of `bytesPer` bytes, every one `pattern`.
    func filled(_ count: Int, _ pattern: UInt32, bytesPer: Int) throws -> MTLBuffer {
        let b = try #require(device.makeBuffer(length: max(count * bytesPer, 16), options: .storageModeShared))
        switch bytesPer {
        case 2:
            let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count { p[i] = UInt16(truncatingIfNeeded: pattern) }
        case 4:
            let p = b.contents().bindMemory(to: UInt32.self, capacity: count)
            for i in 0..<count { p[i] = pattern }
        default:
            memset(b.contents(), Int32(pattern & 0xFF), count * bytesPer)
        }
        return b
    }
    func half(_ count: Int, _ v: Float = 0.5) throws -> MTLBuffer {
        try filled(count, UInt32(Float16(v).bitPattern), bytesPer: 2)
    }
    func f32(_ count: Int, _ v: Float = 0.5) throws -> MTLBuffer { try filled(count, v.bitPattern, bytesPer: 4) }
    func bf16(_ count: Int, _ v: Float = 0.5) throws -> MTLBuffer { try filled(count, v.bitPattern >> 16, bytesPer: 2) }
    /// The weight vector in 1.x's type (BF16) or 2.0's (F32).
    func vector(_ format: Qwen4WeightFormat, _ count: Int, _ v: Float = 0.9) throws -> MTLBuffer {
        format == .gguf ? try f32(count, v) : try bf16(count, v)
    }

    func report(_ name: String, t: Int, base: Double, v2: Double) {
        print(String(format: "[qwen4-v2-bench] %@ t=%d device=%@ v1_us=%.2f v2_us=%.2f ratio=%.3f",
                     name, t, device.name, base * 1e6, v2 * 1e6, v2 / base))
    }

    static let tokenCounts = [1, 1024]

    @Test func embedding() throws {
        let lin = try Qwen4Linear(context: context)
        for t in Self.tokenCounts {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let x = try #require(device.makeBuffer(length: t * 8192 * 4, options: .storageModePrivate))
            let table = try filled(t * 2048, 0x7F, bytesPer: 1)
            let scales = try bf16(t * 32, 0.01), biases = try bf16(t * 32, -0.5)
            let tokens = try #require(device.makeBuffer(length: t * 4, options: .storageModeShared))
            let tp = tokens.contents().bindMemory(to: UInt32.self, capacity: t)
            for i in 0..<t { tp[i] = UInt32(i) }
            let rows = try bf16(t * 2048, 0.25)
            let perCB = t == 1 ? 256 : 16
            let base = try time(perCB: perCB) { cb in
                lin.encodeEmbed(commandBuffer: cb, table: table, scales: scales, biases: biases,
                                tokens: tokens, x: x, t: t)
            }
            let v2 = try time(perCB: perCB) { cb in lin.encodeEmbedBF16(commandBuffer: cb, rows: rows, x: x, t: t) }
            report("embed_streams(int8 -> bf16)", t: t, base: base, v2: v2)
        }
    }

    @Test func ngramRows() throws {
        let v1 = try Qwen4PLE(context: context, format: .mlx)
        let v2k = try Qwen4PLE(context: context, format: .gguf)
        for t in Self.tokenCounts {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let e = try #require(device.makeBuffer(length: t * 2048 * 2, options: .storageModePrivate))
            let rows4 = try filled(t * 16 * 72, 0x3C00_3C00, bytesPer: 4)
            let rows8 = try filled(t * 16 * 136, 0x0101_2000, bytesPer: 4)
            let perCB = t == 1 ? 256 : 32
            let base = try time(perCB: perCB) { cb in v1.encodeDequantRows(commandBuffer: cb, rows: rows4, e: e, tokenCount: t) }
            let v2 = try time(perCB: perCB) { cb in v2k.encodeDequantRows(commandBuffer: cb, rows: rows8, e: e, tokenCount: t) }
            report("ple_dequant_rows(4-bit -> q8_0)", t: t, base: base, v2: v2)
        }
    }

    @Test func hyperConnection() throws {
        for t in Self.tokenCounts {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let x = try f32(t * 8192), n = try half(t * 8192), inv = try f32(t * 4)
            let up = try half(t * 8192), d = try half(t * 260), h = try half(t * 2048), inj = try f32(t * 4)
            var result: [Qwen4WeightFormat: Double] = [:]
            for format in [Qwen4WeightFormat.mlx, .gguf] {
                let hc = try Qwen4HyperConnection(context: context, format: format)
                let w = try vector(format, 8192)
                result[format] = try time(perCB: t == 1 ? 256 : 16) { cb in
                    hc.encodeNorm(commandBuffer: cb, x: x, hcNorm: w, n: n, invRms: inv, tokenCount: t)
                    hc.encodeMix(commandBuffer: cb, x: x, hcNorm: w, invRms: inv, up: up, d: d, h: h,
                                 inject: inj, tokenCount: t)
                }
            }
            report("hc_norm+hc_mix(bf16 -> f32)", t: t, base: result[.mlx]!, v2: result[.gguf]!)
        }
    }

    @Test func attentionPrep() throws {
        for t in Self.tokenCounts {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let qg = try half(t * 8192), k = try half(t * 512), v = try half(t * 512)
            let qOut = try half(t * 4096), kc = try half(t * 512), vc = try half(t * 512)
            var result: [Qwen4WeightFormat: Double] = [:]
            for format in [Qwen4WeightFormat.mlx, .gguf] {
                let fa = try Qwen4FullAttention(context: context, format: format)
                let qn = try vector(format, 256), kn = try vector(format, 256)
                result[format] = try time(perCB: t == 1 ? 256 : 32) { cb in
                    fa.encodeQKPrep(commandBuffer: cb, qg: qg, k: k, v: v, qNorm: qn, kNorm: kn,
                                    qOut: qOut, kCache: kc, vCache: vc, tokenCount: t, startPosition: 0)
                }
            }
            report("attn_qk_prep(bf16 -> f32)", t: t, base: result[.mlx]!, v2: result[.gguf]!)
        }
    }

    @Test func ple() throws {
        for t in Self.tokenCounts {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let key = try half(t * 8192), value = try half(t * 2048), x = try f32(t * 8192)
            let coef = try f32(t * 8), state = try f32(Qwen4PLE.convStateBytes / 4, 0)
            let conv = try bf16(8192 * 4, 0.1)
            var result: [Qwen4WeightFormat: Double] = [:]
            for format in [Qwen4WeightFormat.mlx, .gguf] {
                let ple = try Qwen4PLE(context: context, format: format)
                let nk = try vector(format, 8192), nq = try vector(format, 8192), nc = try vector(format, 8192)
                result[format] = try time(perCB: t == 1 ? 256 : 16) { cb in
                    ple.encodeGate(commandBuffer: cb, key: key, value: value, x: x, normKey: nk, normQuery: nq,
                                   coef: coef, tokenCount: t)
                    ple.encodeConvAdd(commandBuffer: cb, value: value, coef: coef, normConv: nc, convWeight: conv,
                                      convState: state, x: x, tokenCount: t)
                }
            }
            report("ple_gate+conv_add(bf16 -> f32)", t: t, base: result[.mlx]!, v2: result[.gguf]!)
        }
    }

    /// The whole DeltaNet step (conv, recurrence, gated norm): 2.0 changes
    /// the recurrence (tiled order, F32 `ssm_a` and `dt_bias`) and the norm's type.
    @Test func deltaNet() throws {
        for t in Self.tokenCounts {
            Thread.sleep(forTimeInterval: Self.pauseSeconds)
            let qkv = try half(t * 8192, 0.05), z = try half(t * 4096), a = try half(t * 32, 0.1)
            let b = try half(t * 32, 0.1), out = try half(t * 4096)
            let scratch = try Qwen4DeltaNetScratch(device: device, maxTokens: t)
            let conv = try bf16(8192 * 4, 0.2)
            var result: [Qwen4WeightFormat: Double] = [:]
            for format in [Qwen4WeightFormat.mlx, .gguf] {
                let dn = try Qwen4GatedDeltaNet(context: context, format: format)
                let state = try Qwen4DeltaNetState(device: device, layerCount: 1)
                // 1.x reads A_log (here 0, so -exp = -1); 2.0 reads ssm_a = -1.
                let aw = format == .gguf ? try f32(32, -1) : try bf16(32, 0)
                let weights = Qwen4DeltaNetWeights(convWeight: conv, aLog: aw, dtBias: try vector(format, 32, 0.5),
                                                   normWeight: try vector(format, 128))
                result[format] = try time(perCB: t == 1 ? 128 : 2) { cb in
                    dn.encode(commandBuffer: cb, tokenCount: t, qkv: qkv, z: z, a: a, b: b, weights: weights,
                              state: state, layer: 0, scratch: scratch, out: out)
                }
            }
            report("deltanet(recurrent+gated_norm, v1 -> v2)", t: t, base: result[.mlx]!, v2: result[.gguf]!)
        }
    }
}
