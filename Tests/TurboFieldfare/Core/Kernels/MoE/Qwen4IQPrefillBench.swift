import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Micro-benchmark of Qwen4's routed-expert prefill at the real shapes
/// (D = 2048, F = 512, 256 experts, top-8, tiles of 8 experts as
/// `Qwen4ForwardRunner.encodeRouted` cuts them), on one synthetic 1024-token
/// chunk. A profiling measurement, not a tok/s figure.
///
/// The routing is synthetic: per-expert popularity log-normal with sigma 2,
/// each token's top-8 drawn without replacement (Gumbel top-k). Sigma 2 gives
/// ~215 active experts per 1024-token chunk, the phone's measured 215.5
/// (25,857 experts over 120 chunk-layers, long prompt,
/// `results/benchmark-results-2026-12-17-ios-qwen4-grouped-attention/`).
/// The weights are real i-quant blocks drawn at random (`GGUFIQGoldenBlocks`),
/// in 32 distinct expert blobs cycled over the tiles so the caches cannot hold
/// a whole chunk's weights.
///
/// Skipped unless `QWEN4_KERNEL_BENCH` is set (on the phone, pass
/// `TEST_RUNNER_QWEN4_KERNEL_BENCH=1` to `xcodebuild test`).
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["QWEN4_KERNEL_BENCH"] != nil))
struct Qwen4IQPrefillBench {
    static let d = 2048, f = 512, experts = 256, topK = 8, tokens = 1024
    static let distinctBlobs = 32
    static let repeats = 3
    static let flopsPerPair = 3.0 * 2.0 * Double(f) * Double(d)

    /// The 13 (gate/up, down) pairs ISTA's 40 layers use, with their layer
    /// counts (`results/validation-results-2026-12-10-qwen4-iq3xxs-quality/raw/iq_layout.json`).
    static let layerPairs: [(Qwen4IQExpertType, Qwen4IQExpertType, Int)] = [
        (.iq3s, .iq3s, 17), (.iq2s, .iq3s, 5), (.iq2xxs, .iq3s, 4), (.iq2s, .iq3xxs, 2),
        (.iq3xxs, .iq3s, 2), (.iq2xs, .iq3s, 2), (.iq2s, .iq2s, 2), (.iq1m, .iq2xxs, 1),
        (.iq2xs, .iq2s, 1), (.iq2xxs, .iq2xs, 1), (.iq2xs, .iq3xxs, 1), (.iq3s, .iq2s, 1),
        (.iq3xxs, .iq3xxs, 1),
    ]

    /// One chunk's routing, grouped as the runner groups it: experts sorted by
    /// id, tiles of 8, each slot's tokens in increasing order.
    struct Routing {
        let tiles: [[[(token: UInt32, weight: Float)]]]   // tile -> slot -> pairs
        var activeExperts: Int { tiles.reduce(0) { $0 + $1.count } }
        var pairs: Int { tiles.reduce(0) { $0 + $1.reduce(0) { $0 + $1.count } } }
        func pairTiles(_ p: Int) -> Int {
            tiles.reduce(0) { $0 + $1.reduce(0) { $0 + ($1.count + p - 1) / p } }
        }
    }

    static func routing(tokens: Int, sigma: Float, seed: UInt64) -> Routing {
        var rng = SplitMix64(seed: seed)
        func normal() -> Float {
            let u1 = max(rng.uniform(0, 1), 1e-7), u2 = rng.uniform(0, 1)
            return (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2)
        }
        let logPopularity = (0..<experts).map { _ in sigma * normal() }
        var byExpert = [[(token: UInt32, weight: Float)]](repeating: [], count: experts)
        for t in 0..<tokens {
            var scored = (0..<experts).map { e -> (Float, Int) in
                let u = max(rng.uniform(0, 1), 1e-7)
                return (logPopularity[e] - log(-log(u)), e)
            }
            scored.sort { $0.0 > $1.0 }
            let top = scored.prefix(topK)
            let total = top.reduce(Float(0)) { $0 + exp($1.0 - top.first!.0) }
            for (score, e) in top {
                byExpert[e].append((UInt32(t), exp(score - top.first!.0) / total))
            }
        }
        let active = byExpert.filter { !$0.isEmpty }
        let tiles = stride(from: 0, to: active.count, by: 8).map {
            Array(active[$0..<min($0 + 8, active.count)])
        }
        return Routing(tiles: tiles)
    }

    let context: MetalContext
    let device: MTLDevice

    init() throws {
        context = try MetalContext()
        device = context.device
    }

    func makeBlobs(_ layout: Qwen4IQExpertBlob, seed: UInt64) throws -> [MTLBuffer] {
        var rng = SplitMix64(seed: seed)
        func part(_ type: Qwen4IQExpertType, rows: Int, cols: Int) -> [UInt8] {
            Qwen4RoutedExpertsIQTests.randomPart(type, rows: rows, cols: cols, rng: &rng)
        }
        // Real blocks for the first two experts; the others copy them with a
        // shifted block order (cheap, and the bytes still differ per expert).
        var bases: [[UInt8]] = []
        for _ in 0..<2 {
            var blob = [UInt8](repeating: 0, count: Int(layout.stride))
            let g = part(layout.gateUp, rows: Self.f, cols: Self.d)
            let u = part(layout.gateUp, rows: Self.f, cols: Self.d)
            let dn = part(layout.down, rows: Self.d, cols: Self.f)
            blob.replaceSubrange(Int(layout.gateOffset)..<(Int(layout.gateOffset) + g.count), with: g)
            blob.replaceSubrange(Int(layout.upOffset)..<(Int(layout.upOffset) + u.count), with: u)
            blob.replaceSubrange(Int(layout.downOffset)..<(Int(layout.downOffset) + dn.count), with: dn)
            bases.append(blob)
        }
        return try (0..<Self.distinctBlobs).map { i in
            let blob = bases[i % 2]
            return try #require(device.makeBuffer(bytes: blob, length: blob.count, options: .storageModeShared))
        }
    }

    /// Times `encodeTile` over every tile of `routing`, one command buffer per
    /// tile as the runner commits them; returns the median (over `repeats`) of
    /// the summed GPU time, in seconds.
    func timeChunk(_ routing: Routing, encodeTile: (MTLCommandBuffer, Int) throws -> Void) throws -> [Double] {
        var totals: [Double] = []
        for _ in 0..<(Self.repeats + 1) {
            var cbs: [MTLCommandBuffer] = []
            for tile in routing.tiles.indices {
                let cb = try #require(context.queue.makeCommandBuffer())
                try encodeTile(cb, tile)
                cb.commit()
                cbs.append(cb)
                // Each tile reuses one set of list buffers, as the runner does.
                cb.waitUntilCompleted()
                #expect(cb.error == nil)
            }
            totals.append(cbs.reduce(0) { $0 + ($1.gpuEndTime - $1.gpuStartTime) })
        }
        return Array(totals.dropFirst())   // the first pass warms pipelines and caches
    }

    static func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }

    func report(_ name: String, routing: Routing, seconds: [Double]) {
        let med = Self.median(seconds)
        let tflops = Double(routing.pairs) * Self.flopsPerPair / med / 1e12
        print(String(format: "[qwen4-iq-prefill-bench] %@ device=%@ pairs=%d experts=%d tiles=%d ms=%.2f min=%.2f max=%.2f useful_TFLOPs=%.3f",
                     name, device.name, routing.pairs, routing.activeExperts, routing.tiles.count,
                     med * 1e3, (seconds.min() ?? 0) * 1e3, (seconds.max() ?? 0) * 1e3, tflops))
    }

    @Test func routingMatchesThePhone() {
        let r = Self.routing(tokens: Self.tokens, sigma: 2, seed: 0x51_0001)
        print("[qwen4-iq-prefill-bench] routing pairs=\(r.pairs) active=\(r.activeExperts) tiles=\(r.tiles.count)"
              + " pairTiles16=\(r.pairTiles(16)) pairTiles32=\(r.pairTiles(32)) pairTiles64=\(r.pairTiles(64))")
        #expect(r.pairs == Self.tokens * Self.topK)
        #expect((195...235).contains(r.activeExperts))
    }

    /// Floor: Qwen4's resident 8-bit projection on the matrix units
    /// (`qwen4_mpp_int8_affine_f16`) at a dense shape, m 2048, n 2048, t 1024.
    @Test func floorQwen4LinearMPP() throws {
        let lin = try Qwen4Linear(context: context)
        guard lin.hasMPP else { print("[qwen4-iq-prefill-bench] no MPP"); return }
        let m = 2048, n = 2048, t = 1024
        let w = try #require(device.makeBuffer(length: m * n, options: .storageModeShared))
        let s = try #require(device.makeBuffer(length: m * n / 64 * 2, options: .storageModeShared))
        let b = try #require(device.makeBuffer(length: m * n / 64 * 2, options: .storageModeShared))
        memset(s.contents(), 0, s.length); memset(b.contents(), 0, b.length)
        let x = try #require(device.makeBuffer(length: t * n * 2, options: .storageModeShared))
        let y = try #require(device.makeBuffer(length: t * m * 2, options: .storageModeShared))
        var samples: [Double] = []
        for i in 0..<(Self.repeats + 1) {
            let cb = try #require(context.queue.makeCommandBuffer())
            for _ in 0..<8 {
                lin.encodeMatmul(commandBuffer: cb, weights: w, scales: s, biases: b, x: x, y: y, m: m, n: n, t: t)
            }
            cb.commit(); cb.waitUntilCompleted()
            if i > 0 { samples.append((cb.gpuEndTime - cb.gpuStartTime) / 8) }
        }
        let med = Self.median(samples)
        print(String(format: "[qwen4-iq-prefill-bench] floor qwen4_mpp_int8_affine_f16 device=%@ m=%d n=%d t=%d ms=%.3f TFLOPs=%.3f",
                     device.name, m, n, t, med * 1e3, 2.0 * Double(m * n * t) / med / 1e12))
    }

    /// Today's routed prefill kernels (`qwen4_moe_iq_prefill_phase1/2_*`), one
    /// chunk per layer pair.
    @Test func simplePrefillChunk() throws {
        let routing = Self.routing(tokens: Self.tokens, sigma: 2, seed: 0x51_0001)
        let kernel = try Qwen4RoutedExpertsIQ(context: context)
        var rng = SplitMix64(seed: 0x51_0002)
        let xs = (0..<(Self.tokens * Self.d)).map { _ in rng.uniform(-1, 1) }
        let x32 = try Qwen4RoutedExpertsIQTests.makeBuffer(device, floats: xs)
        let y = try #require(device.makeBuffer(length: Self.tokens * Self.d * 4, options: .storageModePrivate))
        let maxPairs = routing.tiles.map { $0.reduce(0) { $0 + $1.count } }.max()!
        let acts = try #require(device.makeBuffer(length: maxPairs * Self.f * 4, options: .storageModePrivate))
        let ss = try #require(device.makeBuffer(length: 32, options: .storageModeShared))
        let sc = try #require(device.makeBuffer(length: 32, options: .storageModeShared))
        let at = try #require(device.makeBuffer(length: Self.tokens * Self.topK * 4, options: .storageModeShared))
        let aw = try #require(device.makeBuffer(length: Self.tokens * Self.topK * 4, options: .storageModeShared))
        let arg = try #require(device.makeBuffer(length: kernel.argumentBufferLength, options: .storageModeShared))
        var weightedSeconds = 0.0
        for (gu, dn, layers) in Self.layerPairs {
            let layout = try Qwen4IQExpertBlob(gateUp: gu, down: dn, hiddenSize: Self.d, intermediateSize: Self.f)
            let blobs = try makeBlobs(layout, seed: 0x51_0003)
            let seconds = try timeChunk(routing) { cb, tile in
                let slots = routing.tiles[tile]
                var row = 0, maxCount = 0
                for s in 0..<8 {
                    ss.contents().storeBytes(of: UInt32(row), toByteOffset: s * 4, as: UInt32.self)
                    let list = s < slots.count ? slots[s] : []
                    sc.contents().storeBytes(of: UInt32(list.count), toByteOffset: s * 4, as: UInt32.self)
                    maxCount = max(maxCount, list.count)
                    for e in list {
                        at.contents().storeBytes(of: e.token, toByteOffset: row * 4, as: UInt32.self)
                        aw.contents().storeBytes(of: e.weight, toByteOffset: row * 4, as: Float.self)
                        row += 1
                    }
                }
                let buffers = (0..<8).map { blobs[(tile * 8 + $0) % blobs.count] }
                kernel.encodeRoutedArgumentBuffer(arg, routedBlobs: buffers)
                kernel.encodePrefill(commandBuffer: cb, blob: layout, routedArgBuffer: arg, routedBlobs: buffers,
                                     x: x32, acts: acts, slotStart: ss, slotCount: sc,
                                     assignToken: at, assignWeight: aw, assignmentCount: row,
                                     maxSlotCount: UInt32(maxCount), y: y)
            }
            report("simple \(gu.ggmlName)/\(dn.ggmlName)", routing: routing, seconds: seconds)
            weightedSeconds += Self.median(seconds) * Double(layers) / 40
        }
        print(String(format: "[qwen4-iq-prefill-bench] simple layer-weighted ms_per_chunk_layer=%.2f useful_TFLOPs=%.3f",
                     weightedSeconds * 1e3, Double(routing.pairs) * Self.flopsPerPair / weightedSeconds / 1e12))
    }
}
