import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The GGUF loader (`qwen4_gguf_loader.metal`) and Qwen4's i-quant routed
/// prefill on the matrix units (`qwen4_moe_iq_mpp.metal`) against the GGUF IQ
/// CPU reference, which is bit-exact with ggml on real blocks.
@Suite(.serialized) struct Qwen4IQPrefillMPPTests {
    typealias Base = Qwen4RoutedExpertsIQTests
    static let d = Base.d, f = Base.f

    /// The prefill rounds inputs to FP16 (exact: the runner's input is FP16),
    /// every decoded weight to FP16 (relative 2^-12 each) and the activations
    /// to FP16 with a power-of-two scale, and sums in FP32 on the matrix
    /// units. The activations are one rounding of a 1024-term dot product:
    /// `fp16Reduction`; the output chains two such stages: `fp16ChainedReduction`.
    static let actsTolerance = Tolerance.fp16Reduction
    static let outputTolerance = Tolerance.fp16ChainedReduction

    /// ISTA's (gate/up, down) types for layers 0 to 39, ggml type ids, from
    /// `results/validation-results-2026-12-10-qwen4-iq3xxs-quality/raw/iq_layout.json`.
    static let istaLayers: [(UInt32, UInt32)] = [
        (16, 21), (29, 16), (16, 17), (22, 22), (16, 21), (17, 21), (22, 21), (21, 21), (22, 18), (16, 21),
        (22, 18), (22, 21), (17, 22), (18, 21), (16, 21), (21, 21), (21, 21), (22, 21), (22, 21), (21, 21),
        (21, 21), (21, 21), (17, 21), (21, 21), (21, 21), (21, 21), (17, 18), (21, 21), (22, 22), (21, 21),
        (21, 21), (21, 21), (21, 21), (22, 21), (18, 21), (21, 22), (21, 21), (18, 18), (21, 21), (21, 21),
    ]

    /// Devices that must have the matrix-unit path: the phone and Apple
    /// silicon Macs (the M1 runs MSL 4 tensor ops emulated).
    static func mustHaveMatrixUnits(_ device: MTLDevice) -> Bool {
        device.supportsFamily(.apple10) || device.name.hasPrefix("Apple M")
    }

    // MARK: Loader

    /// Each type's `decode16` equals the CPU reference bit for bit.
    @Test(arguments: Qwen4IQExpertType.allCases)
    func loaderDecodesExactly(type: Qwen4IQExpertType) throws {
        let context = try MetalContext()
        let rows = 64, cols = 1024
        var rng = SplitMix64(seed: 0x4A_0001 + UInt64(type.rawValue))
        let bytes = Base.randomPart(type, rows: rows, cols: cols, rng: &rng)
        let reference = Base.dequant(bytes, type, rows: rows, cols: cols)
        let src = try Base.makeBuffer(context.device, bytes: bytes)
        let out = try #require(context.device.makeBuffer(length: rows * cols * 4, options: .storageModeShared))
        var p = (UInt32(rows), UInt32(cols), UInt32(type.rowBytes(inputs: cols)))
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
        let gpu = Base.read(out, count: rows * cols)
        #expect(gpu.map(\.bitPattern) == reference.map(\.bitPattern), "\(type.ggmlName)")
    }

    // MARK: Pipeline selection

    /// Every ISTA layer selects the matrix-unit pipelines of its own types,
    /// and the simple prefill kernels are gone, so nothing can fall back.
    @Test func everyLayerSelectsTheMatrixUnitPipelines() throws {
        let context = try MetalContext()
        let kernel = try Qwen4RoutedExpertsIQ(context: context)
        let names = context.library.functionNames
        #expect(!names.contains { $0.hasPrefix("qwen4_moe_iq_prefill_") })
        if Self.mustHaveMatrixUnits(context.device) {
            #expect(kernel.prefillAvailable, "\(kernel.prefillUnavailableReason ?? "")")
        }
        guard kernel.prefillAvailable else {
            // A device without tensor ops refuses every layer, loudly.
            #expect(throws: Qwen4IQPrefillError.self) { try kernel.requirePrefill() }
            return
        }
        #expect(Self.istaLayers.count == 40)
        for (layer, ids) in Self.istaLayers.enumerated() {
            let gu = try #require(Qwen4IQExpertType(rawValue: ids.0))
            let dn = try #require(Qwen4IQExpertType(rawValue: ids.1))
            let blob = try Qwen4IQExpertBlob(gateUp: gu, down: dn, hiddenSize: 2048, intermediateSize: 512)
            let selected = try kernel.prefillSelection(for: blob)
            #expect(selected.gateUp == "qwen4_moe_iq_mpp_gate_up_\(gu.kernelSuffix)", "layer \(layer)")
            #expect(selected.down == "qwen4_moe_iq_mpp_down_\(dn.kernelSuffix)", "layer \(layer)")
        }
    }

    /// The pair-tile cut: at most 32 pairs a tile, in slot order, none for an
    /// empty slot.
    @Test func listsCutPairTiles() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let lists = try Qwen4IQPrefillLists(device: device, maxAssignments: 1024)
        let counts = [70, 0, 32, 1, 33, 0, 0, 5]
        lists.fill(slots: counts.map { c in (0..<c).map { (UInt32($0), Float($0)) } })
        #expect(lists.assignmentCount == counts.reduce(0, +))
        let t = lists.tiles.contents().bindMemory(to: UInt32.self, capacity: lists.tileCount * 4)
        let got = (0..<lists.tileCount).map { [t[4 * $0], t[4 * $0 + 1], t[4 * $0 + 2]] }
        #expect(got == [[0, 0, 32], [0, 32, 32], [0, 64, 6], [2, 70, 32], [3, 102, 1],
                        [4, 103, 32], [4, 135, 1], [7, 136, 5]])
        #expect(lists.tileCount <= Qwen4IQPrefillLists.maxTiles(assignments: lists.assignmentCount))
    }

    // MARK: Prefill against the reference

    struct Case {
        let perSlot: [[(token: Int, weight: Float)]]
        let x16: [Float16]
        let base: [Float]
    }

    /// `tokens` tokens: slot 0 takes every token (more than one pair-tile),
    /// slot 6 none, the others about half.
    static func makeCase(tokens: Int, seed: UInt64) -> Case {
        var rng = SplitMix64(seed: seed)
        let x16 = (0..<(tokens * d)).map { _ in Float16(rng.uniform(-1, 1)) }
        let base = (0..<(tokens * d)).map { _ in rng.uniform(-0.5, 0.5) }
        var perSlot: [[(token: Int, weight: Float)]] = Array(repeating: [], count: Base.slots)
        for t in 0..<tokens {
            for s in 0..<Base.slots where s != 6 && (s == 0 || rng.next() % 2 == 0) {
                perSlot[s].append((t, rng.uniform(0.05, 0.5)))
            }
        }
        return Case(perSlot: perSlot, x16: x16, base: base)
    }

    /// Runs one tile; returns y and the activations (FP16 times their scale).
    static func run(_ fx: Base.Fixture, _ c: Case, tokens: Int) throws -> (y: [Float], acts: [Float]) {
        let device = fx.context.device
        let total = c.perSlot.reduce(0) { $0 + $1.count }
        let lists = try Qwen4IQPrefillLists(device: device, maxAssignments: total)
        lists.fill(slots: c.perSlot.map { $0.map { (UInt32($0.token), $0.weight) } })
        let x = try #require(Fp16Buffer.make(device, halves: c.x16))
        let y = try Base.makeBuffer(device, floats: c.base)
        let acts = try #require(device.makeBuffer(
            length: Qwen4RoutedExpertsIQ.prefillActsBytes(maxAssignments: total), options: .storageModeShared))
        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
        try fx.kernel.encodePrefill(commandBuffer: cb, blob: fx.layout, routedArgBuffer: arg,
                                    routedBlobs: fx.blobBuffers, x16: x, lists: lists, acts: acts,
                                    y: y, d: UInt32(d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let a16 = acts.contents().bindMemory(to: Float16.self, capacity: total * f)
        let rows = Qwen4RoutedExpertsIQ.prefillGateUpRows
        let blocks = f / rows
        let sc = (acts.contents() + total * f * 2).bindMemory(to: Float.self, capacity: total * blocks)
        let actsGPU = (0..<(total * f)).map { i in Float(a16[i]) * sc[(i / f) * blocks + (i % f) / rows] }
        return (Base.read(y, count: tokens * d), actsGPU)
    }

    /// Every type in both roles (each type as gate/up with the next as down),
    /// 40 tokens: slot 0 spans two pair-tiles, slot 6 is empty.
    @Test(arguments: Base.pairIndices)
    func prefillMatchesReference(pair: Int) throws {
        let (gu, dn) = Base.pairs[pair]
        let fx = try Base.makeFixture(gateUp: gu, down: dn, seed: 0x4A_0501 + UInt64(pair))
        guard fx.kernel.prefillAvailable else {
            #expect(!Self.mustHaveMatrixUnits(fx.context.device))
            return
        }
        let tokens = 40
        let c = Self.makeCase(tokens: tokens, seed: 0x4A_0601 + UInt64(pair))
        let (actual, actsGPU) = try Self.run(fx, c, tokens: tokens)

        var actsRef: [Float] = []
        var expected = c.base
        for (s, list) in c.perSlot.enumerated() {
            for e in list {
                let xt = c.x16[(e.token * Self.d)..<((e.token + 1) * Self.d)].map { Float($0) }
                let a = Base.activations(fx.experts[s], x: xt)
                actsRef += a
                let y = Base.routed([fx.experts[s]], acts: [a], weights: [e.weight])
                for r in 0..<Self.d { expected[e.token * Self.d + r] += y[r] }
            }
        }
        #expect(RelError.compute(actual: actsGPU, reference: actsRef) < Self.actsTolerance,
                "gate/up \(gu.ggmlName)")
        #expect(actual.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: actual, reference: expected) < Self.outputTolerance,
                "down \(dn.ggmlName)")
    }

    /// The same tile twice gives bit-identical output (the adds into y run in
    /// a fixed order).
    @Test func prefillIsDeterministic() throws {
        let fx = try Base.makeFixture(gateUp: .iq3s, down: .iq3s, seed: 0x4A_0701)
        guard fx.kernel.prefillAvailable else { return }
        let c = Self.makeCase(tokens: 72, seed: 0x4A_0702)
        let first = try Self.run(fx, c, tokens: 72).y
        let second = try Self.run(fx, c, tokens: 72).y
        #expect(first.map(\.bitPattern) == second.map(\.bitPattern))
    }
}
