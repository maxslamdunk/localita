import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// The blob layout of i-quant experts, CPU only.
@Suite struct Qwen4IQExpertBlobTests {
    @Test func typesMatchTheReference() {
        for type in Qwen4IQExpertType.allCases {
            let ref = GGUFIQType(rawValue: type.rawValue)
            #expect(ref?.blockBytes == type.blockBytes, "\(type.ggmlName)")
        }
        #expect(Qwen4IQExpertType.allCases.count == GGUFIQType.allCases.count)
    }

    @Test func layoutAtTheRealShape() throws {
        // ISTA's most common layer: IQ3_S gate/up, IQ3_S down.
        let blob = try Qwen4IQExpertBlob(gateUp: .iq3s, down: .iq3s,
                                           hiddenSize: 2048, intermediateSize: 512)
        #expect(blob.upOffset == 450_560)
        #expect(blob.downOffset == 901_120)
        #expect(blob.payloadBytes == 1_351_680)
        #expect(blob.stride == 1_359_872)
        // Every part offset even, so the kernels' ushort loads are aligned.
        for gu in Qwen4IQExpertType.allCases {
            for dn in Qwen4IQExpertType.allCases {
                let b = try Qwen4IQExpertBlob(gateUp: gu, down: dn, hiddenSize: 2048, intermediateSize: 512)
                #expect(b.upOffset % 16 == 0 && b.downOffset % 16 == 0)
                #expect(b.stride % Qwen4IQExpertBlob.alignmentBytes == 0)
            }
        }
    }
}

/// `qwen4_moe_iq_*` against the GGUF IQ CPU reference (`GGUFIQType`, bit-exact
/// with ggml on real blocks). The fixture experts are built from those same
/// real blocks, drawn at random, so the weights have real scales and codes.
@Suite(.serialized) struct Qwen4RoutedExpertsIQTests {
    static let d = 1024
    static let f = 512
    static let slots = 8
    /// The GPU dequantizes exactly (grid bytes, signs and FP16 scales are exact
    /// in FP32); what differs from the Double reference is FP32 summation order
    /// over 1024 then 512 terms and fast-math `exp` in silu. The affine Qwen4
    /// kernels measure ~5e-7 on the same shapes; `identity` (1e-5) is the bound.
    static let tolerance = Tolerance.identity

    static let golden: [GGUFIQType: [[UInt8]]] = {
        var byType: [GGUFIQType: [[UInt8]]] = [:]
        for line in GGUFIQGoldenBlocks.lines {
            let f = line.split(separator: " ")
            let hex = Array(f[1].utf8)
            let bytes = stride(from: 0, to: hex.count, by: 2).map { i in
                UInt8(String(decoding: hex[i ..< i + 2], as: UTF8.self), radix: 16)!
            }
            byType[GGUFIQType(rawValue: UInt32(f[0])!)!, default: []].append(bytes)
        }
        return byType
    }()

    /// Each type once as gate/up, paired with the next type as down, so every
    /// type is covered in both phases.
    static let pairs: [(Qwen4IQExpertType, Qwen4IQExpertType)] = {
        let all = Qwen4IQExpertType.allCases
        return all.indices.map { (all[$0], all[($0 + 1) % all.count]) }
    }()
    static let pairIndices = Array(pairs.indices)

    struct Expert {
        let blob: [UInt8]
        let gate: [Float]   // [f, d]
        let up: [Float]     // [f, d]
        let down: [Float]   // [d, f]
    }

    struct Fixture {
        let context: MetalContext
        let kernel: Qwen4RoutedExpertsIQ
        let layout: Qwen4IQExpertBlob
        let experts: [Expert]
        let blobBuffers: [MTLBuffer]
        let x: [Float]
        let xBuffer: MTLBuffer
        let acts: MTLBuffer
    }

    static func randomPart(_ type: Qwen4IQExpertType, rows: Int, cols: Int,
                           rng: inout SplitMix64) -> [UInt8] {
        let pool = golden[GGUFIQType(rawValue: type.rawValue)!]!
        var out: [UInt8] = []
        out.reserveCapacity(rows * type.rowBytes(inputs: cols))
        for _ in 0..<(rows * cols / Qwen4IQExpertType.blockValues) {
            out += pool[Int(rng.next() % UInt64(pool.count))]
        }
        return out
    }

    static func dequant(_ bytes: [UInt8], _ type: Qwen4IQExpertType, rows: Int, cols: Int) -> [Float] {
        bytes.withUnsafeBytes {
            GGUFIQType(rawValue: type.rawValue)!.dequantize($0.baseAddress!, rows: rows, cols: cols)
        }
    }

    static func makeFixture(gateUp: Qwen4IQExpertType, down: Qwen4IQExpertType,
                            seed: UInt64) throws -> Fixture {
        let layout = try Qwen4IQExpertBlob(gateUp: gateUp, down: down, hiddenSize: d, intermediateSize: f)
        let tree = SeedTree(seed)
        var rng = tree.key("blobs")
        var experts: [Expert] = []
        for _ in 0..<slots {
            let g = randomPart(gateUp, rows: f, cols: d, rng: &rng)
            let u = randomPart(gateUp, rows: f, cols: d, rng: &rng)
            let dn = randomPart(down, rows: d, cols: f, rng: &rng)
            var blob = [UInt8](repeating: 0, count: Int(layout.stride))
            blob.replaceSubrange(Int(layout.gateOffset)..<(Int(layout.gateOffset) + g.count), with: g)
            blob.replaceSubrange(Int(layout.upOffset)..<(Int(layout.upOffset) + u.count), with: u)
            blob.replaceSubrange(Int(layout.downOffset)..<(Int(layout.downOffset) + dn.count), with: dn)
            experts.append(Expert(blob: blob,
                                  gate: dequant(g, gateUp, rows: f, cols: d),
                                  up: dequant(u, gateUp, rows: f, cols: d),
                                  down: dequant(dn, down, rows: d, cols: f)))
        }
        var xRNG = tree.key("x")
        let x = (0..<d).map { _ in xRNG.uniform(-1, 1) }
        let context = try MetalContext()
        let kernel = try Qwen4RoutedExpertsIQ(context: context)
        let blobBuffers = try experts.map { try makeBuffer(context.device, bytes: $0.blob) }
        let xBuffer = try makeBuffer(context.device, floats: x)
        guard let acts = context.device.makeBuffer(length: slots * f * 4, options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        return Fixture(context: context, kernel: kernel, layout: layout, experts: experts,
                       blobBuffers: blobBuffers, x: x, xBuffer: xBuffer, acts: acts)
    }

    static func activations(_ e: Expert, x: [Float]) -> [Float] {
        (0..<f).map { r in
            var g = 0.0, u = 0.0
            for c in 0..<d {
                g += Double(e.gate[r * d + c]) * Double(x[c])
                u += Double(e.up[r * d + c]) * Double(x[c])
            }
            return Float(g / (1 + exp(-g)) * u)
        }
    }

    static func routed(_ experts: [Expert], acts: [[Float]], weights: [Float]) -> [Float] {
        (0..<d).map { r in
            var y = 0.0
            for (k, e) in experts.enumerated() where weights[k] != 0 {
                var s = 0.0
                for c in 0..<f { s += Double(e.down[r * f + c]) * Double(acts[k][c]) }
                y += Double(weights[k]) * s
            }
            return Float(y)
        }
    }

    @Test(arguments: pairIndices)
    func decodeMatchesReference(pair: Int) throws {
        let (gu, dn) = Self.pairs[pair]
        let fx = try Self.makeFixture(gateUp: gu, down: dn, seed: 0x1A_0001 + UInt64(pair))
        var wRNG = SplitMix64(seed: 0x1A_0101 + UInt64(pair))
        let raw = (0..<Self.slots).map { _ in wRNG.uniform(0.05, 1.0) }
        let weights = raw.map { $0 / raw.reduce(0, +) }
        let weightBuffer = try Self.makeBuffer(fx.context.device, floats: weights)
        let y = try Self.makeBuffer(fx.context.device, floats: [Float](repeating: .nan, count: Self.d))

        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
        fx.kernel.encode(commandBuffer: cb, blob: fx.layout, routedArgBuffer: arg,
                         routedBlobs: fx.blobBuffers, x: fx.xBuffer, acts: fx.acts,
                         routingWeights: weightBuffer, y: y, d: UInt32(Self.d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let actsRef = fx.experts.map { Self.activations($0, x: fx.x) }
        let actsGPU = Self.read(fx.acts, count: Self.slots * Self.f)
        #expect(RelError.compute(actual: actsGPU, reference: actsRef.flatMap { $0 }) < Self.tolerance,
                "phase 1 \(gu.ggmlName)")
        // Phase 2 against the GPU's own activations, so its check is not
        // diluted by phase 1's error.
        let actsUsed = (0..<Self.slots).map { Array(actsGPU[($0 * Self.f)..<(($0 + 1) * Self.f)]) }
        let expected = Self.routed(fx.experts, acts: actsUsed, weights: weights)
        let actual = Self.read(y, count: Self.d)
        #expect(actual.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: actual, reference: expected) < Self.tolerance,
                "phase 2 \(dn.ggmlName)")
    }

    /// The prefill kernels against the reference: 16 tokens, each routed to a
    /// random subset of the tile's 8 experts, accumulated onto a base `y`.
    @Test(arguments: pairIndices)
    func prefillMatchesReference(pair: Int) throws {
        let (gu, dn) = Self.pairs[pair]
        let fx = try Self.makeFixture(gateUp: gu, down: dn, seed: 0x1A_0501 + UInt64(pair))
        let device = fx.context.device
        let T = 16
        var rng = SplitMix64(seed: 0x1A_0601 + UInt64(pair))
        let xs = (0..<(T * Self.d)).map { _ in rng.uniform(-1, 1) }
        let base = (0..<(T * Self.d)).map { _ in rng.uniform(-0.5, 0.5) }
        // Slot-major assignment lists; slot 6 gets no tokens.
        var perSlot: [[(token: Int, weight: Float)]] = Array(repeating: [], count: Self.slots)
        for t in 0..<T {
            for s in 0..<Self.slots where s != 6 && rng.next() % 2 == 0 {
                perSlot[s].append((t, rng.uniform(0.05, 0.5)))
            }
        }
        var start: [UInt32] = [], count: [UInt32] = [], tok: [UInt32] = [], wt: [Float] = []
        for list in perSlot {
            start.append(UInt32(tok.count)); count.append(UInt32(list.count))
            for e in list { tok.append(UInt32(e.token)); wt.append(e.weight) }
        }
        func u32(_ v: [UInt32]) throws -> MTLBuffer {
            try #require(device.makeBuffer(bytes: v, length: max(v.count, 1) * 4, options: .storageModeShared))
        }
        let xBuf = try Self.makeBuffer(device, floats: xs)
        let yBuf = try Self.makeBuffer(device, floats: base)
        let acts = try #require(device.makeBuffer(length: tok.count * Self.f * 4, options: .storageModeShared))
        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
        fx.kernel.encodePrefill(commandBuffer: cb, blob: fx.layout, routedArgBuffer: arg,
                                routedBlobs: fx.blobBuffers, x: xBuf, acts: acts,
                                slotStart: try u32(start), slotCount: try u32(count),
                                assignToken: try u32(tok), assignWeight: try Self.makeBuffer(device, floats: wt),
                                assignmentCount: tok.count, maxSlotCount: count.max()!,
                                y: yBuf, d: UInt32(Self.d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let actsGPU = Self.read(acts, count: tok.count * Self.f)
        var actsRef: [Float] = []
        var expected = base
        var a = 0
        for (s, list) in perSlot.enumerated() {
            for e in list {
                let xt = Array(xs[(e.token * Self.d)..<((e.token + 1) * Self.d)])
                actsRef += Self.activations(fx.experts[s], x: xt)
                let used = Array(actsGPU[(a * Self.f)..<((a + 1) * Self.f)])
                let y = Self.routed([fx.experts[s]], acts: [used], weights: [e.weight])
                for r in 0..<Self.d { expected[e.token * Self.d + r] += y[r] }
                a += 1
            }
        }
        #expect(RelError.compute(actual: actsGPU, reference: actsRef) < Self.tolerance,
                "prefill phase 1 \(gu.ggmlName)")
        let actual = Self.read(yBuf, count: T * Self.d)
        #expect(actual.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: actual, reference: expected) < Self.tolerance,
                "prefill phase 2 \(dn.ggmlName)")
    }

    /// `accumulate` adds to `y`; a zero-weight slot adds exactly nothing even
    /// when its down rows decode to NaN (they are never read).
    @Test func accumulateAndZeroWeightSlot() throws {
        let fx = try Self.makeFixture(gateUp: .iq3xxs, down: .iq3s, seed: 0x1A_0002)
        let dropped = 3
        var poisoned = fx.experts[dropped].blob
        let rowBytes = Qwen4IQExpertType.iq3s.rowBytes(inputs: Self.f)
        for row in 0..<Self.d {
            for blk in 0..<(Self.f / 256) {
                let o = Int(fx.layout.downOffset) + row * rowBytes + blk * Qwen4IQExpertType.iq3s.blockBytes
                poisoned[o] = 0x00; poisoned[o + 1] = 0x7E   // FP16 NaN block scale
            }
        }
        var buffers = fx.blobBuffers
        buffers[dropped] = try Self.makeBuffer(fx.context.device, bytes: poisoned)
        var weights: [Float] = [0.3, 0.1, 0.2, 0, 0.15, 0.05, 0.12, 0.08]
        weights[dropped] = 0
        let weightBuffer = try Self.makeBuffer(fx.context.device, floats: weights)
        var baseRNG = SplitMix64(seed: 0x1A_0202)
        let base = (0..<Self.d).map { _ in baseRNG.uniform(-0.5, 0.5) }
        let y = try Self.makeBuffer(fx.context.device, floats: base)

        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: buffers))
        fx.kernel.encode(commandBuffer: cb, blob: fx.layout, routedArgBuffer: arg, routedBlobs: buffers,
                         x: fx.xBuffer, acts: fx.acts, routingWeights: weightBuffer, y: y,
                         d: UInt32(Self.d), accumulate: true)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let actsGPU = Self.read(fx.acts, count: Self.slots * Self.f)
        let actsUsed = (0..<Self.slots).map { Array(actsGPU[($0 * Self.f)..<(($0 + 1) * Self.f)]) }
        let routed = Self.routed(fx.experts, acts: actsUsed, weights: weights)
        let expected = zip(base, routed).map { $0 + $1 }
        let actual = Self.read(y, count: Self.d)
        #expect(actual.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: actual, reference: expected) < Self.tolerance)
    }

    /// The subset kernel writes only the listed slots' activations.
    @Test func phase1SubsetWritesOnlyListedSlots() throws {
        let fx = try Self.makeFixture(gateUp: .iq2s, down: .iq2s, seed: 0x1A_0003)
        let sentinel: Float = -12345
        let ptr = fx.acts.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<(Self.slots * Self.f) { ptr[i] = sentinel }
        let active: [UInt32] = [5, 1, 6]
        let activeBuffer = try #require(fx.context.device.makeBuffer(
            bytes: active, length: active.count * 4, options: .storageModeShared))

        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
        fx.kernel.encodePhase1Subset(commandBuffer: cb, type: .iq2s, routedArgBuffer: arg,
                                     routedBlobs: fx.blobBuffers, offsets: Qwen4MoEIQOffsets(fx.layout),
                                     x: fx.xBuffer, acts: fx.acts,
                                     activeSlots: activeBuffer, activeSlotIndices: active,
                                     d: UInt32(Self.d), f: UInt32(Self.f))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let acts = Self.read(fx.acts, count: Self.slots * Self.f)
        for slot in 0..<Self.slots {
            let row = Array(acts[(slot * Self.f)..<((slot + 1) * Self.f)])
            if active.contains(UInt32(slot)) {
                let ref = Self.activations(fx.experts[slot], x: fx.x)
                #expect(RelError.compute(actual: row, reference: ref) < Self.tolerance)
            } else {
                #expect(row.allSatisfy { $0 == sentinel })
            }
        }
    }

    /// The same inputs give bit-identical output twice (fixed reduction order).
    @Test func deterministic() throws {
        let fx = try Self.makeFixture(gateUp: .iq1m, down: .iq2xxs, seed: 0x1A_0004)
        let weights = [Float](repeating: 0.125, count: Self.slots)
        let weightBuffer = try Self.makeBuffer(fx.context.device, floats: weights)
        var outputs: [[Float]] = []
        for _ in 0..<2 {
            let y = try Self.makeBuffer(fx.context.device, floats: [Float](repeating: 0, count: Self.d))
            let cb = try #require(fx.context.queue.makeCommandBuffer())
            let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
            fx.kernel.encode(commandBuffer: cb, blob: fx.layout, routedArgBuffer: arg,
                             routedBlobs: fx.blobBuffers, x: fx.xBuffer, acts: fx.acts,
                             routingWeights: weightBuffer, y: y, d: UInt32(Self.d))
            cb.commit()
            cb.waitUntilCompleted()
            outputs.append(Self.read(y, count: Self.d))
        }
        #expect(outputs[0].map(\.bitPattern) == outputs[1].map(\.bitPattern))
    }

    static func makeBuffer(_ device: MTLDevice, bytes: [UInt8]) throws -> MTLBuffer {
        guard let b = device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        return b
    }

    static func makeBuffer(_ device: MTLDevice, floats: [Float]) throws -> MTLBuffer {
        guard let b = device.makeBuffer(bytes: floats, length: floats.count * 4, options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        return b
    }

    static func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count))
    }
}
