import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// MLX 5-bit packing and the Qwen4 expert-blob layout, CPU only.
@Suite struct Qwen4Int5PackingTests {
    @Test func blobLayoutMatchesSpec() {
        let o = Qwen4ExpertLayout.offsets()
        #expect(o.gateWOff == 0)
        #expect(o.gateSOff == 524_288)
        #expect(o.gateBOff == 557_056)
        #expect(o.upWOff == 589_824)
        #expect(o.upSOff == 1_114_112)
        #expect(o.upBOff == 1_146_880)
        #expect(o.downWOff == 1_179_648)
        #expect(o.downSOff == 1_835_008)
        #expect(o.downBOff == 1_867_776)
        #expect(Qwen4ExpertLayout.stride() == 1_900_544)
    }

    @Test func packUnpackRoundTrips() {
        var rng = SplitMix64(seed: 0x5B17_0001)
        let codes = (0..<4096).map { _ in UInt8(truncatingIfNeeded: rng.next() & 31) }
        let packed = Qwen4Int5.pack(codes)
        #expect(packed.count == 4096 * 5 / 8)
        #expect(Qwen4Int5.unpack(packed, count: codes.count) == codes)
        // And every byte pattern survives unpack then pack.
        let bytes = (0..<640).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        #expect(Qwen4Int5.pack(Qwen4Int5.unpack(bytes, count: 1024)) == bytes)
    }

    @Test func bitPositionsAreLittleEndianStream() {
        // Value 1 = 31 occupies bits 5..9: byte 0 bits 5-7, byte 1 bits 0-1.
        #expect(Qwen4Int5.pack([0, 31, 0, 0, 0, 0, 0, 0]) == [0xE0, 0x03, 0, 0, 0])
        // Value 7 = 31 occupies bits 35..39: byte 4 bits 3-7.
        #expect(Qwen4Int5.pack([0, 0, 0, 0, 0, 0, 0, 31]) == [0, 0, 0, 0, 0xF8])
        #expect(Qwen4Int5.pack([1, 2, 3, 4, 5, 6, 7, 8]) == [0x41, 0x0C, 0x52, 0xCC, 0x41])
    }

    /// Decodes with the byte masks of MLX's `qdot` for bits == 5
    /// (`quantized.h`), independent of `Qwen4Int5.unpack`.
    @Test func matchesMLXQdotMasks() {
        var rng = SplitMix64(seed: 0x5B17_0002)
        for _ in 0..<256 {
            let w = (0..<5).map { _ in UInt32(truncatingIfNeeded: rng.next() & 0xFF) }
            let mlx: [UInt32] = [
                w[0] & 0x1F,
                ((w[0] & 0xE0) >> 5) | ((w[1] & 0x3) << 3),
                (w[1] & 0x7C) >> 2,
                ((w[1] & 0x80) >> 7) | ((w[2] & 0xF) << 1),
                ((w[2] & 0xF0) >> 4) | ((w[3] & 0x1) << 4),
                (w[3] & 0x3E) >> 1,
                ((w[3] & 0xC0) >> 6) | ((w[4] & 0x7) << 2),
                (w[4] & 0xF8) >> 3,
            ]
            let ours = Qwen4Int5.unpack(w.map { UInt8($0) }, count: 8).map { UInt32($0) }
            #expect(ours == mlx)
        }
    }

    @Test func quantizeDequantizeWithinHalfStep() {
        var rng = SplitMix64(seed: 0x5B17_0003)
        let row = (0..<512).map { _ in rng.uniform(-0.1, 0.1) }
        let q = Qwen4Int5.quantize(row)
        #expect(q.packed.count == 320)
        let back = Qwen4Int5.dequantize(q, n: row.count)
        for g in 0..<(row.count / 64) {
            let s = Quantization.bf16ToFloat(q.scales[g])
            for k in 0..<64 {
                let i = g * 64 + k
                // Half a step, plus the BF16 rounding of scale and bias.
                // Split up: Xcode 26.3 times out type-checking it as one line.
                let error: Float = abs(back[i] - row[i])
                let bound: Float = 0.5 * s + 1e-3 * abs(row[i]) + 1e-4
                #expect(error <= bound)
            }
        }
    }
}

/// `qwen4_moe_phase1_gate_up_silu`, `..._subset` and
/// `qwen4_moe_phase2_down5_reduce_k8` against `Qwen4MoERef` at the real shape.
@Suite(.serialized) struct Qwen4RoutedExpertsTests {
    static let d = Qwen4ExpertLayout.hidden
    static let f = Qwen4ExpertLayout.intermediate
    static let slots = 8
    /// Everything is FP32 on the GPU (BF16 only in the stored scales/biases,
    /// which the reference reads identically), so the error is FP32 reduction
    /// order over 2048 then 512 terms plus fast-math `exp` in silu: measured
    /// worst ~5e-7 relative on the M1, so `identity` (1e-5) leaves ~20x headroom.
    static let tolerance = Tolerance.identity

    struct Fixture {
        let context: MetalContext
        let kernel: Qwen4RoutedExperts
        let blobs: [[UInt8]]
        let blobBuffers: [MTLBuffer]
        let x: [Float]
        let xBuffer: MTLBuffer
        let acts: MTLBuffer
    }

    static func makeFixture(seed: UInt64) throws -> Fixture {
        let tree = SeedTree(seed)
        var blobRNG = tree.key("blobs")
        let blobs = (0..<slots).map { _ in
            Qwen4MoERef.randomExpertBlob(rng: &blobRNG, d: d, f: f)
        }
        var xRNG = tree.key("x")
        let x = (0..<d).map { _ in xRNG.uniform(-1, 1) }
        let context = try MetalContext()
        let kernel = try Qwen4RoutedExperts(context: context)
        let blobBuffers = try blobs.map { try makeBuffer(context.device, bytes: $0) }
        let xBuffer = try makeBuffer(context.device, floats: x)
        guard let acts = context.device.makeBuffer(length: slots * f * 4,
                                                   options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        return Fixture(context: context, kernel: kernel, blobs: blobs,
                       blobBuffers: blobBuffers, x: x, xBuffer: xBuffer, acts: acts)
    }

    @Test func decodeMatchesReference() throws {
        let fx = try Self.makeFixture(seed: 0x9_E4_0001)
        var wRNG = SplitMix64(seed: 0x9_E4_0101)
        let raw = (0..<Self.slots).map { _ in wRNG.uniform(0.05, 1.0) }
        let weights = raw.map { $0 / raw.reduce(0, +) }
        let weightBuffer = try Self.makeBuffer(fx.context.device, floats: weights)
        let y = try Self.makeBuffer(fx.context.device,
                                    floats: [Float](repeating: .nan, count: Self.d))

        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
        fx.kernel.encode(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: fx.blobBuffers,
                         x: fx.xBuffer, acts: fx.acts, routingWeights: weightBuffer, y: y)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let actsGPU = Self.read(fx.acts, count: Self.slots * Self.f)
        let actsRef = fx.blobs.flatMap {
            Qwen4MoERef.expertActivations(blob: $0, x: fx.x, d: Self.d, f: Self.f)
        }
        #expect(RelError.compute(actual: actsGPU, reference: actsRef) < Self.tolerance)

        let expected = Qwen4MoERef.routed(blobs: fx.blobs, weights: weights, x: fx.x,
                                          d: Self.d, f: Self.f)
        let actual = Self.read(y, count: Self.d)
        #expect(actual.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: actual, reference: expected) < Self.tolerance)
    }

    /// `accumulate` adds to `y`; a zero-weight slot adds exactly nothing even
    /// when its blob decodes to NaN (its down rows are never read).
    @Test func accumulateAndZeroWeightSlot() throws {
        let fx = try Self.makeFixture(seed: 0x9_E4_0002)
        let dropped = 3
        var poisoned = fx.blobs[dropped]
        let o = Qwen4ExpertLayout.offsets()
        for i in stride(from: Int(o.downSOff), to: Int(o.downBOff), by: 2) {
            poisoned[i] = 0xFF; poisoned[i + 1] = 0x7F   // BF16 NaN scales
        }
        var buffers = fx.blobBuffers
        buffers[dropped] = try Self.makeBuffer(fx.context.device, bytes: poisoned)

        var weights: [Float] = [0.3, 0.1, 0.2, 0, 0.15, 0.05, 0.12, 0.08]
        weights[dropped] = 0
        let weightBuffer = try Self.makeBuffer(fx.context.device, floats: weights)
        var baseRNG = SplitMix64(seed: 0x9_E4_0202)
        let base = (0..<Self.d).map { _ in baseRNG.uniform(-0.5, 0.5) }
        let y = try Self.makeBuffer(fx.context.device, floats: base)

        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: buffers))
        fx.kernel.encode(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: buffers,
                         x: fx.xBuffer, acts: fx.acts, routingWeights: weightBuffer, y: y,
                         accumulate: true)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let routed = Qwen4MoERef.routed(blobs: fx.blobs, weights: weights, x: fx.x,
                                        d: Self.d, f: Self.f)
        let expected = zip(base, routed).map { $0 + $1 }
        let actual = Self.read(y, count: Self.d)
        #expect(actual.allSatisfy { $0.isFinite })
        #expect(RelError.compute(actual: actual, reference: expected) < Self.tolerance)
    }

    /// The subset kernel writes only the listed slots' activations.
    @Test func phase1SubsetWritesOnlyListedSlots() throws {
        let fx = try Self.makeFixture(seed: 0x9_E4_0003)
        let sentinel: Float = -12345
        let ptr = fx.acts.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<(Self.slots * Self.f) { ptr[i] = sentinel }
        let active: [UInt32] = [5, 1, 6]
        let activeBuffer = try #require(fx.context.device.makeBuffer(
            bytes: active, length: active.count * 4, options: .storageModeShared))

        let cb = try #require(fx.context.queue.makeCommandBuffer())
        let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
        fx.kernel.encodePhase1Subset(commandBuffer: cb, routedArgBuffer: arg,
                                     routedBlobs: fx.blobBuffers,
                                     offsets: Qwen4ExpertLayout.offsets(),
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
                let ref = Qwen4MoERef.expertActivations(blob: fx.blobs[slot], x: fx.x,
                                                        d: Self.d, f: Self.f)
                #expect(RelError.compute(actual: row, reference: ref) < Self.tolerance)
            } else {
                #expect(row.allSatisfy { $0 == sentinel })
            }
        }
    }

    /// The same inputs give bit-identical output twice (fixed reduction order).
    @Test func deterministic() throws {
        let fx = try Self.makeFixture(seed: 0x9_E4_0004)
        let weights = [Float](repeating: 0.125, count: Self.slots)
        let weightBuffer = try Self.makeBuffer(fx.context.device, floats: weights)
        var outputs: [[Float]] = []
        for _ in 0..<2 {
            let y = try Self.makeBuffer(fx.context.device,
                                        floats: [Float](repeating: 0, count: Self.d))
            let cb = try #require(fx.context.queue.makeCommandBuffer())
            let arg = try #require(fx.kernel.makeRoutedArgumentBuffer(routedBlobs: fx.blobBuffers))
            fx.kernel.encode(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: fx.blobBuffers,
                             x: fx.xBuffer, acts: fx.acts, routingWeights: weightBuffer, y: y)
            cb.commit()
            cb.waitUntilCompleted()
            outputs.append(Self.read(y, count: Self.d))
        }
        #expect(outputs[0].map(\.bitPattern) == outputs[1].map(\.bitPattern))
    }

    /// Fixture rows built by quantizing floats (rather than random codes)
    /// decode through the kernel to the dequantized-float FFN, checking that
    /// `makeExpertBlob` and the kernels agree on the packing.
    @Test func quantizedFloatFixtureMatchesFloatFFN() throws {
        let d = 512, f = 512
        let tree = SeedTree(0x9_E4_0005)
        var wRNG = tree.key("w")
        var blobs: [[UInt8]] = []
        var floatFFNs: [([[Float]], [[Float]], [[Float]])] = []
        for _ in 0..<Self.slots {
            let gate = (0..<f).map { _ in (0..<d).map { _ in wRNG.uniform(-0.05, 0.05) } }
            let up = (0..<f).map { _ in (0..<d).map { _ in wRNG.uniform(-0.05, 0.05) } }
            let down = (0..<d).map { _ in (0..<f).map { _ in wRNG.uniform(-0.05, 0.05) } }
            let gq = gate.map(Quantization.quantizeInt4Affine)
            let uq = up.map(Quantization.quantizeInt4Affine)
            let dq = down.map(Qwen4Int5.quantize)
            blobs.append(Qwen4MoERef.makeExpertBlob(gate: gq, up: uq, down: dq, d: d, f: f))
            floatFFNs.append((gq.map { Quantization.dequantizeInt4Affine($0, n: d) },
                              uq.map { Quantization.dequantizeInt4Affine($0, n: d) },
                              dq.map { Qwen4Int5.dequantize($0, n: f) }))
        }
        var xRNG = tree.key("x")
        let x = (0..<d).map { _ in xRNG.uniform(-1, 1) }
        let weights: [Float] = [0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.04]

        // Plain float FFN over the dequantized matrices.
        var expected = [Double](repeating: 0, count: d)
        for (k, (gate, up, down)) in floatFFNs.enumerated() {
            let act: [Double] = (0..<f).map { r in
                let g = zip(gate[r], x).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
                let u = zip(up[r], x).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
                return Double(Qwen4MoERef.silu(Float(g))) * u
            }
            for i in 0..<d {
                let v = zip(down[i], act).reduce(0.0) { $0 + Double($1.0) * $1.1 }
                expected[i] += Double(weights[k]) * v
            }
        }

        let context = try MetalContext()
        let kernel = try Qwen4RoutedExperts(context: context)
        let buffers = try blobs.map { try Self.makeBuffer(context.device, bytes: $0) }
        let xBuffer = try Self.makeBuffer(context.device, floats: x)
        let weightBuffer = try Self.makeBuffer(context.device, floats: weights)
        let acts = try #require(context.device.makeBuffer(length: Self.slots * f * 4,
                                                          options: .storageModeShared))
        let y = try Self.makeBuffer(context.device, floats: [Float](repeating: 0, count: d))
        let cb = try #require(context.queue.makeCommandBuffer())
        let arg = try #require(kernel.makeRoutedArgumentBuffer(routedBlobs: buffers))
        kernel.encode(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: buffers,
                      offsets: Qwen4ExpertLayout.offsets(d: d, f: f),
                      x: xBuffer, acts: acts, routingWeights: weightBuffer, y: y,
                      d: UInt32(d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let actual = Self.read(y, count: d)
        #expect(RelError.compute(actual: actual, reference: expected.map { Float($0) })
                < Self.tolerance)
    }

    // MARK: Helpers

    static func makeBuffer(_ device: MTLDevice, bytes: [UInt8]) throws -> MTLBuffer {
        guard let b = device.makeBuffer(bytes: bytes, length: bytes.count,
                                        options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        return b
    }

    static func makeBuffer(_ device: MTLDevice, floats: [Float]) throws -> MTLBuffer {
        guard let b = device.makeBuffer(bytes: floats, length: floats.count * 4,
                                        options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        return b
    }

    static func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self),
                                  count: count))
    }
}
