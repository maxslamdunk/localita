import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// `qwen4_moe_prefill_phase1_gate_up_silu` and `qwen4_moe_prefill_phase2_down5`
/// against `Qwen4MoERef`: one tile of 8 experts over T tokens grouped by expert.
@Suite(.serialized) struct Qwen4RoutedExpertsPrefillTests {
    static let d = 1024          // two 512-input steps; the kernel's register loop
    static let f = 512
    static let tokens = 100
    static let tolerance = Qwen4RoutedExpertsTests.tolerance

    @Test func tileMatchesReference() throws {
        let tree = SeedTree(0x9_E4_1001)
        var blobRNG = tree.key("blobs")
        var blobs = (0..<8).map { _ in
            Qwen4MoERef.randomExpertBlob(rng: &blobRNG, d: Self.d, f: Self.f)
        }
        // Slot 3 is empty: poison its blob, which must never be read.
        blobs[3] = [UInt8](repeating: 0xFF, count: blobs[3].count)

        // Token lists per slot. Slot 2 has more than one 64-token batch.
        let sizes = [12, 5, 70, 0, 1, 9, 17, 11]
        var listRNG = tree.key("lists")
        var lists: [[Int]] = []
        for size in sizes {
            var pool = Array(0..<Self.tokens)
            for i in stride(from: pool.count - 1, to: 0, by: -1) {
                pool.swapAt(i, Int(listRNG.next() % UInt64(i + 1)))
            }
            lists.append(Array(pool.prefix(size)))
        }
        var starts: [UInt32] = []
        var tokens: [UInt32] = []
        var weights: [Float] = []
        for list in lists {
            starts.append(UInt32(tokens.count))
            for t in list {
                tokens.append(UInt32(t))
                weights.append(listRNG.uniform(0.02, 0.4))
            }
        }
        let counts = sizes.map { UInt32($0) }

        var xRNG = tree.key("x")
        let x = (0..<(Self.tokens * Self.d)).map { _ in xRNG.uniform(-1, 1) }
        let base = (0..<(Self.tokens * Self.d)).map { _ in xRNG.uniform(-0.5, 0.5) }

        // Reference.
        var expected = base.map { Double($0) }
        for (slot, list) in lists.enumerated() where !list.isEmpty {
            let expert = Qwen4MoERef.DequantizedExpert(blob: blobs[slot], d: Self.d, f: Self.f)
            for (i, t) in list.enumerated() {
                let w = Double(weights[Int(starts[slot]) + i])
                let out = expert.ffn(Array(x[(t * Self.d)..<((t + 1) * Self.d)]))
                for c in 0..<Self.d { expected[t * Self.d + c] += w * Double(out[c]) }
            }
        }

        // GPU.
        let context = try MetalContext()
        let kernel = try Qwen4RoutedExperts(context: context)
        let device = context.device
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try #require(device.makeBuffer(bytes: values,
                                           length: max(1, values.count) * MemoryLayout<T>.stride,
                                           options: .storageModeShared))
        }
        let blobBuffers = try blobs.map { try buffer($0) }
        let arg = try #require(kernel.makeRoutedArgumentBuffer(routedBlobs: blobBuffers))
        let xBuffer = try buffer(x)
        let yBuffer = try buffer(base)
        let acts = try #require(device.makeBuffer(length: tokens.count * Self.f * 4,
                                                  options: .storageModeShared))
        let cb = try #require(context.queue.makeCommandBuffer())
        kernel.encodePrefill(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: blobBuffers,
                             offsets: Qwen4ExpertLayout.offsets(d: Self.d, f: Self.f),
                             x: xBuffer, acts: acts,
                             slotStart: try buffer(starts), slotCount: try buffer(counts),
                             assignToken: try buffer(tokens), assignWeight: try buffer(weights),
                             assignmentCount: tokens.count,
                             maxSlotCount: counts.max()!,
                             y: yBuffer, d: UInt32(Self.d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let actual = Array(UnsafeBufferPointer(
            start: yBuffer.contents().assumingMemoryBound(to: Float.self), count: base.count))
        #expect(actual.allSatisfy { $0.isFinite })
        // Tokens no slot chose are untouched, bit for bit.
        let chosen = Set(lists.flatMap { $0 })
        for t in 0..<Self.tokens where !chosen.contains(t) {
            #expect(actual[(t * Self.d)..<((t + 1) * Self.d)].map(\.bitPattern)
                    == base[(t * Self.d)..<((t + 1) * Self.d)].map(\.bitPattern))
        }
        #expect(RelError.compute(actual: actual, reference: expected.map { Float($0) })
                < Self.tolerance)
    }
}
