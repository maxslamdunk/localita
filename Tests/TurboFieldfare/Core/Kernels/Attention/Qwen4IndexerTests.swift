import Testing
import Foundation
import Metal
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

fileprivate func f32Buffer(_ device: MTLDevice, _ values: [Float]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 16),
                                               options: .storageModeShared)! }
}
fileprivate func zeroBuffer(_ device: MTLDevice, bytes: Int) -> MTLBuffer {
    let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared)!
    memset(b.contents(), 0, b.length)
    return b
}
fileprivate func readF32(_ b: MTLBuffer, _ count: Int, from: Int = 0) -> [Float] {
    Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self) + from, count: count))
}
fileprivate func readU32(_ b: MTLBuffer, _ count: Int, from: Int = 0) -> [UInt32] {
    Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt32.self) + from, count: count))
}
/// F32 norm weights (format 2.0) holding BF16-representable values, which
/// the reference reads as the same floats.
fileprivate func normBuffer(_ device: MTLDevice, _ bits: [UInt16]) -> MTLBuffer {
    f32Buffer(device, bits.map(Quantization.bf16ToFloat))
}
fileprivate func halfRounded(_ values: [Float]) -> [Float] { values.map { Float(Float16($0)) } }

/// Qwen4's sparse attention selection and the sparse attention loops against
/// `Qwen4IndexerRef`.
@Suite(.serialized) struct Qwen4IndexerTests {
    typealias Ref = Qwen4IndexerRef
    static let hd = 128, heads = 4, qkWidth = 640, kvWidth = 512, qWidth = 4096, budget = 512

    struct Norms {
        var qBits: [UInt16], kBits: [UInt16]
        var q: [Float] { qBits.map(Quantization.bf16ToFloat) }
        var k: [Float] { kBits.map(Quantization.bf16ToFloat) }
    }

    static func norms(_ label: String) -> Norms {
        var rng = SeedTree(0x9D5A).key(label)
        return Norms(qBits: (0..<hd).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) },
                     kBits: (0..<hd).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) })
    }

    static func randomHalves(_ count: Int, _ label: String, range: Float = 2) -> [Float] {
        var rng = SeedTree(0x9D5B).key(label)
        return halfRounded((0..<count).map { _ in rng.uniform(-range, range) })
    }

    // MARK: Prep and blocks

    /// Query heads (normed, roped) and raw keys, at small and large positions.
    @Test(arguments: [(0, 5), (6_141, 3)])
    func prepMatchesReference(start: Int, tokens: Int) throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let n = Self.norms("prep")
        let qk = Self.randomHalves(tokens * Self.qkWidth, "prep-\(start)")
        let qOut = zeroBuffer(ctx.device, bytes: tokens * Self.heads * Self.hd * 4)
        let rawK = Fp16Buffer.make(ctx.device, count: (start + tokens) * Self.hd)!
        let cb = ctx.queue.makeCommandBuffer()!
        idx.encodePrep(commandBuffer: cb, qk: Fp16Buffer.make(ctx.device, values: qk)!,
                       qNorm: normBuffer(ctx.device, n.qBits), qOut: qOut, rawK: rawK,
                       tokenCount: tokens, startPosition: start)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        var refQ = [Float](), refRaw = [Float]()
        for t in 0..<tokens {
            let row = Array(qk[(t * Self.qkWidth)..<((t + 1) * Self.qkWidth)])
            refQ += Ref.queries(qk: row, qNorm: n.q, position: start + t)
            refRaw += Ref.rawKey(qk: row)
        }
        #expect(RelError.compute(actual: readF32(qOut, tokens * Self.heads * Self.hd), reference: refQ)
                < Tolerance.fp16Reduction)
        let raw = Array(Fp16Buffer.read(rawK, count: (start + tokens) * Self.hd)[(start * Self.hd)...])
        #expect(raw == refRaw)
    }

    /// Only the blocks completed by this call are summarised, each from its
    /// own four raw keys.
    @Test(arguments: [(0, 9), (13, 6), (2_046, 1), (2_047, 1)])
    func blocksMatchReference(start: Int, tokens: Int) throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let n = Self.norms("blocks")
        let total = start + tokens
        let raw = Self.randomHalves(total * Self.hd, "blocks-raw-\(start)")
        let blockK = zeroBuffer(ctx.device, bytes: (total / 4 + 1) * Self.hd * 4)
        let cb = ctx.queue.makeCommandBuffer()!
        idx.encodeBlocks(commandBuffer: cb, rawK: Fp16Buffer.make(ctx.device, values: raw)!,
                         kNorm: normBuffer(ctx.device, n.kBits), blockK: blockK,
                         tokenCount: tokens, startPosition: start)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let first = start / 4, end = total / 4
        let got = readF32(blockK, (total / 4 + 1) * Self.hd)
        for b in 0..<(total / 4 + 1) {
            let row = Array(got[(b * Self.hd)..<((b + 1) * Self.hd)])
            if b >= first && b < end {
                let ref = Ref.blockKey(rawKeys: raw, block: b, kNorm: n.k)
                #expect(RelError.compute(actual: row, reference: ref) < Tolerance.fp16Reduction)
            } else {
                #expect(row.allSatisfy { $0 == 0 }, "block \(b) written outside [\(first), \(end))")
            }
        }
    }

    /// A chunk around the switch to sparse: positions 2,044 ..< 2,054 see 511
    /// to 513 complete blocks. Scores match the reference on sparse rows; the
    /// selection is exactly the reference's top 512 of the GPU's own scores;
    /// dense rows are marked.
    @Test func scoresAndSelectAroundTheSwitch() throws {
        try runScoresAndSelect(start: 2_044, tokens: 10, label: "switch", tiesAndZeros: false)
    }

    /// Many exact ties and zero scores at the cut-off: duplicated block keys
    /// and keys that score 0 for every head.
    @Test func selectBreaksTiesTowardLowerIndex() throws {
        try runScoresAndSelect(start: 3_000, tokens: 2, label: "ties", tiesAndZeros: true)
    }

    /// An 8K-token context: 2,048 blocks.
    @Test func scoresAndSelectAt8K() throws {
        try runScoresAndSelect(start: 8_190, tokens: 2, label: "8k", tiesAndZeros: false)
    }

    /// The app's larger contexts (since 2026-12-20): the last positions of
    /// 16K and 32K, 4,096 and 8,192 blocks, one select threadgroup each.
    @Test(arguments: [16_382, 32_766])
    func scoresAndSelectAtLongContext(start: Int) throws {
        try runScoresAndSelect(start: start, tokens: 2, label: "long-\(start)", tiesAndZeros: false)
    }

    func runScoresAndSelect(start: Int, tokens: Int, label: String, tiesAndZeros: Bool) throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let maxBlocks = Qwen4Indexer.completeBlocks(position: start + tokens - 1)
        var rng = SeedTree(0x9D5C).key(label)
        let q = (0..<(tokens * Self.heads * Self.hd)).map { _ in rng.uniform(-1, 1) }
        var keys = (0..<(maxBlocks * Self.hd)).map { _ in rng.uniform(-1, 1) }
        if tiesAndZeros {
            // Blocks 0..<300 score 0 (zero keys); blocks 300..<700 repeat
            // block 300's key, so they tie exactly.
            for b in 0..<300 { for i in 0..<Self.hd { keys[b * Self.hd + i] = 0 } }
            for b in 301..<700 { for i in 0..<Self.hd { keys[b * Self.hd + i] = keys[300 * Self.hd + i] } }
        }
        let stride = maxBlocks
        let scores = zeroBuffer(ctx.device, bytes: tokens * stride * 4)
        let sel = zeroBuffer(ctx.device, bytes: tokens * Self.budget * 4)
        let selCount = zeroBuffer(ctx.device, bytes: tokens * 4)
        let cb = ctx.queue.makeCommandBuffer()!
        idx.encodeScores(commandBuffer: cb, q: f32Buffer(ctx.device, q), blockK: f32Buffer(ctx.device, keys),
                         scores: scores, scoreRowStride: stride, tokenCount: tokens, startPosition: start)
        idx.encodeSelect(commandBuffer: cb, scores: scores, scoreRowStride: stride, sel: sel, selCount: selCount,
                         tokenCount: tokens, startPosition: start)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let counts = readU32(selCount, tokens)
        for t in 0..<tokens {
            let p = start + t
            let c = Qwen4Indexer.completeBlocks(position: p)
            guard Qwen4Indexer.isSparse(position: p) else {
                #expect(counts[t] == Qwen4Indexer.denseMarker, "row \(t) at \(p) should be dense")
                continue
            }
            #expect(counts[t] == UInt32(Self.budget))
            let qRow = Array(q[(t * Self.heads * Self.hd)..<((t + 1) * Self.heads * Self.hd)])
            let refScores = Ref.scores(queries: qRow, blockKeys: Array(keys[0..<(c * Self.hd)])).map(Float.init)
            let gpuScores = readF32(scores, c, from: t * stride)
            #expect(RelError.compute(actual: gpuScores, reference: refScores) < Tolerance.fp16Reduction)
            let expected = Ref.select(scores: gpuScores)!.map(UInt32.init)
            let got = readU32(sel, Self.budget, from: t * Self.budget)
            #expect(got == expected, "row \(t): selection differs from the reference top-512 of the same scores")
            if tiesAndZeros {
                // All 400 tied blocks outrank the zeros only if fewer than 512
                // random blocks beat them; either way the picks are ascending
                // and unique.
                #expect(Set(got).count == Self.budget && got == got.sorted())
            }
        }
    }

    // MARK: Attention

    struct Sequence {
        var q: [Float]        // [T, 16, 256], FP16-rounded
        var k: [Float]        // [L, 2, 256]
        var v: [Float]
    }

    static func sequence(positions: Int, queries: Int, label: String) -> Sequence {
        Sequence(q: randomHalves(queries * qWidth, "\(label)-q", range: 1),
                 k: randomHalves(positions * kvWidth, "\(label)-k", range: 1),
                 v: randomHalves(positions * kvWidth, "\(label)-v", range: 1.5))
    }

    /// Selection for rows `start ..< start + T` from random block scores,
    /// built on the CPU; dense rows get the marker.
    static func cpuSelection(start: Int, tokens: Int, label: String) -> (sel: [UInt32], counts: [UInt32]) {
        var rng = SeedTree(0x9D5D).key(label)
        var sel = [UInt32](repeating: 0, count: tokens * budget)
        var counts = [UInt32](repeating: Qwen4Indexer.denseMarker, count: tokens)
        for t in 0..<tokens {
            let p = start + t
            guard Qwen4Indexer.isSparse(position: p) else { continue }
            let c = Qwen4Indexer.completeBlocks(position: p)
            let scores = (0..<c).map { _ in rng.uniform(0, 1) }
            let picked = Ref.select(scores: scores)!
            for (i, b) in picked.enumerated() { sel[t * budget + i] = UInt32(b) }
            counts[t] = UInt32(budget)
        }
        return (sel, counts)
    }

    /// The sparse prefill loop on a chunk straddling the switch: sparse rows
    /// match reference attention over their selected keys, and dense rows are
    /// bitwise the existing causal prefill kernel's output.
    @Test func sparsePrefillMatchesReferenceAndDenseRowsAreUnchanged() throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let prefillCore = try PrefillAttention(context: ctx)
        let start = 2_046, tokens = 8, positions = start + tokens
        let seq = Self.sequence(positions: positions, queries: tokens, label: "sparse-prefill")
        let (selHost, countsHost) = Self.cpuSelection(start: start, tokens: tokens, label: "sparse-prefill")
        let qBuf = Fp16Buffer.make(ctx.device, values: seq.q)!
        let kBuf = Fp16Buffer.make(ctx.device, values: seq.k)!
        let vBuf = Fp16Buffer.make(ctx.device, values: seq.v)!
        let sparseOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
        let denseOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
        let sel = selHost.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let counts = countsHost.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }

        let cb = ctx.queue.makeCommandBuffer()!
        idx.encodeSparsePrefillAttention(commandBuffer: cb, q: qBuf, kCache: kBuf, vCache: vBuf, out: sparseOut,
                                         sel: sel, selCount: counts, tokenCount: tokens, startPosition: start)
        let params = PrefillAttentionParams(
            startPosition: UInt32(start), queryCount: UInt32(tokens), headDim: 256, numQHeads: 16, numKVHeads: 2,
            kvValidCount: UInt32(positions), slidingWindow: 0, kvTokenStrideElements: 512,
            qTokenStrideElements: 4096, oTokenStrideElements: 4096, scale: 1.0 / 16.0)
        prefillCore.encodeCausal(commandBuffer: cb, q: qBuf, k: kBuf, v: vBuf, out: denseOut,
                                 params: params, layerKind: .full, path: .causalTiled)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let sparse = Fp16Buffer.readHalf(sparseOut, count: tokens * Self.qWidth)
        let dense = Fp16Buffer.readHalf(denseOut, count: tokens * Self.qWidth)
        var sparseRows = 0
        for t in 0..<tokens {
            let p = start + t
            let rowRange = (t * Self.qWidth)..<((t + 1) * Self.qWidth)
            if !Qwen4Indexer.isSparse(position: p) {
                #expect(Array(sparse[rowRange]) == Array(dense[rowRange]), "dense row \(t) differs from the causal kernel")
                continue
            }
            sparseRows += 1
            let picked = (0..<Self.budget).map { Int(selHost[t * Self.budget + $0]) }
            let keys = Ref.visibleKeys(position: p, selected: picked)
            #expect(keys.count == Qwen4Indexer.sparseKeyCount(position: p))
            let ref = Ref.attend(q: Array(seq.q[rowRange]), kCache: seq.k, vCache: seq.v, keys: keys)
            #expect(RelError.compute(actual: sparse[rowRange].map(Float.init), reference: ref)
                    < Tolerance.fp16ChainedReduction)
            // The selection matters: dense attention over all keys differs.
            #expect(Array(sparse[rowRange]) != Array(dense[rowRange]))
        }
        #expect(sparseRows == 3)  // positions 2,051 ... 2,053
    }

    /// Decode past the switch: gathered rows plus the split-KV decode kernel
    /// match reference attention over the selected keys, at both tail
    /// lengths 0 and 3.
    @Test(arguments: [2_051, 2_054])
    func gatherThenDecodeMatchesReference(position: Int) throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let core = try Attention(context: ctx)
        let positions = position + 1
        let seq = Self.sequence(positions: positions, queries: 1, label: "gather-\(position)")
        let (selHost, _) = Self.cpuSelection(start: position, tokens: 1, label: "gather-\(position)")
        let count = Qwen4Indexer.sparseKeyCount(position: position)
        let gK = Fp16Buffer.make(ctx.device, count: Qwen4Indexer.maxSparseKeys * Self.kvWidth)!
        let gV = Fp16Buffer.make(ctx.device, count: Qwen4Indexer.maxSparseKeys * Self.kvWidth)!
        let out = Fp16Buffer.make(ctx.device, count: Self.qWidth)!
        let sel = selHost.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let cb = ctx.queue.makeCommandBuffer()!
        let gathered = idx.encodeGatherKV(commandBuffer: cb, kCache: Fp16Buffer.make(ctx.device, values: seq.k)!,
                                          vCache: Fp16Buffer.make(ctx.device, values: seq.v)!,
                                          gK: gK, gV: gV, sel: sel, position: position)
        core.encodeFull(commandBuffer: cb, q: Fp16Buffer.make(ctx.device, values: seq.q)!, k: gK, v: gV, out: out,
                        headDim: 256, numQHeads: 16, numKVHeads: 2, seqLen: UInt32(gathered),
                        scale: 1.0 / 16.0, useGroupedVector: false)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        #expect(gathered == count)

        let keys = Ref.visibleKeys(position: position, selected: (0..<Self.budget).map { Int(selHost[$0]) })
        let gotK = Fp16Buffer.read(gK, count: count * Self.kvWidth)
        let refK = keys.flatMap { seq.k[($0 * Self.kvWidth)..<(($0 + 1) * Self.kvWidth)] }
        #expect(gotK == refK)
        let ref = Ref.attend(q: seq.q, kCache: seq.k, vCache: seq.v, keys: keys)
        #expect(RelError.compute(actual: Fp16Buffer.read(out, count: Self.qWidth), reference: ref)
                < Tolerance.fp16ChainedReduction)
    }

    /// Sparse attention at the app's larger contexts (since 2026-12-20), with
    /// selected blocks spread to the start of the cache: the in-place decode
    /// at the last position of 16K and 32K, and a prefill chunk ending at
    /// 32K, against reference attention over the selected keys.
    @Test(arguments: [16_383, 32_767])
    func sparseAttentionMatchesReferenceAtLongContext(last: Int) throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let core = try Attention(context: ctx)
        let tokens = 4, start = last + 1 - tokens
        let seq = Self.sequence(positions: last + 1, queries: tokens, label: "long-attn-\(last)")
        let (selHost, countsHost) = Self.cpuSelection(start: start, tokens: tokens, label: "long-attn-\(last)")
        #expect(selHost.contains(where: { $0 < 64 }) && selHost.contains(where: { Int($0) > (last - 64) / 4 }))
        let kCache = Fp16Buffer.make(ctx.device, values: seq.k)!
        let vCache = Fp16Buffer.make(ctx.device, values: seq.v)!
        let qAll = Fp16Buffer.make(ctx.device, values: seq.q)!
        let prefillOut = Fp16Buffer.make(ctx.device, count: tokens * Self.qWidth)!
        let sel = selHost.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let counts = countsHost.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let cb = ctx.queue.makeCommandBuffer()!
        idx.encodeSparsePrefillAttention(commandBuffer: cb, q: qAll, kCache: kCache, vCache: vCache,
                                         out: prefillOut, sel: sel, selCount: counts,
                                         tokenCount: tokens, startPosition: start)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        // Decode of the last row: its own query and selection.
        let lastRow = (tokens - 1) * Self.qWidth..<(tokens * Self.qWidth)
        let qLast = Fp16Buffer.make(ctx.device, values: Array(seq.q[lastRow]))!
        let lastSel = Array(selHost[((tokens - 1) * Self.budget)..<(tokens * Self.budget)])
        let selLast = lastSel.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let decodeOut = Fp16Buffer.make(ctx.device, count: Self.qWidth)!
        let cb2 = ctx.queue.makeCommandBuffer()!
        idx.encodeSparseDecodeAttention(commandBuffer: cb2, attention: core, q: qLast,
                                        kCache: kCache, vCache: vCache, out: decodeOut,
                                        sel: selLast, position: last)
        cb2.commit(); cb2.waitUntilCompleted()
        #expect(cb2.status == .completed)

        let prefill = Fp16Buffer.readHalf(prefillOut, count: tokens * Self.qWidth)
        for t in 0..<tokens {
            let p = start + t
            let rowRange = (t * Self.qWidth)..<((t + 1) * Self.qWidth)
            let picked = (0..<Self.budget).map { Int(selHost[t * Self.budget + $0]) }
            let keys = Ref.visibleKeys(position: p, selected: picked)
            let ref = Ref.attend(q: Array(seq.q[rowRange]), kCache: seq.k, vCache: seq.v, keys: keys)
            #expect(RelError.compute(actual: prefill[rowRange].map(Float.init), reference: ref)
                    < Tolerance.fp16ChainedReduction, "prefill row \(t) at \(p)")
            if t == tokens - 1 {
                #expect(RelError.compute(actual: Fp16Buffer.read(decodeOut, count: Self.qWidth), reference: ref)
                        < Tolerance.fp16ChainedReduction, "decode at \(p)")
            }
        }
    }

    /// The in-place sparse decode (grouped vector kernel reading the selected
    /// rows through `sel`) is bit-identical to gathering those rows and
    /// running the per-Q-head kernel, as before 2026-12-17, so a phone A/B of
    /// the two is a clean control.
    @Test(arguments: [2_051, 2_054, 4_097, 8_190])
    func inPlaceDecodeMatchesGatherBitwise(position: Int) throws {
        let ctx = try MetalContext()
        let idx = try Qwen4Indexer(context: ctx)
        let core = try Attention(context: ctx)
        let seq = Self.sequence(positions: position + 1, queries: 1, label: "inplace-\(position)")
        let (selHost, _) = Self.cpuSelection(start: position, tokens: 1, label: "inplace-\(position)")
        let kCache = Fp16Buffer.make(ctx.device, values: seq.k)!
        let vCache = Fp16Buffer.make(ctx.device, values: seq.v)!
        let q = Fp16Buffer.make(ctx.device, values: seq.q)!
        let sel = selHost.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        let gK = Fp16Buffer.make(ctx.device, count: Qwen4Indexer.maxSparseKeys * Self.kvWidth)!
        let gV = Fp16Buffer.make(ctx.device, count: Qwen4Indexer.maxSparseKeys * Self.kvWidth)!
        let gathered = Fp16Buffer.make(ctx.device, count: Self.qWidth)!
        let inPlace = Fp16Buffer.make(ctx.device, count: Self.qWidth)!

        let cb = ctx.queue.makeCommandBuffer()!
        let keys = idx.encodeGatherKV(commandBuffer: cb, kCache: kCache, vCache: vCache,
                                      gK: gK, gV: gV, sel: sel, position: position)
        core.encodeFull(commandBuffer: cb, q: q, k: gK, v: gV, out: gathered,
                        headDim: 256, numQHeads: 16, numKVHeads: 2, seqLen: UInt32(keys),
                        scale: Qwen4FullAttention.scale, useGroupedVector: false)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        // A second command buffer: the split-KV scratch is shared.
        let cb2 = ctx.queue.makeCommandBuffer()!
        idx.encodeSparseDecodeAttention(commandBuffer: cb2, attention: core, q: q,
                                        kCache: kCache, vCache: vCache, out: inPlace,
                                        sel: sel, position: position)
        cb2.commit(); cb2.waitUntilCompleted()
        #expect(cb2.status == .completed)

        let a = Fp16Buffer.read(gathered, count: Self.qWidth)
        let b = Fp16Buffer.read(inPlace, count: Self.qWidth)
        #expect(a.map { Float16($0).bitPattern } == b.map { Float16($0).bitPattern })
    }

    /// Qwen4's dense decode on the grouped vector kernel (head dim 256, 16 Q
    /// heads over 2 KV heads) is bit-identical to the per-Q-head kernel,
    /// one-key chunks to the context cap.
    @Test(arguments: [1, 3, 17, 257, 2_051, 8_192])
    func groupedDenseDecodeMatchesBitwise(seqLen: Int) throws {
        let ctx = try MetalContext()
        let core = try Attention(context: ctx)
        let seq = Self.sequence(positions: seqLen, queries: 1, label: "grouped-\(seqLen)")
        let k = Fp16Buffer.make(ctx.device, values: seq.k)!
        let v = Fp16Buffer.make(ctx.device, values: seq.v)!
        let q = Fp16Buffer.make(ctx.device, values: seq.q)!
        var outs: [[Float]] = []
        for grouped in [false, true] {
            #expect(Attention.splitGeometry(headDim: 256, numQHeads: 16, numKVHeads: 2,
                                            seqLen: UInt32(seqLen), kvStart: 0, preferGQASWA: false,
                                            forceGroupedVector: grouped).useFullGroupedVectorPartial == grouped)
            let out = Fp16Buffer.make(ctx.device, count: Self.qWidth)!
            let cb = ctx.queue.makeCommandBuffer()!
            core.encodeFull(commandBuffer: cb, q: q, k: k, v: v, out: out,
                            headDim: 256, numQHeads: 16, numKVHeads: 2, seqLen: UInt32(seqLen),
                            scale: Qwen4FullAttention.scale, useGroupedVector: grouped)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            outs.append(Fp16Buffer.read(out, count: Self.qWidth))
        }
        #expect(outs[0].map { Float16($0).bitPattern } == outs[1].map { Float16($0).bitPattern })
    }
}
