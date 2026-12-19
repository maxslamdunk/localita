import Foundation
import Metal

/// Mirrors `struct Qwen4IndexerParams` in `qwen4_indexer.metal`. Eleven
/// `uint` then two `float`; change both sides together.
struct Qwen4IndexerParams: Sendable, Equatable {
    var tokenCount: UInt32
    var startPosition: UInt32
    var numHeads: UInt32
    var headDim: UInt32
    var qkTokenStride: UInt32
    var ropeDims: UInt32
    var blockSize: UInt32
    var budgetBlocks: UInt32
    var scoreRowStride: UInt32
    var firstBlock: UInt32
    var blockCount: UInt32
    var ropeTheta: Float
    var eps: Float
}

/// Mirrors `struct Qwen4SparseAttnParams` in `qwen4_indexer.metal`. Ten
/// `uint` then one `float`; change both sides together.
struct Qwen4SparseAttnParams: Sendable, Equatable {
    var startPosition: UInt32
    var queryCount: UInt32
    var headDim: UInt32
    var numQHeads: UInt32
    var numKVHeads: UInt32
    var kvTokenStride: UInt32
    var qTokenStride: UInt32
    var oTokenStride: UInt32
    var blockSize: UInt32
    var budgetBlocks: UInt32
    var scale: Float
}

/// Qwen4's sparse attention (QSA) on the full-attention layers
/// (`qwen4_indexer.metal`, docs/QWEN4_PORT.md).
///
/// ```
/// GEMV (integrator)  qk = W_idx h         (FP16 [T, 640] = 4 query heads + 1 raw key, × 128)
/// encodePrep         q  = rope(rms(q) * qNorm, p) -> FP32 [T, 4, 128]; rawK[p] = raw key (FP16)
/// encodeBlocks       blockK[b] = rope(rms(mean(rawK[4b ..< 4b + 4])) * kNorm, 4b), FP32
/// encodeScores       score[t, b] = Σ_h relu(q_h · blockK[b]) / sqrt(128), sparse rows only
/// encodeSelect       the top 512 blocks per sparse row, ascending; dense rows marked
/// encodeSparsePrefillAttention   T > 1: attention over each row's selected keys
/// encodeGatherKV     T == 1: the selected K/V rows, contiguous, for `Attention.encodeFull`
/// ```
///
/// A query at position `p` sees `(p + 1) / 4` complete blocks. While that is
/// at most 512 it attends to every key, so the dense kernels are exact and
/// only `encodePrep` and `encodeBlocks` need to run (the raw keys and block
/// keys are needed later).
final class Qwen4Indexer {
    static let numHeads: UInt32 = 4
    static let headDim: UInt32 = 128
    /// Elements per token of `index_qk_proj`'s output.
    static let qkWidth: UInt32 = (numHeads + 1) * headDim
    static let ropeDims: UInt32 = 64
    static let ropeTheta: Float = 10_000_000
    static let eps: Float = 1e-6
    static let blockSize: UInt32 = 4
    static let budgetBlocks: UInt32 = 512
    /// `selCount` of a row that attends to every key.
    static let denseMarker: UInt32 = .max
    /// Keys a sparse query attends to, at most: 512 blocks plus a 3-token tail.
    static let maxSparseKeys = Int(budgetBlocks * blockSize + blockSize - 1)

    /// Complete blocks visible to the query at absolute `position`.
    static func completeBlocks(position: Int) -> Int { (position + 1) / Int(blockSize) }

    /// Whether the query at absolute `position` attends sparsely.
    static func isSparse(position: Int) -> Bool { completeBlocks(position: position) > Int(budgetBlocks) }

    /// Keys the sparse query at `position` attends to: 2,048 plus the tail.
    static func sparseKeyCount(position: Int) -> Int {
        let complete = completeBlocks(position: position)
        return Int(budgetBlocks * blockSize) + (position + 1 - complete * Int(blockSize))
    }

    private let psoPrep: MTLComputePipelineState
    private let psoBlocks: MTLComputePipelineState
    private let psoScores: MTLComputePipelineState
    private let psoSelect: MTLComputePipelineState
    private let psoSparse: MTLComputePipelineState
    private let psoGather: MTLComputePipelineState

    /// `format` picks the q/k norm weights' type: BF16 (1.x) or F32 (2.0).
    init(context: MetalContext, format: Qwen4WeightFormat = .mlx) throws {
        psoPrep = try context.pipeline(format.kernel("qwen4_idx_prep"))
        psoBlocks = try context.pipeline(format.kernel("qwen4_idx_blocks"))
        psoScores = try context.pipeline("qwen4_idx_scores")
        psoSelect = try context.pipeline("qwen4_idx_select")
        psoSparse = try context.pipeline("qwen4_attn_prefill_sparse")
        psoGather = try context.pipeline("qwen4_attn_gather_kv")
    }

    private static func params(tokenCount: Int, startPosition: Int, scoreRowStride: Int = 0,
                               firstBlock: Int = 0, blockCount: Int = 0) -> Qwen4IndexerParams {
        precondition(tokenCount > 0 && startPosition >= 0)
        return Qwen4IndexerParams(tokenCount: UInt32(tokenCount), startPosition: UInt32(startPosition),
                                  numHeads: numHeads, headDim: headDim, qkTokenStride: qkWidth,
                                  ropeDims: ropeDims, blockSize: blockSize, budgetBlocks: budgetBlocks,
                                  scoreRowStride: UInt32(scoreRowStride), firstBlock: UInt32(firstBlock),
                                  blockCount: UInt32(blockCount), ropeTheta: ropeTheta, eps: eps)
    }

    private static func attnParams(tokenCount: Int, startPosition: Int) -> Qwen4SparseAttnParams {
        Qwen4SparseAttnParams(startPosition: UInt32(startPosition), queryCount: UInt32(tokenCount),
                              headDim: Qwen4FullAttention.headDim,
                              numQHeads: Qwen4FullAttention.numQHeads,
                              numKVHeads: Qwen4FullAttention.numKVHeads,
                              kvTokenStride: Qwen4FullAttention.kvWidth,
                              qTokenStride: Qwen4FullAttention.qWidth,
                              oTokenStride: Qwen4FullAttention.qWidth,
                              blockSize: blockSize, budgetBlocks: budgetBlocks,
                              scale: Qwen4FullAttention.scale)
    }

    /// Norms and ropes the query heads into `qOut` (FP32 `[T, 4, 128]`) and
    /// stores the raw keys at `rawK[startPosition ..< startPosition + T]`.
    func encodePrep(commandBuffer: MTLCommandBuffer,
                    qk: MTLBuffer, qkOffset: Int = 0,
                    qNorm: MTLBuffer, qNormOffset: Int = 0,
                    qOut: MTLBuffer,
                    rawK: MTLBuffer,
                    tokenCount: Int, startPosition: Int) {
        precondition(rawK.length >= (startPosition + tokenCount) * Int(Self.headDim) * 2,
                     "raw-key cache too small for position \(startPosition + tokenCount - 1)")
        var p = Self.params(tokenCount: tokenCount, startPosition: startPosition)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoPrep)
        enc.setBuffer(qk, offset: qkOffset, index: 0)
        enc.setBuffer(qNorm, offset: qNormOffset, index: 1)
        enc.setBuffer(qOut, offset: 0, index: 2)
        enc.setBuffer(rawK, offset: 0, index: 3)
        enc.setBytes(&p, length: MemoryLayout<Qwen4IndexerParams>.stride, index: 4)
        Qwen4HCAttnPLEDispatch.groups(enc, psoPrep, groups: tokenCount * Int(Self.numHeads + 1))
        enc.endEncoding()
    }

    /// Summarises the blocks that become complete when tokens
    /// `startPosition ..< startPosition + tokenCount` are added. No-op when
    /// none does.
    func encodeBlocks(commandBuffer: MTLCommandBuffer,
                      rawK: MTLBuffer,
                      kNorm: MTLBuffer, kNormOffset: Int = 0,
                      blockK: MTLBuffer,
                      tokenCount: Int, startPosition: Int) {
        let bs = Int(Self.blockSize)
        let first = startPosition / bs
        let end = (startPosition + tokenCount) / bs
        guard end > first else { return }
        precondition(blockK.length >= end * Int(Self.headDim) * 4, "block-key cache too small")
        var p = Self.params(tokenCount: tokenCount, startPosition: startPosition,
                            firstBlock: first, blockCount: end - first)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoBlocks)
        enc.setBuffer(rawK, offset: 0, index: 0)
        enc.setBuffer(kNorm, offset: kNormOffset, index: 1)
        enc.setBuffer(blockK, offset: 0, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4IndexerParams>.stride, index: 3)
        Qwen4HCAttnPLEDispatch.groups(enc, psoBlocks, groups: end - first)
        enc.endEncoding()
    }

    /// Block scores of the sparse rows into `scores` (FP32, rows of
    /// `scoreRowStride`). Other entries are left as they were.
    func encodeScores(commandBuffer: MTLCommandBuffer,
                      q: MTLBuffer, blockK: MTLBuffer, scores: MTLBuffer, scoreRowStride: Int,
                      tokenCount: Int, startPosition: Int) {
        let maxBlocks = Self.completeBlocks(position: startPosition + tokenCount - 1)
        precondition(scoreRowStride >= maxBlocks && scores.length >= tokenCount * scoreRowStride * 4,
                     "score matrix too small")
        var p = Self.params(tokenCount: tokenCount, startPosition: startPosition,
                            scoreRowStride: scoreRowStride)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoScores)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(blockK, offset: 0, index: 1)
        enc.setBuffer(scores, offset: 0, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4IndexerParams>.stride, index: 3)
        let width = min(256, psoScores.maxTotalThreadsPerThreadgroup) / 32 * 32
        let groupsPerRow = (maxBlocks + width / 32 - 1) / (width / 32)
        enc.dispatchThreadgroups(MTLSize(width: groupsPerRow, height: tokenCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// The top 512 blocks of each sparse row, ascending, into `sel`
    /// (`[T, 512]` UInt32); `selCount[t]` is 512, or `denseMarker` for a row
    /// that attends to every key.
    func encodeSelect(commandBuffer: MTLCommandBuffer,
                      scores: MTLBuffer, scoreRowStride: Int,
                      sel: MTLBuffer, selCount: MTLBuffer,
                      tokenCount: Int, startPosition: Int) {
        precondition(sel.length >= tokenCount * Int(Self.budgetBlocks) * 4 && selCount.length >= tokenCount * 4)
        var p = Self.params(tokenCount: tokenCount, startPosition: startPosition,
                            scoreRowStride: scoreRowStride)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoSelect)
        enc.setBuffer(scores, offset: 0, index: 0)
        enc.setBuffer(sel, offset: 0, index: 1)
        enc.setBuffer(selCount, offset: 0, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4IndexerParams>.stride, index: 3)
        let width = min(1024, psoSelect.maxTotalThreadsPerThreadgroup) / 32 * 32
        enc.dispatchThreadgroups(MTLSize(width: tokenCount, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Prefill attention (T > 1) over each row's selected keys; `out` is FP16
    /// `[T, 16, 256]`. Rows marked dense attend to `0 ... position`.
    func encodeSparsePrefillAttention(commandBuffer: MTLCommandBuffer,
                                      q: MTLBuffer, kCache: MTLBuffer, vCache: MTLBuffer,
                                      out: MTLBuffer, sel: MTLBuffer, selCount: MTLBuffer,
                                      tokenCount: Int, startPosition: Int) {
        var p = Self.attnParams(tokenCount: tokenCount, startPosition: startPosition)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(psoSparse)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(kCache, offset: 0, index: 1)
        enc.setBuffer(vCache, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.setBytes(&p, length: MemoryLayout<Qwen4SparseAttnParams>.stride, index: 4)
        enc.setBuffer(sel, offset: 0, index: 5)
        enc.setBuffer(selCount, offset: 0, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: tokenCount, height: Int(Qwen4FullAttention.numQHeads), depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: Int(Qwen4FullAttention.headDim),
                                                                height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Decode at `position` (sparse): copies its selected K/V rows from the
    /// cache to rows `0 ..< count` of `gK`/`gV`, and returns `count`.
    @discardableResult
    /// Decode attention over the selected keys, read from the caches in place
    /// (`Attention.encodeFullIndexed`): what `encodeGatherKV` then the grouped
    /// `encodeFull` compute, bit for bit, without the copy.
    func encodeSparseDecodeAttention(commandBuffer: MTLCommandBuffer, attention: Attention,
                                     q: MTLBuffer, kCache: MTLBuffer, vCache: MTLBuffer,
                                     out: MTLBuffer, sel: MTLBuffer, position: Int) {
        precondition(Self.isSparse(position: position))
        let complete = Self.completeBlocks(position: position)
        attention.encodeFullIndexed(commandBuffer: commandBuffer, q: q,
                                    kCache: kCache, vCache: vCache, out: out, sel: sel,
                                    keyCount: Self.sparseKeyCount(position: position),
                                    selectedKeys: Int(Self.budgetBlocks * Self.blockSize),
                                    tailStart: complete * Int(Self.blockSize),
                                    blockSize: Int(Self.blockSize),
                                    scale: Qwen4FullAttention.scale)
    }

    func encodeGatherKV(commandBuffer: MTLCommandBuffer,
                        kCache: MTLBuffer, vCache: MTLBuffer,
                        gK: MTLBuffer, gV: MTLBuffer, sel: MTLBuffer,
                        position: Int) -> Int {
        precondition(Self.isSparse(position: position))
        let count = Self.sparseKeyCount(position: position)
        let rowBytes = Int(Qwen4FullAttention.kvWidth) * 2
        precondition(gK.length >= count * rowBytes && gV.length >= count * rowBytes, "gather scratch too small")
        var p = Self.attnParams(tokenCount: 1, startPosition: position)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return count }
        enc.setComputePipelineState(psoGather)
        enc.setBuffer(kCache, offset: 0, index: 0)
        enc.setBuffer(vCache, offset: 0, index: 1)
        enc.setBuffer(gK, offset: 0, index: 2)
        enc.setBuffer(gV, offset: 0, index: 3)
        enc.setBuffer(sel, offset: 0, index: 4)
        enc.setBytes(&p, length: MemoryLayout<Qwen4SparseAttnParams>.stride, index: 5)
        Qwen4HCAttnPLEDispatch.threads(enc, psoGather, count: count * Int(Qwen4FullAttention.kvWidth) / 4)
        enc.endEncoding()
        return count
    }
}
