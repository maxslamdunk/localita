import Foundation
import Metal

/// Byte layout of one Qwen4 routed-expert blob (`docs/QWEN4_PORT.md`, "Per-expert
/// blob"), as offsets the `qwen4_moe_*` kernels read through `MoEExpertOffsets`.
///
/// gate and up are `[f, d]` 4-bit (rows `d / 2` B), down is `[d, f]` 5-bit (rows
/// `f * 5 / 8` B); each is followed by its BF16 scales then BF16 biases, one per
/// group of 64. At the real shape (d 2048, f 512) the stride is 1,900,544 B.
public enum Qwen4ExpertLayout {
    public static let hidden = 2048
    public static let intermediate = 512
    public static let groupSize = 64

    public static func offsets(d: Int = hidden, f: Int = intermediate) -> MoEExpertOffsets {
        let p = parts(d: d, f: f)
        return MoEExpertOffsets(
            gateWOff: UInt32(p.gateW), gateSOff: UInt32(p.gateS), gateBOff: UInt32(p.gateB),
            upWOff: UInt32(p.upW), upSOff: UInt32(p.upS), upBOff: UInt32(p.upB),
            downWOff: UInt32(p.downW), downSOff: UInt32(p.downS), downBOff: UInt32(p.downB))
    }

    /// Bytes per expert blob.
    public static func stride(d: Int = hidden, f: Int = intermediate) -> Int {
        parts(d: d, f: f).stride
    }

    private struct Parts {
        var gateW = 0, gateS = 0, gateB = 0
        var upW = 0, upS = 0, upB = 0
        var downW = 0, downS = 0, downB = 0
        var stride = 0
    }

    private static func parts(d: Int, f: Int) -> Parts {
        precondition(d % groupSize == 0 && f % groupSize == 0)
        let gateUpWeight = f * d / 2
        let gateUpAffine = f * (d / groupSize) * 2
        let downWeight = d * f * 5 / 8
        let downAffine = d * (f / groupSize) * 2
        var p = Parts()
        p.gateW = 0
        p.gateS = p.gateW + gateUpWeight
        p.gateB = p.gateS + gateUpAffine
        p.upW = p.gateB + gateUpAffine
        p.upS = p.upW + gateUpWeight
        p.upB = p.upS + gateUpAffine
        p.downW = p.upB + gateUpAffine
        p.downS = p.downW + downWeight
        p.downB = p.downS + downAffine
        p.stride = p.downB + downAffine
        return p
    }
}

/// Decode-path routed experts for Qwen4-35B-A3B: SwiGLU over the 8 selected
/// experts, each in its own slot buffer laid out as `Qwen4ExpertLayout`, with
/// 4-bit gate/up and 5-bit down, reduced by the router weights.
///
///     acts[k, f] = silu(gate_k[f] . x) * (up_k[f] . x)           (phase 1)
///     y[d] (+)= sum_k w_k * (down_k[d] . acts[k])                (phase 2)
///
/// Buffers (all FP32 except the blobs):
/// - `x`: `[d]` float, 16-byte-aligned offset.
/// - `acts`: `[8, f]` float scratch, 16-byte-aligned offset. Owned by the queued
///   command buffer until it completes.
/// - `routingWeights`: `[8]` float (the router's output, or a CPU-written
///   replacement). A slot whose weight is exactly 0 adds exactly 0 and its
///   blob's down rows are not read.
/// - `y`: `[d]` float. With `accumulate` it is added to (for example after the
///   shared expert wrote it), otherwise overwritten.
/// - `routedBlobs`: 8 slot buffers, each holding one expert blob at offset 0,
///   bound through an argument buffer as the Gemma path does. The caller owns
///   slot lifetime: a slot must not be re-read into before the command buffer
///   that binds it completes.
///
/// Constraints: `d % 512 == 0`, `f == 512` for phase 2, every blob offset a
/// multiple of 4 (the kernels' word loads rely on it).
final class Qwen4RoutedExperts {
    static let maxSlots = 8
    static let downRowLength = 512

    private let context: MetalContext
    private let phase1PSO: MTLComputePipelineState
    private let phase1SubsetPSO: MTLComputePipelineState
    private let phase2PSO: MTLComputePipelineState
    private let prefillPhase1PSO: MTLComputePipelineState
    private let prefillPhase2PSO: MTLComputePipelineState
    private let argumentEncoder: MTLArgumentEncoder

    init(context: MetalContext) throws {
        self.context = context
        self.phase1PSO = try context.pipeline("qwen4_moe_phase1_gate_up_silu")
        self.phase1SubsetPSO = try context.pipeline("qwen4_moe_phase1_gate_up_silu_subset")
        self.phase2PSO = try context.pipeline("qwen4_moe_phase2_down5_reduce_k8")
        self.prefillPhase1PSO = try context.pipeline("qwen4_moe_prefill_phase1_gate_up_silu")
        self.prefillPhase2PSO = try context.pipeline("qwen4_moe_prefill_phase2_down5")
        guard let function = context.library.makeFunction(
            name: "qwen4_moe_phase1_gate_up_silu") else {
            throw MetalError.missingFunction("qwen4_moe_phase1_gate_up_silu")
        }
        self.argumentEncoder = function.makeArgumentEncoder(bufferIndex: 0)
    }

    /// Bytes one routed argument buffer needs.
    var argumentBufferLength: Int { argumentEncoder.encodedLength }

    /// A fresh shared-storage argument buffer pointing at `routedBlobs`.
    func makeRoutedArgumentBuffer(routedBlobs: [MTLBuffer]) -> MTLBuffer? {
        guard let buffer = context.device.makeBuffer(length: argumentBufferLength,
                                                     options: .storageModeShared) else {
            return nil
        }
        encodeRoutedArgumentBuffer(buffer, routedBlobs: routedBlobs)
        return buffer
    }

    /// Rewrites `buffer` (at `offset`) to point at `routedBlobs`. The caller must
    /// not rewrite a buffer an in-flight command buffer still reads.
    func encodeRoutedArgumentBuffer(_ buffer: MTLBuffer, offset: Int = 0,
                                    routedBlobs: [MTLBuffer]) {
        precondition(!routedBlobs.isEmpty && routedBlobs.count <= Self.maxSlots)
        argumentEncoder.setArgumentBuffer(buffer, offset: offset)
        for index in 0..<Self.maxSlots {
            // Unused trailing slots repeat the first blob so no pointer is null.
            let blob = index < routedBlobs.count ? routedBlobs[index] : routedBlobs[0]
            argumentEncoder.setBuffer(blob, offset: 0, index: index)
        }
    }

    /// Phase 1 for slots `0..<slotCount`.
    func encodePhase1(commandBuffer: MTLCommandBuffer,
                      routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                      routedBlobs: [MTLBuffer],
                      offsets: MoEExpertOffsets,
                      x: MTLBuffer, xOffset: Int = 0,
                      acts: MTLBuffer, actsOffset: Int = 0,
                      d: UInt32, f: UInt32,
                      slotCount: UInt32) {
        precondition(slotCount >= 1 && Int(slotCount) <= routedBlobs.count)
        validate(offsets: offsets, d: d, f: f, xOffset: xOffset, actsOffset: actsOffset,
                 acts: acts)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(phase1PSO)
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for slot in 0..<Int(slotCount) { encoder.useResource(routedBlobs[slot], usage: .read) }
        var o = offsets, dd = d, ff = f, count = slotCount
        encoder.setBytes(&o, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        encoder.setBytes(&dd, length: 4, index: 4)
        encoder.setBytes(&ff, length: 4, index: 5)
        encoder.setBytes(&count, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(slotCount * f) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Phase 1 for the slots listed in `activeSlots` (uint32, CPU-written to
    /// match `activeSlotIndices`); other slots' rows of `acts` are untouched.
    func encodePhase1Subset(commandBuffer: MTLCommandBuffer,
                            routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                            routedBlobs: [MTLBuffer],
                            offsets: MoEExpertOffsets,
                            x: MTLBuffer, xOffset: Int = 0,
                            acts: MTLBuffer, actsOffset: Int = 0,
                            activeSlots: MTLBuffer, activeSlotsOffset: Int = 0,
                            activeSlotIndices: [UInt32],
                            d: UInt32, f: UInt32) {
        guard !activeSlotIndices.isEmpty else { return }
        precondition(activeSlotIndices.allSatisfy { Int($0) < routedBlobs.count })
        validate(offsets: offsets, d: d, f: f, xOffset: xOffset, actsOffset: actsOffset,
                 acts: acts)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(phase1SubsetPSO)
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for slot in activeSlotIndices { encoder.useResource(routedBlobs[Int(slot)], usage: .read) }
        var o = offsets, dd = d, ff = f, count = UInt32(activeSlotIndices.count)
        encoder.setBytes(&o, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        encoder.setBytes(&dd, length: 4, index: 4)
        encoder.setBytes(&ff, length: 4, index: 5)
        encoder.setBuffer(activeSlots, offset: activeSlotsOffset, index: 6)
        encoder.setBytes(&count, length: 4, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(count * f) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Phase 2 over all 8 slots: down projection, weighted sum into `y`.
    func encodePhase2(commandBuffer: MTLCommandBuffer,
                      routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                      routedBlobs: [MTLBuffer],
                      offsets: MoEExpertOffsets,
                      acts: MTLBuffer, actsOffset: Int = 0,
                      routingWeights: MTLBuffer, routingWeightsOffset: Int = 0,
                      y: MTLBuffer, yOffset: Int = 0,
                      d: UInt32,
                      accumulate: Bool) {
        precondition(routedBlobs.count == Self.maxSlots)
        validate(offsets: offsets, d: d, f: UInt32(Self.downRowLength), xOffset: 0,
                 actsOffset: actsOffset, acts: acts)
        precondition(routingWeightsOffset % 4 == 0 && yOffset % 4 == 0)
        precondition(y.length - yOffset >= Int(d) * 4)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(phase2PSO)
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for blob in routedBlobs { encoder.useResource(blob, usage: .read) }
        var o = offsets, dd = d, acc: UInt32 = accumulate ? 1 : 0
        encoder.setBytes(&o, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: actsOffset, index: 2)
        encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
        encoder.setBuffer(y, offset: yOffset, index: 4)
        encoder.setBytes(&dd, length: 4, index: 5)
        encoder.setBytes(&acc, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(d), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Both phases over all 8 slots.
    func encode(commandBuffer: MTLCommandBuffer,
                routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                routedBlobs: [MTLBuffer],
                offsets: MoEExpertOffsets = Qwen4ExpertLayout.offsets(),
                x: MTLBuffer, xOffset: Int = 0,
                acts: MTLBuffer, actsOffset: Int = 0,
                routingWeights: MTLBuffer, routingWeightsOffset: Int = 0,
                y: MTLBuffer, yOffset: Int = 0,
                d: UInt32 = UInt32(Qwen4ExpertLayout.hidden),
                accumulate: Bool = false) {
        encodePhase1(commandBuffer: commandBuffer,
                     routedArgBuffer: routedArgBuffer, routedArgOffset: routedArgOffset,
                     routedBlobs: routedBlobs, offsets: offsets,
                     x: x, xOffset: xOffset, acts: acts, actsOffset: actsOffset,
                     d: d, f: UInt32(Self.downRowLength), slotCount: UInt32(Self.maxSlots))
        encodePhase2(commandBuffer: commandBuffer,
                     routedArgBuffer: routedArgBuffer, routedArgOffset: routedArgOffset,
                     routedBlobs: routedBlobs, offsets: offsets,
                     acts: acts, actsOffset: actsOffset,
                     routingWeights: routingWeights, routingWeightsOffset: routingWeightsOffset,
                     y: y, yOffset: yOffset, d: d, accumulate: accumulate)
    }

    // MARK: Prefill

    /// Multi-token routed experts for one tile of up to 8 experts (one per
    /// slot), tokens grouped by expert. `y[t] += sum_s w(s, t) * expert_s(x[t])`.
    ///
    /// Assignment lists, all caller-written shared buffers, slot-major:
    /// - `slotStart` / `slotCount`: UInt32 `[8]`; slot `s` owns assignment rows
    ///   `slotStart[s] ..< slotStart[s] + slotCount[s]`. An unused slot has
    ///   count 0 (its blob is not read; bind any buffer there).
    /// - `assignToken`: UInt32 `[assignments]`, token index into `x` / `y`; a
    ///   token appears at most once per slot.
    /// - `assignWeight`: Float `[assignments]`, that token's router weight.
    /// - `x`: Float `[T, d]`; `y`: Float `[T, d]`, always accumulated into, in a
    ///   fixed order (y, then slot 0 … 7), so the result is deterministic.
    /// - `acts`: Float `[assignments, 512]` scratch.
    ///
    /// `maxSlotCount` is the largest `slotCount[s]` (the CPU knows it from
    /// building the lists). `d` must be 512, 1024, 1536 or 2048 and `f` 512.
    /// Each expert row is read once per tile; this is a GEMV-style kernel, not
    /// the MPP path, and is meant as the correct baseline.
    func encodePrefill(commandBuffer: MTLCommandBuffer,
                       routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                       routedBlobs: [MTLBuffer],
                       offsets: MoEExpertOffsets = Qwen4ExpertLayout.offsets(),
                       x: MTLBuffer, xOffset: Int = 0,
                       acts: MTLBuffer, actsOffset: Int = 0,
                       slotStart: MTLBuffer, slotCount: MTLBuffer,
                       assignToken: MTLBuffer, assignWeight: MTLBuffer,
                       assignmentCount: Int,
                       maxSlotCount: UInt32,
                       y: MTLBuffer, yOffset: Int = 0,
                       d: UInt32 = UInt32(Qwen4ExpertLayout.hidden)) {
        guard maxSlotCount > 0 else { return }
        let f = UInt32(Self.downRowLength)
        precondition(routedBlobs.count == Self.maxSlots)
        precondition(d <= 2048, "the prefill kernel keeps at most 2048 inputs per row in registers")
        validate(offsets: offsets, d: d, f: f, xOffset: xOffset, actsOffset: actsOffset,
                 acts: acts)
        precondition(acts.length - actsOffset >= assignmentCount * Int(f) * 4)
        precondition(slotStart.length >= 32 && slotCount.length >= 32)
        precondition(assignToken.length >= assignmentCount * 4
                     && assignWeight.length >= assignmentCount * 4)
        precondition(yOffset % 4 == 0)
        var o = offsets, dd = d, ff = f, maxCount = maxSlotCount

        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(prefillPhase1PSO)
            encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
            for blob in routedBlobs { encoder.useResource(blob, usage: .read) }
            encoder.setBytes(&o, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
            encoder.setBuffer(x, offset: xOffset, index: 2)
            encoder.setBuffer(acts, offset: actsOffset, index: 3)
            encoder.setBuffer(slotStart, offset: 0, index: 4)
            encoder.setBuffer(slotCount, offset: 0, index: 5)
            encoder.setBuffer(assignToken, offset: 0, index: 6)
            encoder.setBytes(&dd, length: 4, index: 7)
            encoder.setBytes(&ff, length: 4, index: 8)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(f) + 7) / 8, height: Self.maxSlots, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
        }
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(prefillPhase2PSO)
            encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
            for blob in routedBlobs { encoder.useResource(blob, usage: .read) }
            encoder.setBytes(&o, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
            encoder.setBuffer(acts, offset: actsOffset, index: 2)
            encoder.setBuffer(slotStart, offset: 0, index: 3)
            encoder.setBuffer(slotCount, offset: 0, index: 4)
            encoder.setBuffer(assignToken, offset: 0, index: 5)
            encoder.setBuffer(assignWeight, offset: 0, index: 6)
            encoder.setBuffer(y, offset: yOffset, index: 7)
            encoder.setBytes(&dd, length: 4, index: 8)
            encoder.setBytes(&maxCount, length: 4, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(width: Int(d), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
        }
    }

    private func validate(offsets o: MoEExpertOffsets, d: UInt32, f: UInt32,
                          xOffset: Int, actsOffset: Int, acts: MTLBuffer) {
        precondition(d > 0 && d % 512 == 0, "Qwen4 routed experts need d % 512 == 0")
        precondition(f > 0 && f % 64 == 0)
        let all = [o.gateWOff, o.gateSOff, o.gateBOff, o.upWOff, o.upSOff, o.upBOff,
                   o.downWOff, o.downSOff, o.downBOff]
        precondition(all.allSatisfy { $0 % 4 == 0 },
                     "Qwen4 expert sub-tensor offsets must be 4-byte aligned")
        precondition(xOffset % 16 == 0 && actsOffset % 16 == 0)
        precondition(acts.length - actsOffset >= Self.maxSlots * Int(f) * 4)
    }
}
