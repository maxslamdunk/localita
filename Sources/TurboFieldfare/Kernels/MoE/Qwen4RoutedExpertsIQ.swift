import Foundation
import Metal

/// A GGUF i-quant block type that routed experts can be stored in (ISTA's
/// GSQ-RCO builds, docs/QWEN4_PORT.md). Raw values are ggml's `ggml_type` ids.
/// Every type packs 256 weights per block; blocks are only 2-byte aligned.
enum Qwen4IQExpertType: UInt32, CaseIterable, Sendable {
    case iq2xxs = 16
    case iq2xs = 17
    case iq3xxs = 18
    case iq3s = 21
    case iq2s = 22
    case iq1m = 29

    static let blockValues = 256

    var blockBytes: Int {
        switch self {
        case .iq2xxs: 66
        case .iq2xs: 74
        case .iq3xxs: 98
        case .iq3s: 110
        case .iq2s: 82
        case .iq1m: 56
        }
    }

    /// ggml's name, as GGUF tools print it.
    var ggmlName: String {
        switch self {
        case .iq2xxs: "IQ2_XXS"
        case .iq2xs: "IQ2_XS"
        case .iq3xxs: "IQ3_XXS"
        case .iq3s: "IQ3_S"
        case .iq2s: "IQ2_S"
        case .iq1m: "IQ1_M"
        }
    }

    /// The suffix of this type's `qwen4_moe_iq_*` kernels.
    var kernelSuffix: String { String(describing: self) }

    func rowBytes(inputs: Int) -> Int {
        precondition(inputs % Self.blockValues == 0)
        return inputs / Self.blockValues * blockBytes
    }
}

/// One routed expert in i-quant form: gate `[f, d]` | up `[f, d]` | down
/// `[d, f]`, each one expert's slice of the GGUF `ffn_*_exps` tensor, byte for
/// byte. Gate and up share a type; down may differ. Each part starts 16-byte
/// aligned; the blob is padded to 16 KB, as `Qwen4FormatV1.alignmentBytes`.
struct Qwen4IQExpertBlob: Equatable, Sendable {
    enum LayoutError: Error { case dimensions(hidden: Int, intermediate: Int) }
    static let alignmentBytes: UInt64 = 16_384

    let gateUp: Qwen4IQExpertType
    let down: Qwen4IQExpertType
    let gateOffset: UInt64
    let upOffset: UInt64
    let downOffset: UInt64
    let payloadBytes: UInt64
    let stride: UInt64

    init(gateUp: Qwen4IQExpertType, down: Qwen4IQExpertType,
         hiddenSize: Int, intermediateSize: Int) throws {
        guard hiddenSize > 0, intermediateSize > 0,
              hiddenSize % Qwen4IQExpertType.blockValues == 0,
              intermediateSize % Qwen4IQExpertType.blockValues == 0 else {
            throw Qwen4IQExpertBlob.LayoutError.dimensions(hidden: hiddenSize, intermediate: intermediateSize)
        }
        func align(_ v: UInt64, _ a: UInt64) -> UInt64 { (v + a - 1) / a * a }
        let gateUpBytes = UInt64(intermediateSize * gateUp.rowBytes(inputs: hiddenSize))
        let downBytes = UInt64(hiddenSize * down.rowBytes(inputs: intermediateSize))
        self.gateUp = gateUp
        self.down = down
        gateOffset = 0
        upOffset = align(gateUpBytes, 16)
        downOffset = align(upOffset + gateUpBytes, 16)
        payloadBytes = downOffset + downBytes
        stride = align(payloadBytes, Self.alignmentBytes)
    }
}

/// The three part offsets the `qwen4_moe_iq_*` kernels read (`Qwen4MoEIQOffsets`).
@frozen
public struct Qwen4MoEIQOffsets: Equatable {
    public var gateOff: UInt32
    public var upOff: UInt32
    public var downOff: UInt32

    public init(gateOff: UInt32, upOff: UInt32, downOff: UInt32) {
        self.gateOff = gateOff
        self.upOff = upOff
        self.downOff = downOff
    }

    init(_ blob: Qwen4IQExpertBlob) {
        self.init(gateOff: UInt32(blob.gateOffset), upOff: UInt32(blob.upOffset),
                  downOff: UInt32(blob.downOffset))
    }
}

/// Decode-path routed experts stored as GGUF i-quants (`Qwen4IQExpertBlob`):
/// the same two phases as `Qwen4RoutedExperts`, with one kernel per block
/// type. Gate/up use the layer's gate-up type, down its down type.
///
///     acts[k, f] = silu(gate_k[f] . x) * (up_k[f] . x)           (phase 1)
///     y[d] (+)= sum_k w_k * (down_k[d] . acts[k])                (phase 2)
///
/// Buffers and slot ownership are as in `Qwen4RoutedExperts`. Constraints:
/// `d % 1024 == 0`, `f % 256 == 0` for phase 1 and `f == 512` for phase 2,
/// every part offset even (blocks are 2-byte aligned; the kernels read nothing
/// wider than `ushort`), each blob at offset 0 of its slot buffer.
final class Qwen4RoutedExpertsIQ {
    static let maxSlots = 8
    static let downRowLength = 512
    static let downRowsPerThreadgroup = 8

    private enum Kernel: String, CaseIterable {
        case phase1, phase1_subset, phase2, prefill_phase1, prefill_phase2
    }

    private let context: MetalContext
    private let argumentEncoder: MTLArgumentEncoder

    /// Builds all 30 pipelines into the context's cache, so a later lookup
    /// cannot fail.
    init(context: MetalContext) throws {
        self.context = context
        for type in Qwen4IQExpertType.allCases {
            for kernel in Kernel.allCases {
                _ = try context.pipeline(Self.name(kernel, type))
            }
        }
        let name = "qwen4_moe_iq_phase1_iq3xxs"
        guard let function = context.library.makeFunction(name: name) else {
            throw MetalError.missingFunction(name)
        }
        self.argumentEncoder = function.makeArgumentEncoder(bufferIndex: 0)
    }

    private static func name(_ kernel: Kernel, _ type: Qwen4IQExpertType) -> String {
        "qwen4_moe_iq_\(kernel.rawValue)_\(type.kernelSuffix)"
    }

    private func pipeline(_ kernel: Kernel, _ type: Qwen4IQExpertType) -> MTLComputePipelineState {
        guard let pso = try? context.pipeline(Self.name(kernel, type)) else {
            preconditionFailure("\(Self.name(kernel, type)) was built in init")
        }
        return pso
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
            let blob = index < routedBlobs.count ? routedBlobs[index] : routedBlobs[0]
            argumentEncoder.setBuffer(blob, offset: 0, index: index)
        }
    }

    /// Phase 1 for slots `0..<slotCount`.
    func encodePhase1(commandBuffer: MTLCommandBuffer, type: Qwen4IQExpertType,
                      routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                      routedBlobs: [MTLBuffer],
                      offsets: Qwen4MoEIQOffsets,
                      x: MTLBuffer, xOffset: Int = 0,
                      acts: MTLBuffer, actsOffset: Int = 0,
                      d: UInt32, f: UInt32,
                      slotCount: UInt32) {
        precondition(slotCount >= 1 && Int(slotCount) <= routedBlobs.count)
        validatePhase1(offsets: offsets, d: d, f: f, xOffset: xOffset,
                       actsOffset: actsOffset, acts: acts)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pipeline(.phase1, type))
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for slot in 0..<Int(slotCount) { encoder.useResource(routedBlobs[slot], usage: .read) }
        var o = offsets, dd = d, ff = f, count = slotCount
        encoder.setBytes(&o, length: MemoryLayout<Qwen4MoEIQOffsets>.stride, index: 1)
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
    func encodePhase1Subset(commandBuffer: MTLCommandBuffer, type: Qwen4IQExpertType,
                            routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                            routedBlobs: [MTLBuffer],
                            offsets: Qwen4MoEIQOffsets,
                            x: MTLBuffer, xOffset: Int = 0,
                            acts: MTLBuffer, actsOffset: Int = 0,
                            activeSlots: MTLBuffer, activeSlotsOffset: Int = 0,
                            activeSlotIndices: [UInt32],
                            d: UInt32, f: UInt32) {
        guard !activeSlotIndices.isEmpty else { return }
        precondition(activeSlotIndices.allSatisfy { Int($0) < routedBlobs.count })
        validatePhase1(offsets: offsets, d: d, f: f, xOffset: xOffset,
                       actsOffset: actsOffset, acts: acts)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pipeline(.phase1_subset, type))
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for slot in activeSlotIndices { encoder.useResource(routedBlobs[Int(slot)], usage: .read) }
        var o = offsets, dd = d, ff = f, count = UInt32(activeSlotIndices.count)
        encoder.setBytes(&o, length: MemoryLayout<Qwen4MoEIQOffsets>.stride, index: 1)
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
    func encodePhase2(commandBuffer: MTLCommandBuffer, type: Qwen4IQExpertType,
                      routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                      routedBlobs: [MTLBuffer],
                      offsets: Qwen4MoEIQOffsets,
                      acts: MTLBuffer, actsOffset: Int = 0,
                      routingWeights: MTLBuffer, routingWeightsOffset: Int = 0,
                      y: MTLBuffer, yOffset: Int = 0,
                      d: UInt32,
                      accumulate: Bool) {
        precondition(routedBlobs.count == Self.maxSlots)
        precondition(offsets.downOff % 2 == 0)
        precondition(actsOffset % 16 == 0
                     && acts.length - actsOffset >= Self.maxSlots * Self.downRowLength * 4)
        precondition(routingWeightsOffset % 4 == 0 && yOffset % 4 == 0)
        precondition(y.length - yOffset >= Int(d) * 4)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pipeline(.phase2, type))
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for blob in routedBlobs { encoder.useResource(blob, usage: .read) }
        var o = offsets, dd = d, acc: UInt32 = accumulate ? 1 : 0
        encoder.setBytes(&o, length: MemoryLayout<Qwen4MoEIQOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: actsOffset, index: 2)
        encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
        encoder.setBuffer(y, offset: yOffset, index: 4)
        encoder.setBytes(&dd, length: 4, index: 5)
        encoder.setBytes(&acc, length: 4, index: 6)
        let groups = (Int(d) + Self.downRowsPerThreadgroup - 1) / Self.downRowsPerThreadgroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Both phases over all 8 slots.
    func encode(commandBuffer: MTLCommandBuffer, blob: Qwen4IQExpertBlob,
                routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                routedBlobs: [MTLBuffer],
                x: MTLBuffer, xOffset: Int = 0,
                acts: MTLBuffer, actsOffset: Int = 0,
                routingWeights: MTLBuffer, routingWeightsOffset: Int = 0,
                y: MTLBuffer, yOffset: Int = 0,
                d: UInt32 = UInt32(Qwen4ExpertLayout.hidden),
                accumulate: Bool = false) {
        let offsets = Qwen4MoEIQOffsets(blob)
        encodePhase1(commandBuffer: commandBuffer, type: blob.gateUp,
                     routedArgBuffer: routedArgBuffer, routedArgOffset: routedArgOffset,
                     routedBlobs: routedBlobs, offsets: offsets,
                     x: x, xOffset: xOffset, acts: acts, actsOffset: actsOffset,
                     d: d, f: UInt32(Self.downRowLength), slotCount: UInt32(Self.maxSlots))
        encodePhase2(commandBuffer: commandBuffer, type: blob.down,
                     routedArgBuffer: routedArgBuffer, routedArgOffset: routedArgOffset,
                     routedBlobs: routedBlobs, offsets: offsets,
                     acts: acts, actsOffset: actsOffset,
                     routingWeights: routingWeights, routingWeightsOffset: routingWeightsOffset,
                     y: y, yOffset: yOffset, d: d, accumulate: accumulate)
    }

    // MARK: Prefill

    /// Multi-token routed experts for one tile of up to 8 experts, with the
    /// assignment lists of `Qwen4RoutedExperts.encodePrefill` (slot-major;
    /// `y` is accumulated into in a fixed order). The simple version: every
    /// row is decoded again per token, about one decode GEMV per token and
    /// expert. `f` is 512.
    func encodePrefill(commandBuffer: MTLCommandBuffer, blob: Qwen4IQExpertBlob,
                       routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                       routedBlobs: [MTLBuffer],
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
        let offsets = Qwen4MoEIQOffsets(blob)
        precondition(routedBlobs.count == Self.maxSlots)
        validatePhase1(offsets: offsets, d: d, f: f, xOffset: xOffset, actsOffset: actsOffset, acts: acts)
        precondition(actsOffset % 16 == 0 && acts.length - actsOffset >= assignmentCount * Int(f) * 4)
        precondition(slotStart.length >= 32 && slotCount.length >= 32)
        precondition(assignToken.length >= assignmentCount * 4
                     && assignWeight.length >= assignmentCount * 4)
        precondition(yOffset % 4 == 0)
        var o = offsets, dd = d, ff = f, maxCount = maxSlotCount

        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(pipeline(.prefill_phase1, blob.gateUp))
            encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
            for b in routedBlobs { encoder.useResource(b, usage: .read) }
            encoder.setBytes(&o, length: MemoryLayout<Qwen4MoEIQOffsets>.stride, index: 1)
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
            encoder.setComputePipelineState(pipeline(.prefill_phase2, blob.down))
            encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
            for b in routedBlobs { encoder.useResource(b, usage: .read) }
            encoder.setBytes(&o, length: MemoryLayout<Qwen4MoEIQOffsets>.stride, index: 1)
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

    private func validatePhase1(offsets: Qwen4MoEIQOffsets, d: UInt32, f: UInt32,
                                xOffset: Int, actsOffset: Int, acts: MTLBuffer) {
        precondition(d % 1024 == 0 && f % 256 == 0)
        precondition(offsets.gateOff % 2 == 0 && offsets.upOff % 2 == 0)
        precondition(xOffset % 16 == 0 && actsOffset % 4 == 0)
        precondition(acts.length - actsOffset >= Self.maxSlots * Int(f) * 4)
    }
}
