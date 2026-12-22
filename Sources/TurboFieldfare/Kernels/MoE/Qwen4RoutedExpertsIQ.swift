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

/// Decode-path routed experts for Qwen4-35B-A3B, stored as GGUF i-quants
/// (`Qwen4IQExpertBlob`): SwiGLU over the 8 selected experts, each in its own
/// slot buffer, reduced by the router weights, with one kernel per block
/// type. Gate/up use the layer's gate-up type, down its down type.
///
///     acts[k, f] = silu(gate_k[f] . x) * (up_k[f] . x)           (phase 1)
///     y[d] (+)= sum_k w_k * (down_k[d] . acts[k])                (phase 2)
///
/// Buffers (all FP32 except the blobs):
/// - `x`: `[d]` float, 16-byte-aligned offset.
/// - `acts`: `[8, f]` float scratch, 16-byte-aligned offset. Owned by the queued
///   command buffer until it completes.
/// - `routingWeights`: `[8]` float (the router's output, or a CPU-written
///   replacement). A slot whose weight is exactly 0 adds exactly 0.
/// - `y`: `[d]` float. With `accumulate` it is added to (for example after the
///   shared expert wrote it), otherwise overwritten.
/// - `routedBlobs`: 8 slot buffers, bound through an argument buffer as the
///   Gemma path does. The caller owns slot lifetime: a slot must not be re-read
///   into before the command buffer that binds it completes.
///
/// Constraints:
/// `d % 1024 == 0`, `f % 256 == 0` for phase 1 and `f == 512` for phase 2,
/// every part offset even (blocks are 2-byte aligned; the kernels read nothing
/// wider than `ushort`), each blob at offset 0 of its slot buffer.
///
/// Prefill (many tokens a tile) runs on the matrix units, `encodePrefill`.
final class Qwen4RoutedExpertsIQ {
    static let maxSlots = 8
    static let downRowLength = 512
    static let downRowsPerThreadgroup = 8

    private enum Kernel: String, CaseIterable {
        case phase1, phase1_subset, phase2
    }

    private let context: MetalContext
    private let argumentEncoder: MTLArgumentEncoder
    /// The prefill pipelines by function name, all twelve or none.
    private let prefillPipelines: [String: MTLComputePipelineState]
    /// Why `prefillPipelines` is empty, if it is.
    let prefillUnavailableReason: String?

    /// Builds the 18 decode pipelines into the context's cache, so a later
    /// lookup cannot fail, and the 12 prefill pipelines if this device has
    /// MSL 4 tensor ops. Without them, decode works and every prefill call
    /// throws `Qwen4IQPrefillError.matrixUnitsUnavailable`: there is no
    /// slower prefill to fall back to.
    init(context: MetalContext) throws {
        self.context = context
        for type in Qwen4IQExpertType.allCases {
            for kernel in Kernel.allCases {
                _ = try context.pipeline(Self.name(kernel, type))
            }
        }
        let names = Qwen4IQExpertType.allCases.flatMap {
            [Self.prefillGateUpName($0), Self.prefillDownName($0)]
        }
        let missing = names.filter { !context.library.functionNames.contains($0) }
        if missing.isEmpty {
            // A device can have the functions and still not build them: a
            // virtual machine's GPU compiler refuses tensor ops at this step.
            var built: [String: MTLComputePipelineState] = [:]
            var failure: String?
            for name in names where failure == nil {
                do { built[name] = try context.pipeline(name) } catch { failure = "\(name): \(error)" }
            }
            prefillPipelines = failure == nil ? built : [:]
            prefillUnavailableReason = failure.map {
                "\(context.device.name) cannot build the MSL 4 tensor ops pipelines (\($0))"
            }
        } else {
            prefillPipelines = [:]
            prefillUnavailableReason = "\(context.device.name) has no MSL 4 tensor ops "
                + "(missing \(missing.joined(separator: ", ")))"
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

    /// Pairs per pair-tile (`kQwen4IQMppPairs`).
    static let prefillPairsPerTile = 32
    /// Gate/up rows a threadgroup, and the activation scale block.
    static let prefillGateUpRows = 64
    /// Output rows a down threadgroup: must equal `QWEN4_IQ_MPP_DOWN_ROWS`.
    static let prefillDownRows = 64

    static func prefillGateUpName(_ type: Qwen4IQExpertType) -> String {
        "qwen4_moe_iq_mpp_gate_up_\(type.kernelSuffix)"
    }

    static func prefillDownName(_ type: Qwen4IQExpertType) -> String {
        "qwen4_moe_iq_mpp_down_\(type.kernelSuffix)"
    }

    /// Whether this device can prefill at all.
    var prefillAvailable: Bool { prefillUnavailableReason == nil }

    /// Throws unless the matrix-unit prefill pipelines exist on this device.
    func requirePrefill() throws {
        if let reason = prefillUnavailableReason {
            throw Qwen4IQPrefillError.matrixUnitsUnavailable(reason)
        }
    }

    /// The prefill pipelines a layer of this blob layout runs, by function
    /// name. Throws if they do not exist (no fallback).
    func prefillSelection(for blob: Qwen4IQExpertBlob) throws
        -> (gateUp: String, down: String) {
        let names = (gateUp: Self.prefillGateUpName(blob.gateUp), down: Self.prefillDownName(blob.down))
        try requirePrefill()
        guard prefillPipelines[names.gateUp] != nil, prefillPipelines[names.down] != nil else {
            throw Qwen4IQPrefillError.matrixUnitsUnavailable("no \(names.gateUp) / \(names.down)")
        }
        return names
    }

    /// Bytes of the activation buffer prefill needs for `maxAssignments`
    /// pairs: FP16 activations `[A, f]`, then FP32 scales `[A, f / 64]`.
    static func prefillActsBytes(maxAssignments: Int, f: Int = downRowLength) -> Int {
        maxAssignments * f * 2 + maxAssignments * (f / prefillGateUpRows) * 4
    }

    /// Routed experts over many tokens for one tile of up to 8 experts, on
    /// the matrix units (`qwen4_moe_iq_mpp.metal`):
    ///
    ///     y[tok] += sum over the tile's pairs (tok, w, slot) of
    ///               w * down_slot . (silu(gate_slot . x[tok]) * (up_slot . x[tok]))
    ///
    /// `x16` is FP16 `[T, d]`; `y` FP32 `[T, d]`, added to in slot order
    /// (deterministic). `lists` holds the tile's pairs, filled by the caller.
    /// `acts` takes `prefillActsBytes(maxAssignments: lists.maxAssignments)`.
    /// Throws if this device cannot run the kernels or the shape is not one
    /// they cover; never falls back.
    func encodePrefill(commandBuffer: MTLCommandBuffer, blob: Qwen4IQExpertBlob,
                       routedArgBuffer: MTLBuffer, routedArgOffset: Int = 0,
                       routedBlobs: [MTLBuffer],
                       x16: MTLBuffer, xOffset: Int = 0,
                       lists: Qwen4IQPrefillLists,
                       acts: MTLBuffer, actsOffset: Int = 0,
                       y: MTLBuffer, yOffset: Int = 0,
                       d: UInt32 = UInt32(Qwen4ExpertLayout.hidden)) throws {
        let names = try prefillSelection(for: blob)
        guard lists.tileCount > 0 else { return }
        let f = Self.downRowLength
        let offsets = Qwen4MoEIQOffsets(blob)
        let D = Int(d)
        guard D % 256 == 0, D % Self.prefillDownRows == 0, D > 0 else {
            throw Qwen4IQPrefillError.unsupportedShape("d = \(D) (needs a multiple of 256)")
        }
        guard offsets.gateOff % 2 == 0, offsets.upOff % 2 == 0, offsets.downOff % 2 == 0 else {
            throw Qwen4IQPrefillError.unsupportedShape("odd part offset \(offsets)")
        }
        guard routedBlobs.count == Self.maxSlots else {
            throw Qwen4IQPrefillError.unsupportedShape("\(routedBlobs.count) blobs (needs 8)")
        }
        let scalesOffset = actsOffset + lists.maxAssignments * f * 2
        guard xOffset % 16 == 0, actsOffset % 16 == 0, yOffset % 4 == 0,
              acts.length - actsOffset >= Self.prefillActsBytes(maxAssignments: lists.maxAssignments),
              y.length - yOffset >= D * 4 else {
            throw Qwen4IQPrefillError.unsupportedShape("misaligned or short buffer")
        }
        guard let gateUp = prefillPipelines[names.gateUp], let down = prefillPipelines[names.down],
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw Qwen4IQPrefillError.matrixUnitsUnavailable("no encoder")
        }
        var o = offsets
        var p = (UInt32(D), UInt32(f), UInt32(lists.tileCount), UInt32(0))
        encoder.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        for b in routedBlobs { encoder.useResource(b, usage: .read) }
        encoder.setBytes(&o, length: MemoryLayout<Qwen4MoEIQOffsets>.stride, index: 1)

        encoder.setComputePipelineState(gateUp)
        encoder.setBuffer(x16, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        encoder.setBuffer(acts, offset: scalesOffset, index: 4)
        encoder.setBuffer(lists.tiles, offset: 0, index: 5)
        encoder.setBuffer(lists.assignToken, offset: 0, index: 6)
        encoder.setBytes(&p, length: 16, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: f / Self.prefillGateUpRows, height: lists.tileCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // A serial encoder: the down dispatch starts after gate/up finishes.
        encoder.setComputePipelineState(down)
        encoder.setBuffer(acts, offset: actsOffset, index: 2)
        encoder.setBuffer(acts, offset: scalesOffset, index: 3)
        encoder.setBuffer(lists.tiles, offset: 0, index: 4)
        encoder.setBuffer(lists.assignToken, offset: 0, index: 5)
        encoder.setBuffer(lists.assignWeight, offset: 0, index: 6)
        encoder.setBuffer(y, offset: yOffset, index: 7)
        encoder.setBytes(&p, length: 16, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: D / Self.prefillDownRows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
    }
    private func validatePhase1(offsets: Qwen4MoEIQOffsets, d: UInt32, f: UInt32,
                                xOffset: Int, actsOffset: Int, acts: MTLBuffer) {
        precondition(d % 1024 == 0 && f % 256 == 0)
        precondition(offsets.gateOff % 2 == 0 && offsets.upOff % 2 == 0)
        precondition(xOffset % 16 == 0 && actsOffset % 4 == 0)
        precondition(acts.length - actsOffset >= Self.maxSlots * Int(f) * 4)
    }
}

enum Qwen4IQPrefillError: Error, CustomStringConvertible {
    /// This device cannot run the matrix-unit prefill kernels.
    case matrixUnitsUnavailable(String)
    /// A shape or buffer the kernels do not cover.
    case unsupportedShape(String)

    var description: String {
        switch self {
        case .matrixUnitsUnavailable(let why):
            "Qwen4 routed prefill needs the matrix-unit kernels: \(why)"
        case .unsupportedShape(let why):
            "Qwen4 routed prefill does not cover this: \(why)"
        }
    }
}

/// The lists one prefill tile's kernels read: the tile's (token, weight)
/// pairs slot-major, and the pair-tiles of at most 32 pairs each slot's are
/// cut into (`Qwen4IQMppTile`). Shared storage, rewritten by `fill`; the
/// caller must not rewrite them while a command buffer that reads them is in
/// flight.
final class Qwen4IQPrefillLists {
    let maxAssignments: Int
    let assignToken: MTLBuffer
    let assignWeight: MTLBuffer
    let tiles: MTLBuffer
    private(set) var assignmentCount = 0
    private(set) var tileCount = 0

    /// Pair-tiles for `assignments` pairs over at most 8 slots, at most.
    static func maxTiles(assignments: Int) -> Int {
        assignments / Qwen4RoutedExpertsIQ.prefillPairsPerTile + Qwen4RoutedExpertsIQ.maxSlots
    }

    init(device: MTLDevice, maxAssignments: Int) throws {
        precondition(maxAssignments > 0)
        self.maxAssignments = maxAssignments
        guard let at = device.makeBuffer(length: maxAssignments * 4, options: .storageModeShared),
              let aw = device.makeBuffer(length: maxAssignments * 4, options: .storageModeShared),
              let t = device.makeBuffer(length: Self.maxTiles(assignments: maxAssignments) * 16,
                                        options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        assignToken = at
        assignWeight = aw
        tiles = t
    }

    /// Slot `s` (< 8) takes `slots[s]`'s pairs, in order. A token may appear
    /// at most once per slot.
    func fill(slots: [[(token: UInt32, weight: Float)]]) {
        precondition(slots.count <= Qwen4RoutedExpertsIQ.maxSlots)
        let total = slots.reduce(0) { $0 + $1.count }
        precondition(total <= maxAssignments, "\(total) pairs > \(maxAssignments)")
        let at = assignToken.contents().bindMemory(to: UInt32.self, capacity: maxAssignments)
        let aw = assignWeight.contents().bindMemory(to: Float.self, capacity: maxAssignments)
        let tl = tiles.contents().bindMemory(to: UInt32.self,
                                             capacity: Self.maxTiles(assignments: maxAssignments) * 4)
        let p = Qwen4RoutedExpertsIQ.prefillPairsPerTile
        var row = 0, tile = 0
        for (slot, list) in slots.enumerated() {
            var start = row
            for entry in list {
                at[row] = entry.token
                aw[row] = entry.weight
                row += 1
            }
            while start < row {
                let count = min(p, row - start)
                tl[4 * tile] = UInt32(slot)
                tl[4 * tile + 1] = UInt32(start)
                tl[4 * tile + 2] = UInt32(count)
                tl[4 * tile + 3] = 0
                tile += 1
                start += count
            }
        }
        assignmentCount = row
        tileCount = tile
    }
}
