import Foundation
import Metal

/// The GGUF types of Qwen4's resident projections in ISTA's build. Raw values
/// are ggml's `enum ggml_type`. BF16 counts as a 16-value pseudo-block.
enum Qwen4GGUFTensorType: UInt32, CaseIterable, Sendable {
    case q8_0 = 8
    case q4K = 12
    case q5K = 13
    case q6K = 14
    case iq4xs = 23
    case bf16 = 30

    var blockValues: Int {
        switch self {
        case .q8_0: 32
        case .bf16: 16
        default: 256
        }
    }

    var blockBytes: Int {
        switch self {
        case .q8_0: 34
        case .q4K: 144
        case .q5K: 176
        case .q6K: 210
        case .iq4xs: 136
        case .bf16: 32
        }
    }

    /// The suffix of the type's kernels in `qwen4_gguf_linear.metal`.
    var kernelSuffix: String {
        switch self {
        case .q8_0: "q8_0"
        case .q4K: "q4k"
        case .q5K: "q5k"
        case .q6K: "q6k"
        case .iq4xs: "iq4xs"
        case .bf16: "bf16"
        }
    }

    func rowBytes(cols: Int) -> Int {
        precondition(cols % blockValues == 0)
        return cols / blockValues * blockBytes
    }
}

/// Mirrors `struct Qwen4GGUFLinearParams` in `qwen4_gguf_linear.metal`.
struct Qwen4GGUFLinearParams: Sendable, Equatable {
    var m: UInt32
    var n: UInt32
    var t: UInt32
    var xStride: UInt32
    var yStride: UInt32
    var rowBytes: UInt32
}

enum Qwen4GGUFLinearError: Error, CustomStringConvertible {
    case missingPipeline(String)
    case matrixUnitsUnavailable(String)
    case unsupportedShape(String)

    var description: String {
        switch self {
        case .missingPipeline(let s): "Qwen4 GGUF linear: no pipeline \(s)"
        case .matrixUnitsUnavailable(let s): "Qwen4 GGUF linear: prefill needs the matrix units: \(s)"
        case .unsupportedShape(let s): "Qwen4 GGUF linear: unsupported shape: \(s)"
        }
    }
}

/// Wrapper for `qwen4_gguf_linear.metal`: `y[t, r] = W · x[t]` for a GGUF
/// typed `W` of `m` rows by `n` columns, x and y FP16.
///
/// One token takes the GEMV (`qwen4_gguf_gemv_<s>`, or `qwen4_gguf_gemv16_<s>`
/// when `n < 512`); more than one takes the matrix units
/// (`qwen4_gguf_mpp_<s>`). There is no slower fallback: a missing pipeline,
/// a device without tensor ops (for t > 1) or a shape the kernels cannot
/// take throws. `Qwen4ForwardRunner` runs every format 2.0 projection here
/// and checks each one's selection at load.
final class Qwen4GGUFLinear {
    /// Columns per K step of the matrix-unit kernel (`QWEN4_GGUF_MPP_KS`).
    static let mppK = 64
    /// GEMV rows per threadgroup with 32 lanes per row (2 simdgroups x 4 rows).
    static let gemvRowsPerTG = 8

    enum Kernel: Equatable, Sendable {
        case gemv, gemv16, mpp
    }

    private let pipelines: [String: MTLComputePipelineState]
    /// Why the matrix-unit kernels are missing, if they are.
    let mppUnavailableReason: String?

    init(context: MetalContext) throws {
        var p: [String: MTLComputePipelineState] = [:]
        var missingMPP: [String] = []
        var buildFailure: String?
        for type in Qwen4GGUFTensorType.allCases {
            for kernel in [Kernel.gemv, .gemv16] {
                let name = Self.kernelName(kernel, type)
                p[name] = try context.pipeline(name)
            }
            let name = Self.kernelName(.mpp, type)
            // A device can have the function and still not build it: a virtual
            // machine's GPU compiler refuses tensor ops at this step.
            if context.library.functionNames.contains(name) {
                do { p[name] = try context.pipeline(name) } catch {
                    missingMPP.append(name)
                    buildFailure = buildFailure ?? "\(name): \(error)"
                }
            } else {
                missingMPP.append(name)
            }
        }
        pipelines = p
        mppUnavailableReason = missingMPP.isEmpty ? nil
            : "\(context.device.name) has no MSL 4 tensor ops (missing \(missingMPP.joined(separator: ", ")))"
                + (buildFailure.map { "; \($0)" } ?? "")
    }

    static func kernelName(_ kernel: Kernel, _ type: Qwen4GGUFTensorType) -> String {
        switch kernel {
        case .gemv: "qwen4_gguf_gemv_\(type.kernelSuffix)"
        case .gemv16: "qwen4_gguf_gemv16_\(type.kernelSuffix)"
        case .mpp: "qwen4_gguf_mpp_\(type.kernelSuffix)"
        }
    }

    /// The kernel a `t`-token product of `m x n` takes, or why it can take none.
    static func kernel(t: Int, m: Int, n: Int, type: Qwen4GGUFTensorType) throws -> Kernel {
        guard m > 0, t > 0, n % type.blockValues == 0, n % 16 == 0 else {
            throw Qwen4GGUFLinearError.unsupportedShape("\(type) m=\(m) n=\(n) t=\(t)")
        }
        if t == 1 { return n < 512 ? .gemv16 : .gemv }
        guard n % mppK == 0 else {
            throw Qwen4GGUFLinearError.unsupportedShape("\(type) n=\(n) is not a multiple of \(mppK) for t=\(t)")
        }
        return .mpp
    }

    /// The pipeline name a product selects on this device; throws where the
    /// device lacks it.
    func selection(t: Int, m: Int, n: Int, type: Qwen4GGUFTensorType) throws -> String {
        let name = Self.kernelName(try Self.kernel(t: t, m: m, n: n, type: type), type)
        guard pipelines[name] != nil else {
            if let reason = mppUnavailableReason { throw Qwen4GGUFLinearError.matrixUnitsUnavailable(reason) }
            throw Qwen4GGUFLinearError.missingPipeline(name)
        }
        return name
    }

    /// `y[t, r] = W · x[t]` in a compute encoder of its own on `commandBuffer`.
    /// Arguments as in `encode(encoder:...)`.
    func encode(commandBuffer: MTLCommandBuffer, type: Qwen4GGUFTensorType,
                weights: MTLBuffer, weightsOffset: Int = 0,
                x: MTLBuffer, xOffset: Int = 0,
                y: MTLBuffer, yOffset: Int = 0,
                m: Int, n: Int, t: Int,
                xStride: Int? = nil, yStride: Int? = nil) throws {
        // Validate before opening an encoder, so a throw leaves the buffer clean.
        _ = try validated(type: type, weightsOffset: weightsOffset, xOffset: xOffset, yOffset: yOffset,
                          m: m, n: n, t: t, xStride: xStride)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw Qwen4GGUFLinearError.missingPipeline("compute encoder")
        }
        defer { enc.endEncoding() }
        try encode(encoder: enc, type: type, weights: weights, weightsOffset: weightsOffset,
                   x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                   m: m, n: n, t: t, xStride: xStride, yStride: yStride)
    }

    /// `y[t, r] = W · x[t]` into an open compute encoder (sets its pipeline and
    /// buffers 0-3). `W` is `m` GGUF rows of `type.rowBytes(cols: n)` from
    /// `weightsOffset` (even: GGUF blocks are 2-byte aligned); a row range
    /// `[r0, r1)` of a fused tensor is `weightsOffset + r0 * rowBytes`,
    /// `m = r1 - r0`. `x` FP16 `[t, xStride]` (offset a multiple of 8 bytes,
    /// stride of 4 elements), `y` FP16 `[t, yStride]` (even offset); strides
    /// default to `n` and `m` and only matter for t > 1.
    func encode(encoder enc: MTLComputeCommandEncoder, type: Qwen4GGUFTensorType,
                weights: MTLBuffer, weightsOffset: Int = 0,
                x: MTLBuffer, xOffset: Int = 0,
                y: MTLBuffer, yOffset: Int = 0,
                m: Int, n: Int, t: Int,
                xStride: Int? = nil, yStride: Int? = nil) throws {
        let (kernel, pso) = try validated(type: type, weightsOffset: weightsOffset, xOffset: xOffset,
                                          yOffset: yOffset, m: m, n: n, t: t, xStride: xStride)
        var p = Qwen4GGUFLinearParams(m: UInt32(m), n: UInt32(n), t: UInt32(t),
                                      xStride: UInt32(xStride ?? n), yStride: UInt32(yStride ?? m),
                                      rowBytes: UInt32(type.rowBytes(cols: n)))
        enc.setComputePipelineState(pso)
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBuffer(y, offset: yOffset, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Qwen4GGUFLinearParams>.stride, index: 3)
        switch kernel {
        case .gemv, .gemv16:
            let rowsPerTG = kernel == .gemv ? Self.gemvRowsPerTG : 2 * Self.gemvRowsPerTG
            enc.dispatchThreadgroups(MTLSize(width: (m + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        case .mpp:
            enc.dispatchThreadgroups(MTLSize(width: (m + 63) / 64, height: (t + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: pso.threadExecutionWidth * 4,
                                                                    height: 1, depth: 1))
        }
    }

    private func validated(type: Qwen4GGUFTensorType, weightsOffset: Int, xOffset: Int, yOffset: Int,
                           m: Int, n: Int, t: Int, xStride: Int?) throws -> (Kernel, MTLComputePipelineState) {
        guard weightsOffset % 2 == 0, yOffset % 2 == 0, xOffset % 8 == 0, (xStride ?? n) % 4 == 0 else {
            throw Qwen4GGUFLinearError.unsupportedShape(
                "weights offset \(weightsOffset) and y offset \(yOffset) must be even, "
                + "x offset \(xOffset) and stride \(xStride ?? n) multiples of 8 bytes")
        }
        let kernel = try Self.kernel(t: t, m: m, n: n, type: type)
        let name = try selection(t: t, m: m, n: n, type: type)
        guard let pso = pipelines[name] else { throw Qwen4GGUFLinearError.missingPipeline(name) }
        return (kernel, pso)
    }
}
