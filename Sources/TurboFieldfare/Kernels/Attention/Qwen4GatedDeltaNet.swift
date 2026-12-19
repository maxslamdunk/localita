import Foundation
import Metal

/// Fixed Gated DeltaNet dimensions of Qwen4-35B-A3B (docs/QWEN4_PORT.md).
/// The kernels in `qwen4_deltanet.metal` hard-code the same numbers.
enum Qwen4DeltaNetDims {
    static let numKeyHeads = 16
    static let numValueHeads = 32
    static let headDim = 128
    /// q 2048 | k 2048 | v 4096.
    static let keyDim = numKeyHeads * headDim            // 2048
    static let valueDim = numValueHeads * headDim        // 4096
    static let qkvDim = 2 * keyDim + valueDim            // 8192
    static let convKernel = 4
    static let convHistory = convKernel - 1              // 3
    static let rmsEps: Float = 1e-6

    /// FP16 `[3, 8192]`, oldest input first.
    static let convStateBytes = convHistory * qkvDim * MemoryLayout<Float16>.size        // 49,152
    /// FP32 `[32, 128, 128]` as `S[vHead][k][v]`.
    static let recurrentStateBytes = numValueHeads * headDim * headDim * MemoryLayout<Float>.size  // 2,097,152
}

enum Qwen4DeltaNetError: Error {
    case allocationFailed(String)
}

/// Swift wrapper for the three `qwen4_deltanet_*` kernels: the Gated DeltaNet
/// mixer core between the four input projections and `out_proj`.
///
/// For T tokens (decode is T = 1, prefill any T ≥ 1), in one compute encoder:
///
///   1. `qwen4_deltanet_conv`: causal depthwise conv (kernel 4) + SiLU over
///      the 8192 qkv channels, carrying the conv state; L2 norm of each q and
///      k head (`x * rsqrt(sum x² + 1e-6)`), then `q *= 1/sqrt(128)`.
///   2. `qwen4_deltanet_recurrent`: `beta = sigmoid(b)`,
///      `g = -exp(A_log) * softplus(a + dt_bias)`, and the gated delta rule
///      over the FP32 state, sequential in time with the state in registers.
///   3. `qwen4_deltanet_gated_norm`: `o = rms(o) * norm.weight * sigmoid(z)`
///      per v head, written as FP16.
///
/// Buffer formats (row-major, token-major):
///
///   qkv  [T, 8192] FP16   in_proj_qkv output, before the conv
///   z    [T, 4096] FP16   in_proj_z output
///   a, b [T, 32]   FP16   in_proj_a / in_proj_b outputs
///   out  [T, 4096] FP16   gated-norm output, the input to out_proj
///
/// Nothing per token depends on T, so `encode(tokenCount: T)` is bitwise
/// equal to T calls with `tokenCount: 1` (tested).
///
/// The wrapper binds `state` and `scratch` for the lifetime of the command
/// buffer: neither may be reused by another in-flight command buffer for a
/// different sequence until this one completes.
final class Qwen4GatedDeltaNet {
    static let convKernelName = "qwen4_deltanet_conv"
    static let recurrentKernelName = "qwen4_deltanet_recurrent"
    static let gatedNormKernelName = "qwen4_deltanet_gated_norm"
    /// Format 2.0 instantiations: F32 `ssm_a`, `dt_bias` and norm weight, tiled
    /// value heads (key head j % 16).
    static let recurrentV2KernelName = "qwen4_deltanet_recurrent_v2"
    static let gatedNormV2KernelName = "qwen4_deltanet_gated_norm_v2"

    /// Shader module name and bundle subdirectory, for `MetalContext`.
    static let shaderModule = "qwen4_deltanet"
    static let shaderSubdirectory = "Metal/Attention"

    private let convPSO: MTLComputePipelineState
    private let recurrentPSO: MTLComputePipelineState
    private let gatedNormPSO: MTLComputePipelineState

    /// `format` picks the recurrent and gated-norm instantiations: 1.x
    /// (BF16 `A_log`, grouped heads) or 2.0 (F32 `ssm_a`, tiled heads).
    init(context: MetalContext, format: Qwen4WeightFormat = .mlx) throws {
        let recurrentName = format == .mlx ? Self.recurrentKernelName : Self.recurrentV2KernelName
        let gatedNormName = format == .mlx ? Self.gatedNormKernelName : Self.gatedNormV2KernelName
        if context.library.functionNames.contains(Self.convKernelName) {
            convPSO = try context.pipeline(Self.convKernelName)
            recurrentPSO = try context.pipeline(recurrentName)
            gatedNormPSO = try context.pipeline(gatedNormName)
        } else {
            // Transitional: `MetalContext.shaderModules` does not list
            // `qwen4_deltanet` yet, so compile the module on its own. Once the
            // integrator adds it (module "qwen4_deltanet", subdirectory
            // "Metal/Attention"), the branch above is taken and this goes.
            let library = try Self.privateLibrary(device: context.device)
            func make(_ name: String) throws -> MTLComputePipelineState {
                guard let fn = library.makeFunction(name: name) else {
                    throw MetalError.missingFunction(name)
                }
                return try context.device.makeComputePipelineState(function: fn)
            }
            convPSO = try make(Self.convKernelName)
            recurrentPSO = try make(recurrentName)
            gatedNormPSO = try make(gatedNormName)
        }
        for pso in [convPSO, recurrentPSO, gatedNormPSO] {
            // simd_shuffle / simd_sum layouts assume 32-lane simdgroups and
            // 128-thread threadgroups.
            precondition(pso.threadExecutionWidth == 32,
                         "qwen4_deltanet assumes 32-lane simdgroups")
            precondition(pso.maxTotalThreadsPerThreadgroup >= 128,
                         "qwen4_deltanet needs 128-thread threadgroups")
        }
    }

    /// Encodes the mixer core for `tokenCount` tokens in its own compute
    /// encoder. `layer` selects the layer's slice of `state`.
    func encode(commandBuffer: MTLCommandBuffer,
                tokenCount: Int,
                qkv: MTLBuffer, qkvOffset: Int = 0,
                z: MTLBuffer, zOffset: Int = 0,
                a: MTLBuffer, aOffset: Int = 0,
                b: MTLBuffer, bOffset: Int = 0,
                weights: Qwen4DeltaNetWeights,
                state: Qwen4DeltaNetState,
                layer: Int,
                scratch: Qwen4DeltaNetScratch,
                out: MTLBuffer, outOffset: Int = 0) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        encode(encoder: enc, tokenCount: tokenCount,
               qkv: qkv, qkvOffset: qkvOffset,
               z: z, zOffset: zOffset,
               a: a, aOffset: aOffset,
               b: b, bOffset: bOffset,
               weights: weights, state: state, layer: layer,
               scratch: scratch, out: out, outOffset: outOffset)
        enc.endEncoding()
    }

    /// Same, into a caller-owned serial compute encoder. The three dispatches
    /// depend on each other; a serial encoder orders them.
    func encode(encoder enc: MTLComputeCommandEncoder,
                tokenCount: Int,
                qkv: MTLBuffer, qkvOffset: Int = 0,
                z: MTLBuffer, zOffset: Int = 0,
                a: MTLBuffer, aOffset: Int = 0,
                b: MTLBuffer, bOffset: Int = 0,
                weights: Qwen4DeltaNetWeights,
                state: Qwen4DeltaNetState,
                layer: Int,
                scratch: Qwen4DeltaNetScratch,
                out: MTLBuffer, outOffset: Int = 0) {
        precondition(tokenCount >= 1, "tokenCount must be at least 1")
        precondition(tokenCount <= scratch.maxTokens,
                     "tokenCount \(tokenCount) exceeds scratch capacity \(scratch.maxTokens)")
        precondition(layer >= 0 && layer < state.layerCount, "layer out of range")
        precondition(qkvOffset >= 0 && zOffset >= 0 && aOffset >= 0
                     && bOffset >= 0 && outOffset >= 0,
                     "buffer offsets must be non-negative")

        let d = Qwen4DeltaNetDims.self
        var nTokens = UInt32(tokenCount)
        var eps = d.rmsEps

        // 1. Conv + SiLU + q/k L2 norm: 64 threadgroups (one per 128-channel head).
        enc.setComputePipelineState(convPSO)
        enc.setBuffer(qkv, offset: qkvOffset, index: 0)
        enc.setBuffer(weights.convWeight, offset: weights.convWeightOffset, index: 1)
        enc.setBuffer(state.convState, offset: state.convStateOffset(layer: layer), index: 2)
        enc.setBuffer(scratch.convOut, offset: 0, index: 3)
        enc.setBytes(&nTokens, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: d.qkvDim / d.headDim, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: d.headDim, height: 1, depth: 1))

        // 2. Recurrent update: (4 v tiles of 32, 32 v heads) threadgroups.
        enc.setComputePipelineState(recurrentPSO)
        enc.setBuffer(scratch.convOut, offset: 0, index: 0)
        enc.setBuffer(a, offset: aOffset, index: 1)
        enc.setBuffer(b, offset: bOffset, index: 2)
        enc.setBuffer(weights.aLog, offset: weights.aLogOffset, index: 3)
        enc.setBuffer(weights.dtBias, offset: weights.dtBiasOffset, index: 4)
        enc.setBuffer(state.recurrentState,
                      offset: state.recurrentStateOffset(layer: layer), index: 5)
        enc.setBuffer(scratch.coreOut, offset: 0, index: 6)
        enc.setBytes(&nTokens, length: MemoryLayout<UInt32>.size, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: d.headDim / 32, height: d.numValueHeads, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // 3. Gated norm: (32 v heads, T) threadgroups.
        enc.setComputePipelineState(gatedNormPSO)
        enc.setBuffer(scratch.coreOut, offset: 0, index: 0)
        enc.setBuffer(z, offset: zOffset, index: 1)
        enc.setBuffer(weights.normWeight, offset: weights.normWeightOffset, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        enc.setBytes(&eps, length: MemoryLayout<Float>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: d.numValueHeads, height: tokenCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: d.headDim, height: 1, depth: 1))
    }

    // MARK: - Transitional private library

    private static let libraryLock = NSLock()
    private static nonisolated(unsafe) var libraryCache: [UInt64: MTLLibrary] = [:]

    private static func privateLibrary(device: MTLDevice) throws -> MTLLibrary {
        libraryLock.lock()
        defer { libraryLock.unlock() }
        if let cached = libraryCache[device.registryID] { return cached }
        guard let url = Bundle.module.url(forResource: shaderModule, withExtension: "metal",
                                          subdirectory: shaderSubdirectory) else {
            throw MetalError.missingShaderResource(shaderModule)
        }
        let src = try String(contentsOf: url, encoding: .utf8)
        let opts = MTLCompileOptions()
        opts.languageVersion = .version4_0
        do {
            let library = try device.makeLibrary(source: src, options: opts)
            libraryCache[device.registryID] = library
            return library
        } catch {
            throw MetalError.libraryCompileFailed("\(error)")
        }
    }
}

/// Per-layer BF16 parameters of one Gated DeltaNet layer. Offsets let the
/// caller point into the mmapped `model_weights.bin` buffer.
///
///   convWeight [8192, 4] BF16 (`conv1d.weight` `[8192, 4, 1]`, w[ch, i])
///   aLog       [32]      BF16
///   dtBias     [32]      BF16
///   normWeight [128]     BF16 (`linear_attn.norm.weight`, used as is)
struct Qwen4DeltaNetWeights {
    var convWeight: MTLBuffer
    var convWeightOffset: Int = 0
    var aLog: MTLBuffer
    var aLogOffset: Int = 0
    var dtBias: MTLBuffer
    var dtBiasOffset: Int = 0
    var normWeight: MTLBuffer
    var normWeightOffset: Int = 0
}

/// Conv and recurrent state for `layerCount` Gated DeltaNet layers, one
/// shared-storage buffer each, layer-major.
///
///   convState      FP16 [layer][3][8192]: the previous 3 qkv inputs, oldest
///                  first (mlx `cache[0]` order). Inputs are FP16, so exact.
///   recurrentState FP32 [layer][32][128][128]: S[vHead][k][v], v contiguous
///                  (transformers' layout; mlx keeps [vHead][v][k]).
///
/// Zero at creation. 30 layers take 61.4 MiB.
final class Qwen4DeltaNetState {
    let layerCount: Int
    let convState: MTLBuffer
    let recurrentState: MTLBuffer

    init(device: MTLDevice, layerCount: Int) throws {
        precondition(layerCount >= 1, "layerCount must be at least 1")
        self.layerCount = layerCount
        guard let conv = device.makeBuffer(length: layerCount * Qwen4DeltaNetDims.convStateBytes,
                                           options: .storageModeShared),
              let rec = device.makeBuffer(length: layerCount * Qwen4DeltaNetDims.recurrentStateBytes,
                                          options: .storageModeShared) else {
            throw Qwen4DeltaNetError.allocationFailed("Qwen4DeltaNetState")
        }
        conv.label = "qwen4.deltanet.convState"
        rec.label = "qwen4.deltanet.recurrentState"
        self.convState = conv
        self.recurrentState = rec
        reset()
    }

    func convStateOffset(layer: Int) -> Int {
        layer * Qwen4DeltaNetDims.convStateBytes
    }

    func recurrentStateOffset(layer: Int) -> Int {
        layer * Qwen4DeltaNetDims.recurrentStateBytes
    }

    /// Zeroes every layer from the CPU. Only when no command buffer that
    /// binds this state is in flight.
    func reset() {
        memset(convState.contents(), 0, convState.length)
        memset(recurrentState.contents(), 0, recurrentState.length)
    }

    /// Zeroes every layer on the GPU timeline, ordered after earlier work in
    /// `commandBuffer`.
    func encodeReset(commandBuffer: MTLCommandBuffer) {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        blit.fill(buffer: convState, range: 0..<convState.length, value: 0)
        blit.fill(buffer: recurrentState, range: 0..<recurrentState.length, value: 0)
        blit.endEncoding()
    }
}

/// Transient FP32 buffers for up to `maxTokens` tokens, shareable across
/// layers (each encode overwrites them).
///
///   convOut [T, 8192] FP32: q (L2-normed, × 1/sqrt(128)) | k (L2-normed) | v
///   coreOut [T, 4096] FP32: delta-rule output before the gated norm
///
/// 48 KiB per token: 48 KiB at decode, 48 MiB at a 1024-token chunk.
final class Qwen4DeltaNetScratch {
    let maxTokens: Int
    let convOut: MTLBuffer
    let coreOut: MTLBuffer

    init(device: MTLDevice, maxTokens: Int) throws {
        precondition(maxTokens >= 1, "maxTokens must be at least 1")
        self.maxTokens = maxTokens
        let f = MemoryLayout<Float>.size
        guard let c = device.makeBuffer(length: maxTokens * Qwen4DeltaNetDims.qkvDim * f,
                                        options: .storageModeShared),
              let o = device.makeBuffer(length: maxTokens * Qwen4DeltaNetDims.valueDim * f,
                                        options: .storageModeShared) else {
            throw Qwen4DeltaNetError.allocationFailed("Qwen4DeltaNetScratch")
        }
        c.label = "qwen4.deltanet.convOut"
        o.label = "qwen4.deltanet.coreOut"
        self.convOut = c
        self.coreOut = o
    }
}
