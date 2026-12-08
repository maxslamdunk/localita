import Foundation
import Metal
import Synchronization

/// Swift wrapper for `gpu_keepalive_spin` (`gpu_keepalive.metal`): one
/// simdgroup that keeps the GPU busy until the CPU calls `release()`, or its
/// iteration bound runs out.
///
/// Use, once per spin:
/// 1. `arm()` before encoding, with no spin of this instance in flight;
/// 2. `encode(commandBuffer:iterations:)`, then commit that buffer;
/// 3. `release()` when the CPU is about to commit the next real work;
/// 4. after the spin's buffer has completed, `lastIterations` says how long it
///    ran: its bound, if it did not see the release.
///
/// Decode runs it as a chain of short spins (`GPUKeepAliveChain`), because a
/// running spin does not reliably see the release.
///
/// The flag and the count are separate shared buffers. The CPU writes the flag
/// only while no spin reads it (arm) or to end the spin (release).
final class GPUKeepAlive: @unchecked Sendable {
    /// About 70 ns per iteration on the iPhone 17 (a 3 ms spin ran 43k), so
    /// 200k bounds a spin at about 14 ms.
    static let defaultMaxIterations: UInt32 = 200_000

    let maxIterations: UInt32
    private let pso: MTLComputePipelineState
    private let flag: MTLBuffer    // nonzero ends the spin
    private let count: MTLBuffer   // iterations the spin ran

    init(context: MetalContext, maxIterations: UInt32 = defaultMaxIterations) throws {
        precondition(maxIterations > 0)
        self.maxIterations = maxIterations
        pso = try context.pipeline("gpu_keepalive_spin")
        guard let flag = context.device.makeBuffer(length: 16, options: .storageModeShared),
              let count = context.device.makeBuffer(length: 16, options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        self.flag = flag
        self.count = count
    }

    private var flagWord: UnsafeMutablePointer<UInt32> {
        flag.contents().bindMemory(to: UInt32.self, capacity: 1)
    }
    private var countWord: UnsafeMutablePointer<UInt32> {
        count.contents().bindMemory(to: UInt32.self, capacity: 1)
    }

    /// Clears the flag and the count. Call only while no spin is in flight.
    func arm() {
        flagWord.pointee = 0
        countWord.pointee = 0
    }

    /// Ends the spin in flight, if any.
    func release() {
        flagWord.pointee = 1
        atomicMemoryFence(ordering: .sequentiallyConsistent)
    }

    /// Iterations the last completed spin ran.
    var lastIterations: UInt32 { countWord.pointee }

    /// Whether the last completed spin, encoded with the default bound, ran
    /// to it.
    var ranOut: Bool { lastIterations >= maxIterations }

    /// Encodes one spin of at most `iterations` (default `maxIterations`).
    func encode(commandBuffer: MTLCommandBuffer, iterations: UInt32? = nil) {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return }
        var maxIters = iterations ?? maxIterations
        enc.setComputePipelineState(pso)
        enc.setBuffer(flag, offset: 0, index: 0)
        enc.setBuffer(count, offset: 0, index: 1)
        enc.setBytes(&maxIters, length: 4, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
    }
}
