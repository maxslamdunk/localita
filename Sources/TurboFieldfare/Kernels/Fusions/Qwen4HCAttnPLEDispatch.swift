import Metal

/// Dispatch-size helpers shared by `Qwen4HyperConnection`, `Qwen4FullAttention`
/// and `Qwen4PLE`.
enum Qwen4HCAttnPLEDispatch {
    /// 1-D dispatch of `count` threads in groups of up to 256.
    static func threads(_ encoder: MTLComputeCommandEncoder,
                        _ pso: MTLComputePipelineState,
                        count: Int) {
        let width = min(256, pso.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// `groups` threadgroups of up to 256 threads (whole SIMD groups).
    static func groups(_ encoder: MTLComputeCommandEncoder,
                       _ pso: MTLComputePipelineState,
                       groups: Int) {
        let width = min(256, pso.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }
}
