#include <metal_stdlib>
using namespace metal;

// ============================================================================
// gpu_keepalive — keeps the GPU busy while the CPU reads experts.
//
// On the iPhone 17 the GPU slows down after a few milliseconds idle: the same
// routed-expert work took 160–206 µs back to back and about 650–830 µs after a
// 2–5 ms gap, and the CPU's wait for it went from about 350 µs to 1,500 µs
// (`results/benchmark-results-2026-12-06-ios-gpu-idle/`). Decode leaves the
// GPU idle during every layer's expert reads, so each layer's GPU work starts
// cold. One simdgroup spinning through the reads keeps it warm.
//
// The kernel loops until the CPU writes a nonzero `flag`, or `maxIters` runs
// out, and writes the iterations it ran to `out`. Metal does not promise that a
// running kernel sees a CPU write. On the iPhone 17 the `volatile` read sees the
// release once memory-moving work is committed after it, as decode's next
// buffer is; with nothing committed after it, never (`GPUKeepAliveTests`). An
// atomic relaxed load or atomic RMW did not see it even then. On the M1
// (Apple7) the release was never seen. The next buffer runs alongside the spin
// but completes after it, so `maxIters` bounds the stall. Decode therefore runs
// a chain of short spins (`GPUKeepAliveChain`), about 0.5 ms each: a missed
// release costs at most one of them.
// ============================================================================

kernel void gpu_keepalive_spin(
    device atomic_uint* flag     [[buffer(0)]],
    device uint*        out      [[buffer(1)]],
    constant uint&      maxIters [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    volatile device uint* f = (volatile device uint*)flag;
    uint i = 0;
    float acc = float(tid);
    for (; i < maxIters; ++i) {
        if (*f != 0u) break;
        // A little ALU work between reads, so the loop is not one memory
        // request after another.
        for (uint k = 0; k < 32u; ++k) acc = fma(acc, 0.9999f, 0.5f);
    }
    if (tid == 0) out[0] = i + (acc == -1.0f ? 1u : 0u);
}
