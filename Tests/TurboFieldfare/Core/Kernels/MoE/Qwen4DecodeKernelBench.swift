import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// GPU timing of the Qwen4 decode kernels at their real shapes, one token.
/// Not a correctness test: it prints `[qwen4-bench]` lines and is skipped
/// unless `QWEN4_KERNEL_BENCH` is set (on the phone, pass
/// `TEST_RUNNER_QWEN4_KERNEL_BENCH=1` to `xcodebuild test`).
///
/// Each case encodes `iterations` repetitions into one command buffer and
/// divides its GPU time by them, median of `repeats` buffers. Weights rotate
/// through sets larger than the GPU's caches, as a real forward reads each
/// layer's weights once. Encoding goes through the production wrappers, so
/// every dispatch gets its own compute encoder, as in `Qwen4ForwardRunner`.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["QWEN4_KERNEL_BENCH"] != nil))
struct Qwen4DecodeKernelBench {
    static let repeats = 5

    struct GEMVSet {
        let w: MTLBuffer, s: MTLBuffer, b: MTLBuffer
        let m: Int, n: Int
        var bytes: Int { m * n + 2 * m * (n / 64) * 2 }
    }

    let context: MetalContext
    let device: MTLDevice

    init() throws {
        context = try MetalContext()
        device = context.device
    }

    func buffer(_ length: Int, fill: (UnsafeMutableRawPointer, Int) -> Void = { _, _ in }) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        fill(b.contents(), length)
        return b
    }

    func randomBytes(_ length: Int, seed: UInt64) throws -> MTLBuffer {
        try buffer(length) { p, n in
            var rng = SplitMix64(seed: seed)
            let words = p.bindMemory(to: UInt64.self, capacity: n / 8)
            for i in 0..<(n / 8) { words[i] = rng.next() }
        }
    }

    /// BF16 `value` repeated (scales 2^-7, biases 0).
    func bf16(_ count: Int, bits: UInt16) throws -> MTLBuffer {
        try buffer(count * 2) { p, _ in
            let h = p.bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count { h[i] = bits }
        }
    }

    func halfs(_ count: Int, seed: UInt64) throws -> MTLBuffer {
        try buffer(count * 2) { p, _ in
            var rng = SplitMix64(seed: seed)
            let h = p.bindMemory(to: Float16.self, capacity: count)
            for i in 0..<count { h[i] = Float16(rng.uniform(-1, 1)) }
        }
    }

    func floats(_ count: Int, seed: UInt64) throws -> MTLBuffer {
        try buffer(count * 4) { p, _ in
            var rng = SplitMix64(seed: seed)
            let f = p.bindMemory(to: Float.self, capacity: count)
            for i in 0..<count { f[i] = rng.uniform(-1, 1) }
        }
    }

    func gemvSets(m: Int, n: Int, count: Int, seed: UInt64) throws -> [GEMVSet] {
        try (0..<count).map { i in
            GEMVSet(w: try randomBytes(m * n, seed: seed &+ UInt64(i)),
                    s: try bf16(m * (n / 64), bits: 0x3C00),
                    b: try bf16(m * (n / 64), bits: 0),
                    m: m, n: n)
        }
    }

    /// Median GPU microseconds per iteration.
    func time(_ name: String, iterations: Int, bytesPerIteration: Int = 0,
              _ encode: (MTLCommandBuffer, Int) -> Void) throws -> Double {
        // Warm-up: pipelines, page tables.
        if let cb = context.queue.makeCommandBuffer() {
            encode(cb, 0)
            cb.commit()
            cb.waitUntilCompleted()
        }
        var samples: [Double] = []
        for _ in 0..<Self.repeats {
            let cb = try #require(context.queue.makeCommandBuffer())
            for i in 0..<iterations { encode(cb, i) }
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            samples.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(iterations))
        }
        samples.sort()
        let us = samples[samples.count / 2]
        var line = String(format: "[qwen4-bench] %@ us=%.2f min=%.2f max=%.2f",
                          name, us, samples.first!, samples.last!)
        if bytesPerIteration > 0 {
            line += String(format: " GB/s=%.1f MB=%.2f",
                           Double(bytesPerIteration) / (us * 1e-6) / 1e9,
                           Double(bytesPerIteration) / 1e6)
        }
        print(line)
        fflush(stdout)
        return us
    }

    @Test func dispatchOverhead() throws {
        let src = try halfs(2048, seed: 1)
        let dst = try buffer(2048 * 4)
        let pso = try context.pipeline("qwen4_f16_to_f32")
        var count: UInt32 = 2048
        let n = 400
        _ = try time("dispatch/own-encoder", iterations: n) { cb, _ in
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(src, offset: 0, index: 0)
            enc.setBuffer(dst, offset: 0, index: 1)
            enc.setBytes(&count, length: 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
        }
        for (label, type, barrier) in [("dispatch/one-encoder-serial", MTLDispatchType.serial, false),
                                       ("dispatch/one-encoder-concurrent-barrier", .concurrent, true),
                                       ("dispatch/one-encoder-concurrent-nobarrier", .concurrent, false)] {
            _ = try time(label, iterations: 1) { cb, _ in
                let enc = cb.makeComputeCommandEncoder(dispatchType: type)!
                enc.setComputePipelineState(pso)
                enc.setBuffer(src, offset: 0, index: 0)
                enc.setBuffer(dst, offset: 0, index: 1)
                enc.setBytes(&count, length: 4, index: 2)
                for _ in 0..<n {
                    enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    if barrier { enc.memoryBarrier(scope: .buffers) }
                }
                enc.endEncoding()
            }
            print("[qwen4-bench]   (\(label) is for \(n) dispatches; divide by \(n))")
            fflush(stdout)
        }
    }

    /// CPU-observed round trip of a small command buffer, as the runner does
    /// once per layer (commit, then wait for the router's output): wall time
    /// from commit to the CPU seeing it done, minus the buffer's GPU time.
    @Test func handoff() throws {
        let src = try halfs(2048, seed: 1)
        let dst = try buffer(2048 * 4)
        let pso = try context.pipeline("qwen4_f16_to_f32")
        var count: UInt32 = 2048
        let event = try #require(device.makeSharedEvent())
        var eventValue: UInt64 = 0
        func encodeWork(_ cb: MTLCommandBuffer) {
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(src, offset: 0, index: 0)
            enc.setBuffer(dst, offset: 0, index: 1)
            enc.setBytes(&count, length: 4, index: 2)
            for _ in 0..<20 {
                enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            enc.endEncoding()
        }
        func nowNanos() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
        let modes = ["wait", "spin-status", "handler-semaphore", "shared-event-spin"]
        for mode in modes {
            var walls: [Double] = [], gpus: [Double] = [], starts: [Double] = []
            for i in 0..<240 {
                let cb = try #require(context.queue.makeCommandBuffer())
                encodeWork(cb)
                let sem = DispatchSemaphore(value: 0)
                if mode == "handler-semaphore" { cb.addCompletedHandler { _ in sem.signal() } }
                if mode == "shared-event-spin" { eventValue += 1; cb.encodeSignalEvent(event, value: eventValue) }
                let t0 = nowNanos()
                cb.commit()
                switch mode {
                case "wait": cb.waitUntilCompleted()
                case "spin-status": while cb.status != .completed && cb.status != .error {}
                case "handler-semaphore": sem.wait()
                default: while event.signaledValue < eventValue {}
                }
                let wall = Double(nowNanos() - t0) / 1e3
                cb.waitUntilCompleted()
                if i >= 40 {   // skip warm-up
                    walls.append(wall)
                    gpus.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6)
                    starts.append(cb.gpuStartTime * 1e6 - Double(t0) / 1e3)
                }
                // A gap like the io phase, so the queue starts idle each time.
                usleep(2_000)
            }
            func med(_ a: [Double]) -> Double { a.sorted()[a.count / 2] }
            print(String(format: "[qwen4-bench] handoff/%@ wall_us=%.1f gpu_us=%.1f overhead_us=%.1f p90_wall_us=%.1f",
                         mode, med(walls), med(gpus), med(walls) - med(gpus),
                         walls.sorted()[walls.count * 9 / 10]))
            fflush(stdout)
        }
    }

    /// The same routed work, back to back or after an idle gap like the io
    /// phase: does the GPU run slower when it has just been idle?
    @Test func idleGapSlowdown() throws {
        let kernel = try Qwen4RoutedExperts(context: context)
        let blobStride = Qwen4ExpertLayout.stride()
        let set = try (0..<8).map { k in try randomBytes(blobStride, seed: UInt64(900 + k)) }
        let arg = try #require(kernel.makeRoutedArgumentBuffer(routedBlobs: set))
        let x = try floats(2048, seed: 7)
        let acts = try buffer(8 * 512 * 4)
        let w = try buffer(32)
        let y = try buffer(2048 * 4)
        for gapMicros in [0, 500, 2_000, 5_000] {
            var gpus: [Double] = []
            for i in 0..<120 {
                let cb = try #require(context.queue.makeCommandBuffer())
                kernel.encode(commandBuffer: cb, routedArgBuffer: arg, routedBlobs: set,
                              x: x, acts: acts, routingWeights: w, y: y)
                cb.commit()
                cb.waitUntilCompleted()
                if i >= 20 { gpus.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6) }
                if gapMicros > 0 { usleep(useconds_t(gapMicros)) }
            }
            gpus.sort()
            print(String(format: "[qwen4-bench] idle-gap/%dus routed_gpu_us median=%.1f p10=%.1f p90=%.1f",
                         gapMicros, gpus[gpus.count / 2], gpus[gpus.count / 10], gpus[gpus.count * 9 / 10]))
            fflush(stdout)
        }
    }

    static let spinSource = """
    #include <metal_stdlib>
    using namespace metal;
    // Keeps the GPU busy until the CPU sets *flag, or maxIters runs out.
    kernel void bench_keepalive_spin(device atomic_uint* flag [[buffer(0)]],
                                     device uint* out [[buffer(1)]],
                                     constant uint& maxIters [[buffer(2)]],
                                     uint tid [[thread_position_in_grid]]) {
        uint i = 0;
        float acc = float(tid);
        for (; i < maxIters; ++i) {
            if (atomic_load_explicit(flag, memory_order_relaxed) != 0u) break;
            for (uint k = 0; k < 32u; ++k) acc = fma(acc, 0.9999f, 0.5f);
        }
        if (tid == 0) out[0] = i + (acc == -1.0f ? 1u : 0u);
    }
    kernel void bench_keepalive_spin_rmw(device atomic_uint* flag [[buffer(0)]],
                                         device uint* out [[buffer(1)]],
                                         constant uint& maxIters [[buffer(2)]],
                                         uint tid [[thread_position_in_grid]]) {
        uint i = 0;
        float acc = float(tid);
        for (; i < maxIters; ++i) {
            if (atomic_fetch_or_explicit(flag, 0u, memory_order_relaxed) != 0u) break;
            for (uint k = 0; k < 32u; ++k) acc = fma(acc, 0.9999f, 0.5f);
        }
        if (tid == 0) out[0] = i + (acc == -1.0f ? 1u : 0u);
    }
    kernel void bench_keepalive_spin_volatile(device atomic_uint* flagA [[buffer(0)]],
                                              device uint* out [[buffer(1)]],
                                              constant uint& maxIters [[buffer(2)]],
                                              uint tid [[thread_position_in_grid]]) {
        volatile device uint* flag = (volatile device uint*)flagA;
        uint i = 0;
        float acc = float(tid);
        for (; i < maxIters; ++i) {
            if (*flag != 0u) break;
            for (uint k = 0; k < 32u; ++k) acc = fma(acc, 0.9999f, 0.5f);
        }
        if (tid == 0) out[0] = i + (acc == -1.0f ? 1u : 0u);
    }
    """

    /// A gap like one layer's io phase (3 ms) before routed work, four ways:
    /// idle; a one-threadgroup spinner on the GPU during the gap; the routed
    /// buffer committed before the gap and held by a shared event; both.
    /// Reports the CPU's wait from the end of the gap to the work being done,
    /// and the work's GPU time.
    @Test func keepAlive() throws {
        let lib = try device.makeLibrary(source: Self.spinSource, options: nil)
        let variant = ProcessInfo.processInfo.environment["QWEN4_SPIN_VARIANT"] ?? "rmw"
        let spinPSO = variant == "production" ? try context.pipeline("gpu_keepalive_spin")
            : try device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: variant == "load" ? "bench_keepalive_spin"
                                                    : "bench_keepalive_spin_\(variant)")))
        print("[qwen4-bench] keepalive variant=\(variant)")
        let flag = try buffer(16)
        let spinOut = try buffer(16)
        var maxIters: UInt32 = 50_000

        let kernel = try Qwen4RoutedExperts(context: context)
        let blobStride = Qwen4ExpertLayout.stride()
        let sets = 6
        var blobs: [[MTLBuffer]] = [], args: [MTLBuffer] = []
        for s in 0..<sets {
            let set = try (0..<8).map { k in try randomBytes(blobStride, seed: UInt64(700 + s * 8 + k)) }
            blobs.append(set)
            args.append(try #require(kernel.makeRoutedArgumentBuffer(routedBlobs: set)))
        }
        let x = try floats(2048, seed: 7)
        let acts = try buffer(8 * 512 * 4)
        let w = try buffer(32)
        let y = try buffer(2048 * 4)
        let event = try #require(device.makeSharedEvent())
        var eventValue: UInt64 = 0
        func nowNanos() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }

        for mode in ["idle", "spin", "spin+event"] {
            let spin = mode.hasPrefix("spin")
            let useEvent = mode.hasSuffix("event")
            var waits: [Double] = [], gpus: [Double] = [], spinIters: [Double] = []
            for i in 0..<140 {
                let flagPtr = flag.contents().bindMemory(to: UInt32.self, capacity: 1)
                var spinCB: MTLCommandBuffer?
                if spin {
                    flagPtr.pointee = 0
                    let cb = try #require(context.queue.makeCommandBuffer())
                    let enc = cb.makeComputeCommandEncoder()!
                    enc.setComputePipelineState(spinPSO)
                    enc.setBuffer(flag, offset: 0, index: 0)
                    enc.setBuffer(spinOut, offset: 0, index: 1)
                    enc.setBytes(&maxIters, length: 4, index: 2)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    enc.endEncoding()
                    cb.commit()
                    spinCB = cb
                }
                let work = try #require(context.queue.makeCommandBuffer())
                if useEvent {
                    eventValue += 1
                    work.encodeWaitForEvent(event, value: eventValue)
                }
                kernel.encode(commandBuffer: work, routedArgBuffer: args[i % sets], routedBlobs: blobs[i % sets],
                              x: x, acts: acts, routingWeights: w, y: y)
                if useEvent { work.commit() }

                usleep(3_000)   // the io phase

                let t0 = nowNanos()
                if spin { flagPtr.pointee = 1 }
                if useEvent { event.signaledValue = eventValue } else { work.commit() }
                work.waitUntilCompleted()
                let wait = Double(nowNanos() - t0) / 1e3
                spinCB?.waitUntilCompleted()
                if i >= 20 {
                    waits.append(wait)
                    gpus.append((work.gpuEndTime - work.gpuStartTime) * 1e6)
                    if spin { spinIters.append(Double(spinOut.contents().load(as: UInt32.self))) }
                }
                usleep(500)   // the next layer's own GPU work would go here
            }
            func med(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[a.count / 2] }
            func p90(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[a.count * 9 / 10] }
            print(String(format: "[qwen4-bench] keepalive/%@ cpu_wait_us median=%.1f p90=%.1f routed_gpu_us median=%.1f p90=%.1f spin_iters median=%.0f max=%.0f",
                         mode, med(waits), p90(waits), med(gpus), p90(gpus), med(spinIters), spinIters.max() ?? 0))
            fflush(stdout)
        }
    }

    @Test func routedExperts() throws {
        let kernel = try Qwen4RoutedExperts(context: context)
        let blobStride = Qwen4ExpertLayout.stride()
        let o = Qwen4ExpertLayout.offsets()
        let sets = 6
        var blobs: [[MTLBuffer]] = []
        var args: [MTLBuffer] = []
        for s in 0..<sets {
            let set = try (0..<8).map { k -> MTLBuffer in
                let b = try randomBytes(blobStride, seed: UInt64(100 + s * 8 + k))
                // Finite scales/biases: 2^-7 and 0.
                let p = b.contents()
                for off in stride(from: Int(o.gateSOff), to: Int(o.upWOff), by: 2) {
                    p.storeBytes(of: off < Int(o.gateBOff) ? UInt16(0x3C00) : 0, toByteOffset: off, as: UInt16.self)
                }
                for off in stride(from: Int(o.upSOff), to: Int(o.downWOff), by: 2) {
                    p.storeBytes(of: off < Int(o.upBOff) ? UInt16(0x3C00) : 0, toByteOffset: off, as: UInt16.self)
                }
                for off in stride(from: Int(o.downSOff), to: blobStride, by: 2) {
                    p.storeBytes(of: off < Int(o.downBOff) ? UInt16(0x3C00) : 0, toByteOffset: off, as: UInt16.self)
                }
                return b
            }
            blobs.append(set)
            args.append(try #require(kernel.makeRoutedArgumentBuffer(routedBlobs: set)))
        }
        let x = try floats(2048, seed: 7)
        let acts = try floats(8 * 512, seed: 8)
        let w = try buffer(32) { p, _ in
            let f = p.bindMemory(to: Float.self, capacity: 8)
            for i in 0..<8 { f[i] = 0.125 }
        }
        let y = try buffer(2048 * 4)
        let gateUpBytes = 8 * Int(o.downWOff)
        let downBytes = 8 * (blobStride - Int(o.downWOff))
        let n = 80
        _ = try time("routed/phase1", iterations: n, bytesPerIteration: gateUpBytes) { cb, i in
            kernel.encodePhase1(commandBuffer: cb, routedArgBuffer: args[i % sets], routedBlobs: blobs[i % sets],
                                offsets: o, x: x, acts: acts, d: 2048, f: 512, slotCount: 8)
        }
        _ = try time("routed/phase2", iterations: n, bytesPerIteration: downBytes) { cb, i in
            kernel.encodePhase2(commandBuffer: cb, routedArgBuffer: args[i % sets], routedBlobs: blobs[i % sets],
                                offsets: o, acts: acts, routingWeights: w, y: y, d: 2048, accumulate: false)
        }
        _ = try time("routed/both", iterations: n, bytesPerIteration: 8 * blobStride) { cb, i in
            kernel.encode(commandBuffer: cb, routedArgBuffer: args[i % sets], routedBlobs: blobs[i % sets],
                          x: x, acts: acts, routingWeights: w, y: y)
        }
    }

    @Test func gemvs() throws {
        let linear = try Qwen4Linear(context: context)
        func run(_ name: String, m: Int, n: Int, sets: Int, iterations: Int) throws {
            let ws = try gemvSets(m: m, n: n, count: sets, seed: UInt64(m * 31 + n))
            let x = try halfs(n, seed: 3)
            let y = try buffer(m * 2)
            _ = try time(name, iterations: iterations, bytesPerIteration: ws[0].bytes) { cb, i in
                let s = ws[i % sets]
                linear.encodeMatmul(commandBuffer: cb, weights: s.w, scales: s.s, biases: s.b,
                                    x: x, y: y, m: m, n: n, t: 1)
            }
        }
        try run("gemv/hc-down 260x8192", m: 260, n: 8192, sets: 24, iterations: 160)
        try run("gemv/hc-up 8192x256", m: 8192, n: 256, sets: 24, iterations: 160)
        try run("gemv/dn-qkv 8192x2048", m: 8192, n: 2048, sets: 8, iterations: 40)
        try run("gemv/dn-out 2048x4096", m: 2048, n: 4096, sets: 12, iterations: 80)
        try run("gemv/shared-gate 512x2048", m: 512, n: 2048, sets: 48, iterations: 320)
    }

    @Test func hyperConnection() throws {
        let hyper = try Qwen4HyperConnection(context: context)
        let linear = try Qwen4Linear(context: context)
        let sets = 24
        let downs = try gemvSets(m: 260, n: 8192, count: sets, seed: 11)
        let ups = try gemvSets(m: 8192, n: 256, count: sets, seed: 12)
        let norm = try bf16(8192, bits: 0x3F80)
        let x = try floats(8192, seed: 13)
        let n16 = try buffer(8192 * 2), invRms = try buffer(16)
        let d16 = try buffer(260 * 2), a16 = try buffer(256 * 2)
        let u16 = try buffer(8192 * 2), h16 = try buffer(2048 * 2), inj = try buffer(16)
        let bytes = downs[0].bytes + ups[0].bytes
        _ = try time("hc/full (norm, down, act, up, mix)", iterations: 160, bytesPerIteration: bytes) { cb, i in
            let dw = downs[i % sets], uw = ups[i % sets]
            hyper.encodeNorm(commandBuffer: cb, x: x, hcNorm: norm, n: n16, invRms: invRms, tokenCount: 1)
            linear.encodeMatmul(commandBuffer: cb, weights: dw.w, scales: dw.s, biases: dw.b,
                                x: n16, y: d16, m: 260, n: 8192, t: 1)
            hyper.encodeDownAct(commandBuffer: cb, d: d16, a: a16, tokenCount: 1, dStride: 260)
            linear.encodeMatmul(commandBuffer: cb, weights: uw.w, scales: uw.s, biases: uw.b,
                                x: a16, y: u16, m: 8192, n: 256, t: 1)
            hyper.encodeMix(commandBuffer: cb, x: x, hcNorm: norm, invRms: invRms, up: u16, d: d16,
                            h: h16, inject: inj, tokenCount: 1, dStride: 260)
        }
        _ = try time("hc/norm", iterations: 160) { cb, _ in
            hyper.encodeNorm(commandBuffer: cb, x: x, hcNorm: norm, n: n16, invRms: invRms, tokenCount: 1)
        }
        _ = try time("hc/mix", iterations: 160) { cb, _ in
            hyper.encodeMix(commandBuffer: cb, x: x, hcNorm: norm, invRms: invRms, up: u16, d: d16,
                            h: h16, inject: inj, tokenCount: 1, dStride: 260)
        }
    }
}
