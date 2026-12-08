import Testing
import Foundation
import Metal
@testable import TurboFieldfare

/// `gpu_keepalive_spin`: it has no math to compare against a reference, so
/// these check its contract with `GPUKeepAlive` and the decode runner. A spin
/// ends on the CPU's release, or at its bound, and says which.
@Suite(.serialized) struct GPUKeepAliveTests {
    /// A flag already set when the kernel starts ends it before one iteration.
    @Test func releasedFlagExitsAtOnce() throws {
        let ctx = try MetalContext()
        let spin = try GPUKeepAlive(context: ctx)
        spin.arm()
        spin.release()
        let cb = try #require(ctx.queue.makeCommandBuffer())
        spin.encode(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        #expect(spin.lastIterations == 0)
        #expect(!spin.ranOut)
    }

    /// With no release, the spin stops at its bound and reports that.
    @Test func unreleasedSpinRunsOut() throws {
        let ctx = try MetalContext()
        let spin = try GPUKeepAlive(context: ctx, maxIterations: 1_000)
        spin.arm()
        let cb = try #require(ctx.queue.makeCommandBuffer())
        spin.encode(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        #expect(spin.lastIterations == 1_000)
        #expect(spin.ranOut)
    }

    /// The case decode depends on, done as the runner does it: the spin runs;
    /// after 3 ms the CPU releases it and commits the next work, which moves
    /// memory.
    ///
    /// Metal does not promise that a running kernel sees a CPU write. On the
    /// iPhone 17 the spin saw the release only when memory-moving work was
    /// committed after it:
    ///
    /// - nothing committed after the release: 0 of 30;
    /// - a grid of compute that read nothing: 0 of 3;
    /// - a 1 MB copy: 3 of 4;
    /// - a 64 MB copy: 4 of 4;
    /// - 8 routed experts: 119 of 120.
    ///
    /// On the M1 (Apple7) it saw none, 0 of 8 even behind the 64 MB copy, so
    /// this runs on Apple10 only.
    ///
    /// (`results/benchmark-results-2026-12-06-ios-gpu-idle/`)
    ///
    /// The next buffer runs alongside the spin but completes only after it,
    /// so a missed release stalls the runner until the bound. Decode's next
    /// buffer moves tens of MB; this one copies 64 MB.
    @Test(.enabled(if: MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true))
    func releaseWhileRunningIsSeen() throws {
        let ctx = try MetalContext()
        let spin = try GPUKeepAlive(context: ctx)
        let size = 64 << 20
        let src = try #require(ctx.device.makeBuffer(length: size, options: .storageModePrivate))
        let dst = try #require(ctx.device.makeBuffer(length: size, options: .storageModePrivate))
        var seen = 0
        let runs = 8
        for _ in 0..<runs {
            spin.arm()
            let cb = try #require(ctx.queue.makeCommandBuffer())
            spin.encode(commandBuffer: cb)
            cb.commit()
            usleep(3_000)
            spin.release()
            let next = try #require(ctx.queue.makeCommandBuffer())
            let blit = try #require(next.makeBlitCommandEncoder())
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: size)
            blit.endEncoding()
            next.commit()
            next.waitUntilCompleted()
            cb.waitUntilCompleted()
            #expect(cb.status == .completed && next.status == .completed)
            if !spin.ranOut { seen += 1 }
        }
        // One miss is allowed: the 120-spin run had one.
        #expect(seen >= runs - 1, "\(seen) of \(runs) spins saw the release")
    }

    // MARK: GPUKeepAliveChain

    /// A window chains links while it is open, and the next work committed
    /// after `close()` completes. Works whether or not the GPU sees the
    /// release, so it runs on the Mac too.
    @Test func chainRunsLinksUntilClosed() throws {
        let ctx = try MetalContext()
        let chain = try GPUKeepAliveChain(context: ctx, linkIterations: 500)
        try chain.open()
        #expect(chain.inFlight)
        usleep(10_000)
        chain.close()
        let next = try #require(ctx.queue.makeCommandBuffer())
        let blit = try #require(next.makeBlitCommandEncoder())
        let buf = try #require(ctx.device.makeBuffer(length: 4096, options: .storageModePrivate))
        blit.fill(buffer: buf, range: 0..<4096, value: 0)
        blit.endEncoding()
        next.commit()
        next.waitUntilCompleted()
        #expect(next.status == .completed)
        let w = chain.drain()
        #expect(!chain.inFlight)
        // 500 iterations is tens of µs; 10 ms holds many links.
        #expect(w.links >= 2, "\(w.links) links in a 10 ms window")
    }

    /// With nothing committed after `close()`, the release is never seen
    /// (see above), so the window ends when its last link runs out: at most
    /// one link later, not the single spin's 14 ms bound.
    @Test func closedChainEndsWithinOneLink() throws {
        let ctx = try MetalContext()
        let chain = try GPUKeepAliveChain(context: ctx)
        for _ in 0..<3 {
            try chain.open()
            usleep(2_000)
            chain.close()
            let t0 = DispatchTime.now().uptimeNanoseconds
            let w = chain.drain()
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            #expect(w.links >= 1)
            #expect(ms < 10, "drain took \(ms) ms")
        }
    }
}
