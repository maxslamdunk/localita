import Foundation
import Metal
import Synchronization

/// Keeps the GPU busy through a window of CPU work, such as a decode layer's
/// expert reads, with a chain of short `GPUKeepAlive` spins.
///
/// - `open()` commits the first link; each link's completion handler commits
///   the next while the window is open.
/// - `close()`, right before the next real work is committed, ends the chain
///   and releases the link in flight.
/// - `drain()`, once that work has completed, waits for the last link and
///   returns the window's counts.
///
/// Why short links and not one spin until the release: Metal does not promise
/// that a running kernel sees a CPU write. On the iPhone 17 the release was
/// seen only while memory-moving work ran alongside the spin. In real decode
/// one long spin per layer sometimes ran to its 14 ms bound, three in a row,
/// 46 tokens into a run (2026-12-07). The next buffer completes only after the
/// spin, so each of those stalled the runner. A link that misses its release
/// now stalls it by at most the link's own length, about 0.5 ms, which the
/// next buffer's GPU work covers.
///
/// Links are queued one at a time, so there is a short handoff between them.
/// The GPU slowed after 2 ms idle and not after 0.5 ms
/// (`results/benchmark-results-2026-12-06-ios-gpu-idle/`).
final class GPUKeepAliveChain: @unchecked Sendable {
    /// About 0.5 ms per link on the iPhone 17 (about 70 ns per iteration).
    static let defaultLinkIterations: UInt32 = 7_000

    struct Window {
        /// Links run in the window.
        var links = 0
        /// Whether the last link ran to its bound instead of seeing `close()`.
        var lastRanOut = false
    }

    let linkIterations: UInt32
    private let queue: MTLCommandQueue
    private let spin: GPUKeepAlive

    private struct State {
        var open = false
        var links = 0
        var last: MTLCommandBuffer?
    }
    private let state = Mutex(State())

    init(context: MetalContext, linkIterations: UInt32 = defaultLinkIterations) throws {
        precondition(linkIterations > 0)
        self.linkIterations = linkIterations
        queue = context.queue
        spin = try GPUKeepAlive(context: context, maxIterations: linkIterations)
    }

    /// Whether a window is open or not yet drained.
    var inFlight: Bool { state.withLock { $0.open || $0.last != nil } }

    /// Starts a window. Call with none open or undrained.
    func open() throws {
        try state.withLock { s in
            precondition(!s.open && s.last == nil, "a keep-alive window is already in flight")
            s.open = true
            s.links = 0
            try commitLink(&s)
        }
    }

    /// Ends the chain and releases the link in flight. Call right before
    /// committing the next real work.
    func close() {
        state.withLock { s in
            s.open = false
            spin.release()
        }
    }

    /// After `close()`, and after work committed behind it has completed:
    /// waits for the last link (done by then in practice) and returns the
    /// window's counts.
    func drain() -> Window {
        let (cb, links) = state.withLock { s in
            precondition(!s.open, "drain() before close()")
            let taken = (s.last, s.links)
            s.last = nil
            return taken
        }
        guard let cb else { return Window() }
        cb.waitUntilCompleted()
        return Window(links: links, lastRanOut: spin.ranOut)
    }

    /// Commits one link, under the lock: from `open()`, or from the previous
    /// link's completion handler, when that link has completed.
    private func commitLink(_ s: inout State) throws {
        guard let cb = queue.makeCommandBuffer() else { throw MetalError.noDevice }
        spin.arm()
        spin.encode(commandBuffer: cb)
        cb.addCompletedHandler { [self] _ in
            state.withLock { s in
                guard s.open else { return }
                // A failed commit ends the chain early; close() and drain()
                // still work, on the link that ran.
                try? commitLink(&s)
            }
        }
        cb.commit()
        s.last = cb
        s.links += 1
    }
}
