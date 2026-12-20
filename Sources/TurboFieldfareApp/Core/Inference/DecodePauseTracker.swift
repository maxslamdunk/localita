import Foundation

/// Decode time without the pauses, for the live tokens-per-second counter.
///
/// A turn that waits out a locked phone or a backgrounded app keeps its wall
/// clock running: 18 s locked in a 60 s turn read as a third slower. Qwen4's
/// decode has no refusal callback to time the wait by (its command buffers
/// just stall), so the pause is read from the tokens: any gap between two
/// tokens longer than `pauseGap` counts only `pauseGap`. No decode step on
/// the phone takes near a second, so a longer gap is a wait, not work.
struct DecodePauseTracker: Sendable {
    static let pauseGap: TimeInterval = 1

    private(set) var pausedSeconds: TimeInterval = 0
    private var last: Date?

    /// Decode began at `date`; the first token's gap is measured from here.
    mutating func start(at date: Date) {
        last = date
        pausedSeconds = 0
    }

    mutating func token(at date: Date) {
        if let last {
            pausedSeconds += max(0, date.timeIntervalSince(last) - Self.pauseGap)
        }
        last = date
    }

    /// Seconds of decode since `start`, less the pauses, including one still
    /// going on at `now`.
    func activeSeconds(since start: Date, now: Date) -> TimeInterval {
        let ongoing = last.map { max(0, now.timeIntervalSince($0) - Self.pauseGap) } ?? 0
        return max(0, now.timeIntervalSince(start) - pausedSeconds - ongoing)
    }
}
