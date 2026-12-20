import Foundation
import Testing
@testable import TurboFieldfareAppCore

@Suite struct DecodePauseTrackerTests {
    private let t0 = Date(timeIntervalSince1970: 10_000)

    @Test func steadyDecodeCountsAllOfItsTime() {
        var tracker = DecodePauseTracker()
        tracker.start(at: t0)
        for i in 1...50 { tracker.token(at: t0.addingTimeInterval(Double(i) * 0.1)) }
        #expect(tracker.pausedSeconds == 0)
        #expect(abs(tracker.activeSeconds(since: t0, now: t0.addingTimeInterval(5)) - 5) < 1e-9)
    }

    @Test func aLockedPhoneIsLeftOut() {
        var tracker = DecodePauseTracker()
        tracker.start(at: t0)
        for i in 1...10 { tracker.token(at: t0.addingTimeInterval(Double(i) * 0.1)) } // 1.0 s
        tracker.token(at: t0.addingTimeInterval(1.0 + 18)) // locked 18 s
        for i in 1...10 { tracker.token(at: t0.addingTimeInterval(19.0 + Double(i) * 0.1)) }
        // 20 s of wall clock; the 18 s gap counts as 1 s.
        #expect(abs(tracker.pausedSeconds - 17) < 1e-9)
        #expect(abs(tracker.activeSeconds(since: t0, now: t0.addingTimeInterval(20)) - 3) < 1e-9)
    }

    @Test func aPauseStillGoingOnIsLeftOutToo() {
        var tracker = DecodePauseTracker()
        tracker.start(at: t0)
        tracker.token(at: t0.addingTimeInterval(0.5))
        // 30 s after the last token: 0.5 + 1 counted.
        #expect(abs(tracker.activeSeconds(since: t0, now: t0.addingTimeInterval(30.5)) - 1.5) < 1e-9)
    }

    @Test func qwen4sClockUsesIt() {
        let clock = Qwen4TurnClock()
        clock.decodeStart = t0
        clock.noteToken(at: t0.addingTimeInterval(0.2))
        clock.noteToken(at: t0.addingTimeInterval(10.2)) // a 10 s wait
        #expect(abs(clock.decodeSeconds(at: t0.addingTimeInterval(10.2)) - 1.2) < 1e-6)
    }
}
