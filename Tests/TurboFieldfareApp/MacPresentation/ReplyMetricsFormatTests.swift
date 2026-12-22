import Testing
import TurboFieldfareAppCore
import TurboFieldfareAppPresentation

@Suite struct ReplyMetricsFormatTests {
    private func line(_ tokens: Int, _ rate: Double?, _ wait: Double?) throws -> String {
        let metrics = try #require(AppReplyMetrics(
            tokens: tokens, tokensPerSecond: rate, secondsToFirstToken: wait))
        return ReplyMetricsFormat.line(metrics)
            .replacingOccurrences(of: "\u{00A0}", with: " ")
    }

    @Test func allThreeFigures() throws {
        #expect(try line(312, 7.24, 3.41) == "7.2 tok/s · 3.4 s to first token · 312 tokens")
        #expect(try line(1_234, 12, 75) == "12.0 tok/s · 75.0 s to first token · 1,234 tokens")
    }

    @Test func anUnknownFigureIsLeftOut() throws {
        #expect(try line(312, 7.2, nil) == "7.2 tok/s · 312 tokens")
        #expect(try line(312, nil, 3.4) == "3.4 s to first token · 312 tokens")
        #expect(try line(1, nil, nil) == "1 token")
    }

    @Test func neitherFigureEverReadsAsZero() throws {
        #expect(try line(20, 0.01, 0.02) == "0.1 s to first token · 20 tokens")
    }

    /// The only places the line may wrap are between two figures.
    @Test func itBreaksOnlyBetweenFigures() throws {
        let metrics = try #require(AppReplyMetrics(
            tokens: 312, tokensPerSecond: 7.2, secondsToFirstToken: 3.4))
        #expect(ReplyMetricsFormat.line(metrics).split(separator: " ").count == 3)
    }

    @Test func voiceOverHearsTheUnits() throws {
        let metrics = try #require(AppReplyMetrics(
            tokens: 312, tokensPerSecond: 7.2, secondsToFirstToken: 3.4))
        #expect(ReplyMetricsFormat.spoken(metrics)
            == "7.2 tokens per second, 3.4 seconds to first token, 312 tokens")
    }
}
