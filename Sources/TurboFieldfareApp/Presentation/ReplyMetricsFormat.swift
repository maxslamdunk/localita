import Foundation
import TurboFieldfareAppCore

/// The line under a finished reply, "7.2 tok/s · TTFT 3.4 s · 312 tokens". A
/// figure that is not known is left out.
public enum ReplyMetricsFormat {
    /// The spaces inside a figure do not break, so where the line has to wrap
    /// it wraps between figures.
    public static func line(_ metrics: AppReplyMetrics) -> String {
        figures(metrics, rate: "tok/s") { "TTFT \($0) s" }
            .map { $0.replacingOccurrences(of: " ", with: "\u{00A0}") }
            .joined(separator: "\u{00A0}\u{00B7} ")
    }

    /// The same figures for VoiceOver, spelled out.
    public static func spoken(_ metrics: AppReplyMetrics) -> String {
        figures(metrics, rate: "tokens per second") { "time to first token \($0) seconds" }
            .joined(separator: ", ")
    }

    private static func figures(_ metrics: AppReplyMetrics,
                                rate: String,
                                wait: (String) -> String) -> [String] {
        var figures: [String] = []
        // Under 0.05 it would read as 0.0, which is not a speed.
        if let value = metrics.tokensPerSecond, value >= 0.05 {
            figures.append("\(number(value, decimals: 1)) \(rate)")
        }
        if let value = metrics.secondsToFirstToken {
            figures.append(wait(number(max(value, 0.1), decimals: 1)))
        }
        figures.append("\(number(Double(metrics.tokens), decimals: 0)) "
                       + (metrics.tokens == 1 ? "token" : "tokens"))
        return figures
    }

    /// English whatever the phone's region, like the words around it and the
    /// live counter.
    private static func number(_ value: Double, decimals: Int) -> String {
        value.formatted(.number.precision(.fractionLength(decimals))
            .locale(Locale(identifier: "en_US")))
    }
}
