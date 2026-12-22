import Foundation

/// What a finished reply says about itself: its length, its speed and how long
/// it took to begin. Stored with the assistant's turn, so it is there after a
/// relaunch.
///
/// Every figure the app cannot vouch for is nil, never 0. Kept apart from
/// `AppChatTurn.generatedTokens`, which counts the end-of-turn token on Gemma
/// and not on Qwen4.
public struct AppReplyMetrics: Codable, Equatable, Sendable {
    /// Tokens generated in the reply, reasoning included, as the live counter
    /// counted them.
    public var tokens: Int
    /// The live counter's last value: waits on a locked phone are already out
    /// of it (`DecodePauseTracker`).
    public var tokensPerSecond: Double?
    /// From the send to the first token: replaying a reopened chat, encoding
    /// its images and prefill all count, because the person waited for them.
    /// Nil when the GPU was taken away meanwhile (a locked phone).
    public var secondsToFirstToken: Double?

    /// Nil when nothing was generated: such a reply has no figures.
    public init?(tokens: Int, tokensPerSecond: Double?, secondsToFirstToken: Double?) {
        guard tokens > 0 else { return nil }
        self.tokens = tokens
        // One token has no gap to measure a speed over. A value that is not
        // finite would also make the whole turn impossible to encode.
        self.tokensPerSecond = tokens > 1 ? Self.known(tokensPerSecond) : nil
        self.secondsToFirstToken = Self.known(secondsToFirstToken)
    }

    private static func known(_ value: Double?) -> Double? {
        guard let value, value.isFinite, value > 0 else { return nil }
        return value
    }
}

/// Times one send up to its first token.
struct FirstTokenTimer: Sendable {
    private let sentAt: ContinuousClock.Instant
    /// `GPUWorkGate.interruptionCount` at the send; nil if the GPU was already
    /// unavailable then.
    private let interruptionsAtSend: Int?
    private var hasSeenFirstToken = false
    private(set) var seconds: Double?

    init(gate: GPUWorkGate?, now: ContinuousClock.Instant = .now) {
        sentAt = now
        interruptionsAtSend = (gate?.isAvailable ?? true) ? (gate?.interruptionCount ?? 0) : nil
    }

    /// Prefill reports too rarely to tell a pause from work, so a wait that a
    /// lock interrupted is left unknown rather than guessed at.
    mutating func token(gate: GPUWorkGate?, now: ContinuousClock.Instant = .now) {
        guard !hasSeenFirstToken else { return }
        hasSeenFirstToken = true
        guard interruptionsAtSend == (gate?.interruptionCount ?? 0) else { return }
        seconds = (now - sentAt) / .seconds(1)
    }
}
