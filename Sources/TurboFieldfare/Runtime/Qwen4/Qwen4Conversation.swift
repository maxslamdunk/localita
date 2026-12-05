import Foundation

public enum Qwen4ConversationError: Error, CustomStringConvertible, Equatable {
    /// The turn would leave fewer than `reserve` tokens to answer in.
    case contextExhausted(prompt: Int, reserve: Int, maxContext: Int)
    case emptyTurn
    case lineageNotEmpty(kvTokens: Int)
    case invalidToken(Int32)

    public var description: String {
        switch self {
        case .contextExhausted(let prompt, let reserve, let maxContext):
            return "conversation needs \(prompt) tokens plus \(reserve) to answer in, over the \(maxContext)-token context"
        case .emptyTurn: return "empty turn"
        case .lineageNotEmpty(let kvTokens):
            return "restore needs an empty conversation; this one holds \(kvTokens) tokens"
        case .invalidToken(let id): return "token \(id) is outside the vocabulary"
        }
    }
}

/// A multi-turn Qwen4 chat on one `Qwen4Engine`, recorded the way
/// `MultimodalConversation` records Gemma's so the app stores and reopens
/// both alike:
///
/// - A turn's `promptTokenIDs` and `generatedTokenIDs`, concatenated over
///   every turn, are exactly the tokens the engine's state has consumed.
/// - The last sampled token is never fed back. A turn that ends on
///   `<|im_end|>` or EOS leaves it out on purpose: the next user turn's
///   continuation starts with `<|im_end|>`. A turn that ends on the token
///   budget or a stop keeps it in `boundaryTokenIDs` with
///   `boundaryNeedsReplay`, and the next turn feeds it first.
///
/// The Gated DeltaNet layers keep a recurrent state that cannot be rewound,
/// so a turn that throws part-way (cancellation, a GPU error) leaves the
/// engine ahead of the record. The conversation then marks itself stale, and
/// the next turn or restore rebuilds the state from the record first.
public final class Qwen4Conversation: @unchecked Sendable {
    public enum StopReason: Sendable, Equatable {
        case endOfTurn, endOfText, maxTokens, stopped, contextFull
    }

    public enum Progress: Sendable {
        case prefill(done: Int, total: Int)
        case token(index: Int, id: Int32)
    }

    public struct Turn: Sendable {
        public var reason: StopReason
        public var promptTokenIDs: [Int32]
        public var generatedTokenIDs: [Int32]
        public var boundaryTokenIDs: [Int32]
        public var boundaryNeedsReplay: Bool
        /// Tokens the state already held when the turn began.
        public var cachedTokens: Int
        /// Tokens this turn prefilled, including a rebuild of stale state.
        public var computedPrefillTokens: Int
        public var kvTokens: Int
        /// Tokens sampled this turn, the uncommitted last one included.
        public var completionTokens: Int
        public var prefillSeconds: Double
        public var decodeSeconds: Double
        /// Decode only, from here down.
        public var ioSeconds: Double
        public var cb1WaitSeconds: Double
        public var expertsRequested: Int
        public var expertsMissed: Int
    }

    /// Room a turn must leave to answer in, as Gemma's conversation requires.
    public static let generationReserve = 256

    public let engine: Qwen4Engine
    public let tokenizer: Qwen4Tokenizer
    public private(set) var kvTokenIDs: [Int32] = []
    public private(set) var boundaryTokenIDs: [Int32] = []
    public private(set) var boundaryNeedsReplay = false
    /// The engine's state no longer matches `kvTokenIDs`.
    public private(set) var stale = false

    public init(engine: Qwen4Engine, tokenizer: Qwen4Tokenizer) {
        self.engine = engine
        self.tokenizer = tokenizer
    }

    public var kvTokenCount: Int { kvTokenIDs.count }
    public var maxContext: Int { engine.maxContext }

    public func reset() {
        engine.reset()
        kvTokenIDs = []
        boundaryTokenIDs = []
        boundaryNeedsReplay = false
        stale = false
    }

    /// The tokens a user message adds: the full chat template for the first
    /// turn, the continuation after that.
    public func promptTokens(for text: String, enableThinking: Bool) throws -> [Int32] {
        let effort = try Qwen4ReasoningEffort.effective(enableThinking: enableThinking, reasoningEffort: nil)
        if kvTokenIDs.isEmpty {
            return try tokenizer.encodeChat([.user(text)], enableThinking: enableThinking)
        }
        let boundary = boundaryNeedsReplay ? boundaryTokenIDs : []
        return boundary + tokenizer.encodeUserContinuation(text, effort: effort)
    }

    /// Where the reply's first token goes: reasoning when the prompt left
    /// `<think>` open, the answer when it closed it.
    public static func firstChannel(enableThinking: Bool) -> Qwen4OutputRouter.Channel {
        enableThinking == false
            ? .content : .reasoning
    }

    /// One user message and the reply. `onProgress` gets prefill chunks and
    /// each sampled token, in order. `shouldStop` ends the reply at the next
    /// token boundary and keeps it; `checkCancellation` throwing abandons the
    /// turn, which then leaves no record.
    public func send(_ text: String,
                     enableThinking: Bool,
                     maxNewTokens: Int,
                     sampling: Qwen4Engine.Sampling,
                     shouldStop: () -> Bool = { false },
                     checkCancellation: () throws -> Void = {},
                     onProgress: (Progress) -> Void = { _ in }) throws -> Turn {
        guard !text.isEmpty else { throw Qwen4ConversationError.emptyTurn }
        let prompt = try promptTokens(for: text, enableThinking: enableThinking)
        let needed = kvTokenIDs.count + prompt.count
        guard needed + Self.generationReserve <= maxContext else {
            throw Qwen4ConversationError.contextExhausted(
                prompt: needed, reserve: Self.generationReserve, maxContext: maxContext)
        }
        let before = (tokens: kvTokenIDs, boundary: boundaryTokenIDs, replay: boundaryNeedsReplay)
        do {
            return try run(prompt, maxNewTokens: maxNewTokens, sampling: sampling, shouldStop: shouldStop,
                           checkCancellation: checkCancellation, onProgress: onProgress)
        } catch {
            // No record of a turn that threw; the state ran ahead of it.
            kvTokenIDs = before.tokens
            boundaryTokenIDs = before.boundary
            boundaryNeedsReplay = before.replay
            stale = true
            throw error
        }
    }

    private func run(_ prompt: [Int32], maxNewTokens: Int, sampling: Qwen4Engine.Sampling,
                     shouldStop: () -> Bool, checkCancellation: () throws -> Void,
                     onProgress: (Progress) -> Void) throws -> Turn {
        let runner = engine.runner
        let cached = stale ? 0 : kvTokenIDs.count
        let p0 = DispatchTime.now().uptimeNanoseconds
        var computed = 0
        if stale {
            let committed = kvTokenIDs
            engine.reset()
            if !committed.isEmpty {
                try prefill(committed, total: committed.count + prompt.count, done: 0,
                            checkCancellation: checkCancellation, onProgress: onProgress)
                computed += committed.count
            }
            stale = false
        }
        stale = true
        try prefill(prompt, total: computed + prompt.count, done: computed,
                    checkCancellation: checkCancellation, onProgress: onProgress)
        computed += prompt.count
        let prefillSeconds = Double(DispatchTime.now().uptimeNanoseconds - p0) / 1e9
        kvTokenIDs += prompt
        // The turn's counters are decode's alone.
        runner.resetTimings()
        boundaryTokenIDs = []
        boundaryNeedsReplay = false

        var rng = Qwen4Engine.SplitMixState(seed: sampling.seed)
        let budget = max(0, min(maxNewTokens, maxContext - kvTokenIDs.count))
        var generated: [Int32] = []
        var sampled = 0
        var reason = StopReason.maxTokens
        let d0 = DispatchTime.now().uptimeNanoseconds
        if budget > 0 {
            var next = engine.sample(sampling, &rng)
            while true {
                if next == Qwen4SpecialTokens.imEnd { reason = .endOfTurn; boundaryTokenIDs = [next]; break }
                if next == Qwen4SpecialTokens.endOfText { reason = .endOfText; boundaryTokenIDs = [next]; break }
                onProgress(.token(index: sampled, id: next))
                sampled += 1
                let full = kvTokenIDs.count >= maxContext
                if sampled >= budget || full || shouldStop() {
                    reason = full ? .contextFull : (sampled >= budget ? .maxTokens : .stopped)
                    boundaryTokenIDs = [next]
                    boundaryNeedsReplay = true
                    break
                }
                try checkCancellation()
                try runner.decode(token: next, into: engine.logits)
                kvTokenIDs.append(next)
                generated.append(next)
                next = engine.sample(sampling, &rng)
            }
        }
        stale = false
        let decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - d0) / 1e9
        let t = runner.timings
        return Turn(reason: reason, promptTokenIDs: prompt, generatedTokenIDs: generated,
                    boundaryTokenIDs: boundaryTokenIDs, boundaryNeedsReplay: boundaryNeedsReplay,
                    cachedTokens: cached, computedPrefillTokens: computed,
                    kvTokens: kvTokenIDs.count, completionTokens: sampled,
                    prefillSeconds: prefillSeconds, decodeSeconds: decodeSeconds,
                    ioSeconds: Double(t.ioNanos) / 1e9, cb1WaitSeconds: Double(t.cb1WaitNanos) / 1e9,
                    expertsRequested: t.expertsRequested, expertsMissed: t.expertsMissed)
    }

    /// Rebuilds a stored conversation by prefilling its tokens. Needs an
    /// empty conversation.
    public func restore(tokenIDs: [Int32], boundaryTokenIDs: [Int32], boundaryNeedsReplay: Bool,
                        checkCancellation: () throws -> Void = {},
                        onProgress: (Progress) -> Void = { _ in }) throws {
        guard kvTokenIDs.isEmpty else {
            throw Qwen4ConversationError.lineageNotEmpty(kvTokens: kvTokenIDs.count)
        }
        guard !tokenIDs.isEmpty else { throw Qwen4ConversationError.emptyTurn }
        let vocab = Int32(engine.vocabSize)
        if let bad = (tokenIDs + boundaryTokenIDs).first(where: { $0 < 0 || $0 >= vocab }) {
            throw Qwen4ConversationError.invalidToken(bad)
        }
        let replay = boundaryNeedsReplay ? boundaryTokenIDs.count : 0
        guard tokenIDs.count + replay + Self.generationReserve <= maxContext else {
            throw Qwen4ConversationError.contextExhausted(
                prompt: tokenIDs.count + replay, reserve: Self.generationReserve, maxContext: maxContext)
        }
        engine.reset()
        stale = true
        try prefill(tokenIDs, total: tokenIDs.count, done: 0,
                    checkCancellation: checkCancellation, onProgress: onProgress)
        kvTokenIDs = tokenIDs
        self.boundaryTokenIDs = boundaryTokenIDs
        self.boundaryNeedsReplay = boundaryNeedsReplay
        stale = false
    }

    private func prefill(_ tokens: [Int32], total: Int, done: Int,
                         checkCancellation: () throws -> Void,
                         onProgress: (Progress) -> Void) throws {
        let runner = engine.runner
        var start = 0
        while start < tokens.count {
            try checkCancellation()
            let end = min(start + runner.maxChunk, tokens.count)
            try runner.prefill(tokens: Array(tokens[start..<end]),
                               into: end == tokens.count ? engine.logits : nil)
            start = end
            onProgress(.prefill(done: done + start, total: total))
        }
    }
}
