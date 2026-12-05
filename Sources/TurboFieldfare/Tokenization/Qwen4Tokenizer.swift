import Foundation

// Qwen4-35B-A3B tokenizer and chat encoding.
//
// The model was trained on the official `tokenization_qwen4.py` +
// `encoding_qwen4.py` path: tiktoken over `tiktoken.model`, and chat turns
// rendered into segments, each tokenized on its own, with control-token
// strings recognised only in protocol scaffolding. The Jinja template in
// `tokenizer-compat/` renders the same string, but tokenizing that string in
// one pass gives different IDs in two places (see `Qwen4ChatEncoder`).
//
// This file reproduces the official path from the installed `tokenizer.json`,
// whose vocabulary is exactly the tiktoken ranks (id == rank for all 248,044
// entries). It does not go through swift-transformers' BPE, for two reasons
// measured against the official tokenizer on 2026-12-04:
//
// 1. `tokenizer.json` sets `ignore_merges: true` (tiktoken looks a whole
//    pretoken up in the vocabulary before merging). swift-transformers 1.3.3
//    ignores the flag, and 201 vocabulary entries, mostly Chinese phrases such
//    as 加拿大 (108918), are unreachable through the merges alone.
// 2. A data segment must be encoded with no added-token matching, so that a
//    user typing `<think>` gets text, not a control token.
//
// Encoding is tiktoken's: split with the pinned regex, look each piece up
// whole, and otherwise merge adjacent byte runs lowest rank first, leftmost on
// ties. The goldens in `Qwen4TokenizerTests` come from the official tokenizer.

public enum Qwen4TokenizerError: Error, CustomStringConvertible, Equatable {
    case missingFile(String)
    case malformed(String)
    case unexpectedTokenizer(String)
    case specialTokenMismatch(token: String, expected: Int32, found: Int32?)
    case conflictingThinkingSettings(enableThinking: Bool, effort: Qwen4ReasoningEffort)
    case invalidMessage(String)
    case incompleteAssistantBlock(String)

    public var description: String {
        switch self {
        case .missingFile(let name): return "Qwen4 tokenizer file missing: \(name)"
        case .malformed(let detail): return "Qwen4 tokenizer.json is malformed: \(detail)"
        case .unexpectedTokenizer(let detail):
            return "tokenizer.json is not the pinned Qwen4 tokenizer: \(detail)"
        case .specialTokenMismatch(let token, let expected, let found):
            return "Qwen4 special token \(token) is \(found.map(String.init) ?? "absent"), expected \(expected)"
        case .conflictingThinkingSettings(let enable, let effort):
            return "conflicting thinking settings: enable_thinking=\(enable) with reasoning_effort=\(effort.rawValue)"
        case .invalidMessage(let detail): return "invalid Qwen4 chat message: \(detail)"
        case .incompleteAssistantBlock(let detail): return "incomplete assistant block: \(detail)"
        }
    }
}

// MARK: - Special tokens and generation defaults

/// Control-token IDs of the Qwen4 vocabulary (`tokenizer_config.json`
/// `added_tokens_decoder`; `generation_config.json`). Base vocabulary is
/// 0..<248,044; 248,044..<248,320 are the 276 special and reserved slots.
public enum Qwen4SpecialTokens {
    public static let baseVocabularySize = 248_044
    public static let vocabularySize = 248_320

    /// `<|endoftext|>`: `config.json`'s eos and bos, and the pad token. Never
    /// prepended to a prompt (`add_bos_token: false`, `bos_token: null`).
    public static let endOfText: Int32 = 248_044
    public static let imStart: Int32 = 248_045
    /// `<|im_end|>`: `tokenizer_config.json`'s eos, the end of every turn.
    public static let imEnd: Int32 = 248_046
    public static let toolCall: Int32 = 248_058
    public static let toolCallEnd: Int32 = 248_059
    /// `<tool_response>` / `</tool_response>`: in the vocabulary, no longer
    /// rendered by the chat encoder (tool results are plain `tool` turns).
    public static let toolResponse: Int32 = 248_066
    public static let toolResponseEnd: Int32 = 248_067
    public static let think: Int32 = 248_068
    public static let thinkEnd: Int32 = 248_069
    public static let visionStart: Int32 = 248_053
    public static let visionEnd: Int32 = 248_054
    public static let imagePad: Int32 = 248_056
    public static let videoPad: Int32 = 248_057

    /// `generation_config.json` `eos_token_id: [248046, 248044]`.
    public static let stopTokenIDs: Set<Int32> = [imEnd, endOfText]
    public static let padID: Int32 = endOfText

    /// The names pinned at load. A tokenizer.json that numbers any of them
    /// differently is rejected.
    static let pinned: [(String, Int32)] = [
        ("<|endoftext|>", endOfText), ("<|im_start|>", imStart), ("<|im_end|>", imEnd),
        ("<tool_call>", toolCall), ("</tool_call>", toolCallEnd),
        ("<tool_response>", toolResponse), ("</tool_response>", toolResponseEnd),
        ("<think>", think), ("</think>", thinkEnd),
        ("<|vision_start|>", visionStart), ("<|vision_end|>", visionEnd),
        ("<|image_pad|>", imagePad), ("<|video_pad|>", videoPad),
    ]
}

/// Sampling parameters the model card recommends.
public struct Qwen4SamplingParameters: Sendable, Equatable {
    public let temperature: Float
    public let topP: Float
    public let topK: Int
    public let minP: Float
    public let presencePenalty: Float
    public let repetitionPenalty: Float

    /// Thinking mode (any effort but `off`); also `generation_config.json`'s values.
    public static let thinking = Qwen4SamplingParameters(
        temperature: 1.0, topP: 0.95, topK: 20, minP: 0.0, presencePenalty: 0.0, repetitionPenalty: 1.0)
    /// Non-thinking mode (`reasoning_effort: off`).
    public static let nonThinking = Qwen4SamplingParameters(
        temperature: 0.7, topP: 0.80, topK: 20, minP: 0.0, presencePenalty: 1.5, repetitionPenalty: 1.0)

    public static func recommended(for effort: Qwen4ReasoningEffort) -> Qwen4SamplingParameters {
        effort == .off ? nonThinking : thinking
    }
}

/// `reasoning_effort`. The default is `high`; `enable_thinking: false` is `off`.
public enum Qwen4ReasoningEffort: String, Sendable, CaseIterable {
    case xhigh, high, low, off

    /// `Qwen4ChatEncoder.THINKING_MAPPING`.
    public static func effective(enableThinking: Bool?,
                                 reasoningEffort: Qwen4ReasoningEffort?) throws -> Qwen4ReasoningEffort {
        switch (enableThinking, reasoningEffort) {
        case (nil, nil), (true, nil): return .high
        case (nil, let effort?): return effort
        case (false, nil), (false, .off?): return .off
        case (true, let effort?) where effort != .off: return effort
        case (let enable?, let effort?):
            throw Qwen4TokenizerError.conflictingThinkingSettings(enableThinking: enable, effort: effort)
        }
    }
}

// MARK: - Messages and segments

public struct Qwen4ToolArgument: Sendable, Equatable {
    public let name: String
    /// The text written between the parameter tags: a string argument as is,
    /// anything else as Python's `json.dumps(v, ensure_ascii=False)` would
    /// write it (`", "` and `": "` separators).
    public let value: String
    public init(name: String, value: String) { self.name = name; self.value = value }
}

public struct Qwen4ToolCall: Sendable, Equatable {
    public let name: String
    public let arguments: [Qwen4ToolArgument]
    public init(name: String, arguments: [Qwen4ToolArgument]) {
        self.name = name
        self.arguments = arguments
    }
}

public struct Qwen4ChatMessage: Sendable, Equatable {
    public enum Role: String, Sendable { case system, developer, user, assistant, tool }

    public let role: Role
    public let content: String?
    /// Assistant only: the think-block text (`reasoning_content`).
    public let reasoning: String?
    public let toolCalls: [Qwen4ToolCall]

    public init(role: Role, content: String?, reasoning: String? = nil, toolCalls: [Qwen4ToolCall] = []) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
    }

    public static func system(_ text: String) -> Self { .init(role: .system, content: text) }
    public static func user(_ text: String) -> Self { .init(role: .user, content: text) }
    public static func assistant(_ text: String, reasoning: String? = nil,
                                 toolCalls: [Qwen4ToolCall] = []) -> Self {
        .init(role: .assistant, content: text, reasoning: reasoning, toolCalls: toolCalls)
    }
    public static func tool(_ text: String) -> Self { .init(role: .tool, content: text) }
}

/// One chunk of a rendered conversation. `allowSpecial` marks protocol
/// scaffolding, where control-token strings become control tokens; data
/// segments are encoded as plain text.
public struct Qwen4ChatSegment: Sendable, Equatable {
    public let text: String
    public let allowSpecial: Bool
    public init(_ text: String, allowSpecial: Bool) {
        self.text = text
        self.allowSpecial = allowSpecial
    }
}

/// The official `Qwen4ChatEncoder.encode`, text only, as segments.
///
/// Where the Jinja-compat path gets different IDs from the same string:
/// - **Control-token text in data.** `"… <think>"` in a user turn is
///   ` <`, `think`, `>` here; one-pass tokenization makes it `<think>` (248068).
/// - **Segment boundaries.** Each segment is pretokenized on its own, so a
///   regex match never spans scaffolding and data. A user turn starting with
///   `"\n\n"` gives `\n` (198) + `\n\n` (271) here, `\n\n\n` (1358) in one pass.
///
/// Not reproduced: reordering tool results by `tool_call_id` (pass them in
/// call order) and media parts.
public enum Qwen4ChatEncoder {
    public static let imStartText = "<|im_start|>"
    public static let imEndText = "<|im_end|>"
    public static let thinkText = "<think>"
    public static let thinkEndText = "</think>"
    public static let toolCallText = "<tool_call>"
    public static let toolCallEndText = "</tool_call>"

    public static func reasoningInstruction(_ effort: Qwen4ReasoningEffort) -> String {
        "Reasoning effort is set to \(effort.rawValue)."
    }

    /// - Parameters:
    ///   - tools: each tool's schema as `json.dumps(tool, ensure_ascii=False)`
    ///     writes it, already wrapped as `{"type": "function", "function": …}`.
    ///   - preserveThinking: `false` drops the reasoning of assistant turns
    ///     before the last user turn.
    public static func segments(_ messages: [Qwen4ChatMessage],
                                tools: [String] = [],
                                addGenerationPrompt: Bool = true,
                                enableThinking: Bool? = nil,
                                reasoningEffort: Qwen4ReasoningEffort? = nil,
                                preserveThinking: Bool = true) throws -> [Qwen4ChatSegment] {
        let effort = try Qwen4ReasoningEffort.effective(
            enableThinking: enableThinking, reasoningEffort: reasoningEffort)
        let lastUser = preserveThinking ? -1 : (messages.lastIndex { $0.role == .user } ?? -1)

        var out = Segments()
        // The effort instruction is its own leading system turn, and the tools
        // block always joins it.
        out.sp("\(imStartText)system\n")
        out.dt(reasoningInstruction(effort))
        if !tools.isEmpty {
            out.sp("\n\n")
            renderTools(tools, into: &out)
        }
        out.sp("\(imEndText)\n")

        for (index, message) in messages.enumerated() {
            switch message.role {
            case .system, .developer:
                out.sp("\(imStartText)system\n")
                out.dt(message.content ?? "")
                out.sp("\(imEndText)\n")
            case .user:
                out.sp("\(imStartText)user\n")
                out.dt(message.content ?? "")
                out.sp("\(imEndText)\n")
            case .tool:
                out.sp("\(imStartText)tool\n")
                out.dt(message.content ?? "")
                out.sp("\n\(imEndText)\n")
            case .assistant:
                let reasoning = index < lastUser ? "" : pythonStrip(message.reasoning ?? "")
                out.sp("\(imStartText)assistant\n")
                out.sp(thinkText)
                out.dt(reasoning)
                out.sp(thinkEndText)
                out.dt(pythonStrip(message.content ?? ""))
                for call in message.toolCalls {
                    var body = "<function=\(call.name)>\n"
                    for argument in call.arguments {
                        body += "<parameter=\(argument.name)>\n\(argument.value)\n</parameter>\n"
                    }
                    body += "</function>\n"
                    out.sp("\(toolCallText)\n")
                    out.dt(body)
                    out.sp(toolCallEndText)
                }
                out.sp(imEndText)
                out.sp("\n")
            }
        }
        if addGenerationPrompt {
            appendGenerationPrompt(effort: effort, into: &out)
        }
        return out.list
    }

    public static func render(_ messages: [Qwen4ChatMessage],
                              tools: [String] = [],
                              addGenerationPrompt: Bool = true,
                              enableThinking: Bool? = nil,
                              reasoningEffort: Qwen4ReasoningEffort? = nil,
                              preserveThinking: Bool = true) throws -> String {
        try segments(messages, tools: tools, addGenerationPrompt: addGenerationPrompt,
                     enableThinking: enableThinking, reasoningEffort: reasoningEffort,
                     preserveThinking: preserveThinking).map(\.text).joined()
    }

    /// A new user turn appended to a KV cache that ends just before the
    /// `<|im_end|>` that stopped the previous reply: that token, then what a
    /// full render puts between it and the next generation.
    ///
    /// The system turn of the prefix fixed the effort instruction; `effort`
    /// here only decides the `</think>` prefill.
    public static func userContinuationSegments(_ content: String,
                                                effort: Qwen4ReasoningEffort) -> [Qwen4ChatSegment] {
        var out = Segments()
        out.sp(imEndText)
        out.sp("\n")
        out.sp("\(imStartText)user\n")
        out.dt(content)
        out.sp("\(imEndText)\n")
        appendGenerationPrompt(effort: effort, into: &out)
        return out.list
    }

    static func appendGenerationPrompt(effort: Qwen4ReasoningEffort, into out: inout Segments) {
        out.sp("\(imStartText)assistant\n")
        // No newline after <think>: the next token is either reasoning or </think>.
        out.sp(thinkText)
        if effort == .off { out.sp(thinkEndText) }
    }

    static func renderTools(_ tools: [String], into out: inout Segments) {
        out.sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        for tool in tools {
            out.dt(tool)
            out.sp("\n")
        }
        out.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
        out.sp("\(toolCallText)\n")
        out.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
        out.sp(toolCallEndText)
    }

    struct Segments {
        var list: [Qwen4ChatSegment] = []
        /// Scaffolding. Empty text adds nothing, as `_sp` does.
        mutating func sp(_ text: String) {
            if !text.isEmpty { list.append(.init(text, allowSpecial: true)) }
        }
        /// Data.
        mutating func dt(_ text: String) {
            if !text.isEmpty { list.append(.init(text, allowSpecial: false)) }
        }
    }

    /// Python's `str.strip()`: code points for which `str.isspace()` is true,
    /// which is not Foundation's `whitespacesAndNewlines` (it adds U+001C–U+001F).
    public static func pythonStrip(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        guard let first = scalars.firstIndex(where: { !isPythonSpace($0) }),
              let last = scalars.lastIndex(where: { !isPythonSpace($0) }) else { return "" }
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars[first...last])
        return String(view)
    }

    static func isPythonSpace(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A,
             0x2028, 0x2029, 0x202F, 0x205F, 0x3000:
            return true
        default:
            return false
        }
    }
}

// MARK: - Tokenizer

public struct Qwen4Tokenizer: @unchecked Sendable {
    /// Names the hand-written chat framing (`encodeChat` and the user
    /// continuation) in stored conversation identities.
    public static let chatTemplateIdentity = "qwen4-chatml-text-no-tools-v1"

    /// tiktoken's `pat_str` in `tokenization_qwen4.py`, and the Split regex
    /// of `tokenizer.json`. Checked at load against the file.
    public static let pretokenizePattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    /// The same pattern for ICU. tiktoken's regex engine reads `\s` as the
    /// Unicode White_Space property; ICU's `\s` is `[\t\n\f\r\p{Z}]`, which
    /// leaves out U+000B and U+0085. Spelling the class out keeps the two equal.
    static let icuPattern: String = {
        let ws = #"\t\n\u000B\f\r \u0085   -     　"#
        return #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"#
            + #"| ?[^"# + ws + #"\p{L}\p{M}\p{N}]+[\r\n]*"#
            + "|[" + ws + #"]*[\r\n]+"#
            + "|[" + ws + "]+(?![^" + ws + "])"
            + "|[" + ws + "]+"
    }()

    public let stopTokenIDs: Set<Int32> = Qwen4SpecialTokens.stopTokenIDs
    public var vocabSize: Int { Qwen4SpecialTokens.vocabularySize }

    /// Raw bytes of a base token → its ID (== its tiktoken rank).
    let ranks: [Data: Int32]
    /// Base token ID → raw bytes.
    let tokenBytes: [Data]
    /// Every special and reserved slot, 248,044..<248,320: text → ID.
    let specialIDs: [String: Int32]
    /// ID - baseVocabularySize → text.
    let specialTexts: [String]
    let regex: NSRegularExpression

    public static func tokenizerFolder(forModelDirectory modelDirectory: URL) -> URL {
        modelDirectory.standardizedFileURL.appendingPathComponent("tokenizer", isDirectory: true)
    }

    /// Loads `tokenizer.json` from `folder` off the caller's thread.
    public static func load(from folder: URL) async throws -> Qwen4Tokenizer {
        try await Task.detached(priority: .userInitiated) {
            try Qwen4Tokenizer(folder: folder)
        }.value
    }

    public init(folder: URL) throws {
        let url = folder.appendingPathComponent("tokenizer.json")
        guard let data = FileManager.default.contents(atPath: url.path) else {
            throw Qwen4TokenizerError.missingFile(url.path)
        }
        try self.init(tokenizerJSON: data)
    }

    public init(tokenizerJSON data: Data) throws {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Any],
              let added = root["added_tokens"] as? [[String: Any]] else {
            throw Qwen4TokenizerError.malformed("expected model.vocab and added_tokens")
        }
        try Self.verifyPipeline(root: root, model: model)

        let base = Qwen4SpecialTokens.baseVocabularySize
        guard vocab.count == base else {
            throw Qwen4TokenizerError.unexpectedTokenizer("vocabulary has \(vocab.count) entries, expected \(base)")
        }
        let byteDecoder = Self.byteDecoder
        var ranks: [Data: Int32] = [:]
        ranks.reserveCapacity(base)
        var bytesByID = [Data?](repeating: nil, count: base)
        for (token, value) in vocab {
            guard let id = (value as? NSNumber)?.intValue, (0..<base).contains(id), bytesByID[id] == nil else {
                throw Qwen4TokenizerError.malformed("vocabulary entry \(token) has a bad or repeated ID")
            }
            var bytes = Data()
            bytes.reserveCapacity(token.unicodeScalars.count)
            for scalar in token.unicodeScalars {
                let index = Int(scalar.value)
                guard index < byteDecoder.count, byteDecoder[index] >= 0 else {
                    throw Qwen4TokenizerError.malformed("vocabulary entry \(token) is not byte-level")
                }
                bytes.append(UInt8(byteDecoder[index]))
            }
            bytesByID[id] = bytes
            ranks[bytes] = Int32(id)
        }
        guard ranks.count == base else {
            throw Qwen4TokenizerError.malformed("two vocabulary entries decode to the same bytes")
        }

        // tiktoken's special table: every slot, named from added_tokens where
        // it has a name, `<|reserved_token_N|>` otherwise.
        var named: [Int: String] = [:]
        for entry in added {
            guard let id = (entry["id"] as? NSNumber)?.intValue, let content = entry["content"] as? String else {
                throw Qwen4TokenizerError.malformed("added token without id or content")
            }
            named[id] = content
        }
        var specialIDs: [String: Int32] = [:]
        var specialTexts: [String] = []
        for id in base..<Qwen4SpecialTokens.vocabularySize {
            let text = named[id] ?? "<|reserved_token_\(id)|>"
            specialIDs[text] = Int32(id)
            specialTexts.append(text)
        }
        for (token, expected) in Qwen4SpecialTokens.pinned where specialIDs[token] != expected {
            throw Qwen4TokenizerError.specialTokenMismatch(token: token, expected: expected, found: specialIDs[token])
        }

        self.ranks = ranks
        self.tokenBytes = bytesByID.map { $0! }
        self.specialIDs = specialIDs
        self.specialTexts = specialTexts
        self.regex = try NSRegularExpression(pattern: Self.icuPattern)
    }

    /// Reject a tokenizer.json whose pipeline is not the one this encoder
    /// reproduces: no normalizer, the pinned Split regex then ByteLevel, BPE
    /// with `ignore_merges`.
    static func verifyPipeline(root: [String: Any], model: [String: Any]) throws {
        if let normalizer = root["normalizer"], !(normalizer is NSNull) {
            throw Qwen4TokenizerError.unexpectedTokenizer("has a normalizer")
        }
        guard model["type"] as? String == "BPE",
              (model["ignore_merges"] as? NSNumber)?.boolValue == true,
              (model["byte_fallback"] as? NSNumber)?.boolValue != true else {
            throw Qwen4TokenizerError.unexpectedTokenizer("model is not byte-level BPE with ignore_merges")
        }
        guard let pre = root["pre_tokenizer"] as? [String: Any],
              pre["type"] as? String == "Sequence",
              let steps = pre["pretokenizers"] as? [[String: Any]], steps.count == 2,
              steps[0]["type"] as? String == "Split",
              (steps[0]["pattern"] as? [String: Any])?["Regex"] as? String == pretokenizePattern,
              steps[0]["behavior"] as? String == "Isolated",
              steps[1]["type"] as? String == "ByteLevel",
              (steps[1]["use_regex"] as? NSNumber)?.boolValue == false else {
            throw Qwen4TokenizerError.unexpectedTokenizer("pre_tokenizer is not Split(pinned regex) + ByteLevel")
        }
    }

    // MARK: Encoding

    /// Plain text: control-token strings stay text (tiktoken
    /// `encode(text, disallowed_special=())`, the encoder's data segments).
    public func encode(_ text: String) -> [Int32] {
        var out: [Int32] = []
        encodeOrdinary(text, into: &out)
        return out
    }

    /// Scaffolding: control-token strings become control tokens (tiktoken
    /// `encode(text, allowed_special="all")`).
    public func encodeAllowingSpecial(_ text: String) -> [Int32] {
        var out: [Int32] = []
        var plainStart = text.startIndex
        var index = text.startIndex
        while index < text.endIndex {
            if text[index] == "<", let (special, id) = specialToken(at: index, in: text) {
                encodeOrdinary(String(text[plainStart..<index]), into: &out)
                out.append(id)
                index = text.index(index, offsetBy: special.count)
                plainStart = index
            } else {
                index = text.index(after: index)
            }
        }
        encodeOrdinary(String(text[plainStart...]), into: &out)
        return out
    }

    public func encode(segments: [Qwen4ChatSegment]) -> [Int32] {
        segments.flatMap { $0.allowSpecial ? encodeAllowingSpecial($0.text) : encode($0.text) }
    }

    /// The official `apply_chat_template(..., tokenize=True)`.
    public func encodeChat(_ messages: [Qwen4ChatMessage],
                           tools: [String] = [],
                           addGenerationPrompt: Bool = true,
                           enableThinking: Bool? = nil,
                           reasoningEffort: Qwen4ReasoningEffort? = nil,
                           preserveThinking: Bool = true) throws -> [Int32] {
        encode(segments: try Qwen4ChatEncoder.segments(
            messages, tools: tools, addGenerationPrompt: addGenerationPrompt,
            enableThinking: enableThinking, reasoningEffort: reasoningEffort,
            preserveThinking: preserveThinking))
    }

    /// See `Qwen4ChatEncoder.userContinuationSegments`. Starts with `<|im_end|>`.
    public func encodeUserContinuation(_ content: String, effort: Qwen4ReasoningEffort) -> [Int32] {
        encode(segments: Qwen4ChatEncoder.userContinuationSegments(content, effort: effort))
    }

    private func specialToken(at index: String.Index, in text: String) -> (String, Int32)? {
        let rest = text[index...]
        // Specials are short; the longest named one is 22 characters.
        guard let close = rest.prefix(32).firstIndex(of: ">") else { return nil }
        let candidate = String(rest[...close])
        return specialIDs[candidate].map { (candidate, $0) }
    }

    private func encodeOrdinary(_ text: String, into out: inout [Int32]) {
        guard !text.isEmpty else { return }
        let ns = text as NSString
        regex.enumerateMatches(in: text, range: NSRange(location: 0, length: ns.length)) { match, _, _ in
            guard let range = match?.range, range.length > 0 else { return }
            let piece = Array(ns.substring(with: range).utf8)
            if let id = ranks[Data(piece)] {
                out.append(id)
            } else {
                bytePairEncode(piece, into: &out)
            }
        }
    }

    /// tiktoken's `byte_pair_encode`: merge the adjacent pair whose bytes have
    /// the lowest rank, leftmost on ties, until no pair is in the vocabulary.
    private func bytePairEncode(_ piece: [UInt8], into out: inout [Int32]) {
        let none = Int32.max
        func rank(_ lower: Int, _ upper: Int) -> Int32 {
            ranks[Data(piece[lower..<upper])] ?? none
        }
        // starts[i] is where part i begins; starts.last == piece.count.
        // pairRank[i] ranks parts i and i + 1 merged.
        var starts = Array(0...piece.count)
        var pairRank = [Int32](repeating: none, count: piece.count)
        for i in 0..<(piece.count - 1) { pairRank[i] = rank(i, i + 2) }
        while true {
            var best = none
            var bestIndex = -1
            for i in 0..<(starts.count - 2) where pairRank[i] < best {
                best = pairRank[i]
                bestIndex = i
            }
            guard bestIndex >= 0 else { break }
            let i = bestIndex
            starts.remove(at: i + 1)
            pairRank.remove(at: i + 1)
            pairRank[i] = i + 2 < starts.count ? rank(starts[i], starts[i + 2]) : none
            if i > 0 { pairRank[i - 1] = rank(starts[i - 1], starts[i + 1]) }
        }
        for i in 0..<(starts.count - 1) {
            // Every part is a single byte or a slice whose rank was found.
            out.append(ranks[Data(piece[starts[i]..<starts[i + 1]])]!)
        }
    }

    // MARK: Decoding

    /// The bytes token `id` contributes. A special or reserved slot gives its
    /// text unless `skipSpecialTokens`; an out-of-range ID gives nil.
    public func bytes(for id: Int32, skipSpecialTokens: Bool = true) -> Data? {
        let base = Qwen4SpecialTokens.baseVocabularySize
        guard id >= 0, Int(id) < Qwen4SpecialTokens.vocabularySize else { return nil }
        if Int(id) < base { return tokenBytes[Int(id)] }
        return skipSpecialTokens ? Data() : Data(specialTexts[Int(id) - base].utf8)
    }

    public func isSpecial(_ id: Int32) -> Bool {
        Int(id) >= Qwen4SpecialTokens.baseVocabularySize && Int(id) < Qwen4SpecialTokens.vocabularySize
    }

    /// The ID of a control-token string such as `"<think>"`.
    public func specialTokenID(_ text: String) -> Int32? { specialIDs[text] }

    /// tiktoken `decode`: the bytes joined, invalid UTF-8 replaced with U+FFFD.
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var bytes = Data()
        for id in ids {
            if let piece = self.bytes(for: id, skipSpecialTokens: skipSpecialTokens) { bytes.append(piece) }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// GPT-2's `bytes_to_unicode`, inverted: scalar value → byte, or -1.
    static let byteDecoder: [Int16] = {
        var printable = Array(0x21...0x7E) + Array(0xA1...0xAC) + Array(0xAE...0xFF)
        var scalars = printable
        var next = 256
        for byte in 0..<256 where !printable.contains(byte) {
            printable.append(byte)
            scalars.append(next)
            next += 1
        }
        var table = [Int16](repeating: -1, count: next)
        for (byte, scalar) in zip(printable, scalars) { table[scalar] = Int16(byte) }
        return table
    }()
}

// MARK: - Streaming output

/// Streaming decoder: emits text as soon as its UTF-8 is complete, so a
/// codepoint split across tokens comes out with the token that finishes it.
/// The concatenation of `push` results and `flush()` equals `decode`.
public struct Qwen4Detokenizer: Sendable {
    let tokenizer: Qwen4Tokenizer
    let skipSpecialTokens: Bool
    private var pending: [UInt8] = []

    public init(tokenizer: Qwen4Tokenizer, skipSpecialTokens: Bool = true) {
        self.tokenizer = tokenizer
        self.skipSpecialTokens = skipSpecialTokens
    }

    public mutating func push(_ id: Int32) -> String {
        guard let bytes = tokenizer.bytes(for: id, skipSpecialTokens: skipSpecialTokens) else { return "" }
        pending.append(contentsOf: bytes)
        let cut = Self.completePrefixLength(pending)
        guard cut > 0 else { return "" }
        let text = String(decoding: pending[..<cut], as: UTF8.self)
        pending.removeFirst(cut)
        return text
    }

    /// Whatever is held, with an unfinished sequence replaced by U+FFFD.
    public mutating func flush() -> String {
        defer { pending.removeAll() }
        return String(decoding: pending, as: UTF8.self)
    }

    /// Length of the prefix that ends before a trailing, possibly unfinished
    /// multi-byte sequence.
    static func completePrefixLength(_ bytes: [UInt8]) -> Int {
        var index = bytes.count - 1
        let floor = max(0, bytes.count - 3)
        while index >= floor {
            let byte = bytes[index]
            if byte & 0xC0 == 0x80 { index -= 1; continue }   // continuation byte
            let needed = byte < 0x80 ? 1 : byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1
            return bytes.count - index < needed ? index : bytes.count
        }
        return bytes.count
    }
}

/// Routes generated tokens to reasoning, answer and tool-call text by the
/// control tokens between them. Start it in `.reasoning` when the prompt ended
/// with an open `<think>`, `.content` when it ended with `<think></think>`.
public struct Qwen4OutputRouter: Sendable {
    public enum Channel: Sendable, Equatable { case reasoning, content, toolCall }
    public struct Delta: Sendable, Equatable {
        public let channel: Channel
        public let text: String
    }

    public private(set) var channel: Channel
    public private(set) var finished = false
    private var detokenizer: Qwen4Detokenizer

    public init(tokenizer: Qwen4Tokenizer, startingIn channel: Channel) {
        self.channel = channel
        self.detokenizer = Qwen4Detokenizer(tokenizer: tokenizer, skipSpecialTokens: true)
    }

    public init(tokenizer: Qwen4Tokenizer, promptEffort: Qwen4ReasoningEffort) {
        self.init(tokenizer: tokenizer, startingIn: promptEffort == .off ? .content : .reasoning)
    }

    /// Text `id` completes, in the channel it belongs to. A control token
    /// commits held bytes to the channel before it switches.
    public mutating func push(_ id: Int32) -> [Delta] {
        guard !finished else { return [] }
        let next: Channel?
        switch id {
        case Qwen4SpecialTokens.think: next = .reasoning
        case Qwen4SpecialTokens.thinkEnd, Qwen4SpecialTokens.toolCallEnd: next = .content
        case Qwen4SpecialTokens.toolCall: next = .toolCall
        case _ where Qwen4SpecialTokens.stopTokenIDs.contains(id):
            finished = true
            next = nil
        default:
            let text = detokenizer.push(id)
            return text.isEmpty ? [] : [Delta(channel: channel, text: text)]
        }
        let held = detokenizer.flush()
        let deltas = held.isEmpty ? [] : [Delta(channel: channel, text: held)]
        if let next { channel = next }
        return deltas
    }

    public mutating func flush() -> [Delta] {
        let held = detokenizer.flush()
        return held.isEmpty ? [] : [Delta(channel: channel, text: held)]
    }
}

/// `parse_assistant_response_ids`: split a finished assistant body into
/// reasoning, answer and tool calls. Pass the body as the model saw it, with
/// the prompt's prefilled `<think>` (and `</think>`) in front.
public struct Qwen4AssistantResponse: Sendable, Equatable {
    public struct ParsedToolCall: Sendable, Equatable {
        public let name: String
        /// Parameter values as written. The reference tries `json.loads` on
        /// each and keeps the text when that fails; that step is the caller's.
        public let arguments: [Qwen4ToolArgument]
    }

    public let reasoning: String?
    public let content: String?
    public let toolCalls: [ParsedToolCall]

    public static func parse(_ body: [Int32], tokenizer: Qwen4Tokenizer) throws -> Qwen4AssistantResponse {
        var ids = body
        if let end = ids.firstIndex(of: Qwen4SpecialTokens.imEnd) { ids = Array(ids[..<end]) }
        func decode(_ range: Range<Int>) -> String { tokenizer.decode(Array(ids[range]), skipSpecialTokens: false) }

        var reasoning: String?
        var start = 0
        if ids.first == Qwen4SpecialTokens.think {
            guard let close = ids[1...].firstIndex(of: Qwen4SpecialTokens.thinkEnd) else {
                throw Qwen4TokenizerError.incompleteAssistantBlock("missing </think>")
            }
            reasoning = decode(1..<close)
            start = close + 1
        }
        let first = ids[start...].firstIndex(of: Qwen4SpecialTokens.toolCall) ?? ids.count
        let prefix = decode(start..<first)
        var calls: [ParsedToolCall] = []
        var position = first
        while position < ids.count {
            guard let close = ids[(position + 1)...].firstIndex(of: Qwen4SpecialTokens.toolCallEnd) else {
                throw Qwen4TokenizerError.incompleteAssistantBlock("missing </tool_call>")
            }
            calls.append(try parseToolCall(decode((position + 1)..<close)))
            position = ids[(close + 1)...].firstIndex(of: Qwen4SpecialTokens.toolCall) ?? ids.count
        }
        return Qwen4AssistantResponse(reasoning: reasoning, content: prefix.isEmpty ? nil : prefix, toolCalls: calls)
    }

    static let toolCallRegex = try! NSRegularExpression(
        pattern: #"\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z"#, options: [.dotMatchesLineSeparators])
    static let parameterRegex = try! NSRegularExpression(
        pattern: #"(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>"#, options: [.dotMatchesLineSeparators])

    /// `inner` is the text between `<tool_call>` and `</tool_call>`.
    static func parseToolCall(_ inner: String) throws -> ParsedToolCall {
        let ns = inner as NSString
        guard let match = toolCallRegex.firstMatch(in: inner, range: NSRange(location: 0, length: ns.length)) else {
            throw Qwen4TokenizerError.incompleteAssistantBlock("invalid tool-call function/parameter markup")
        }
        let name = ns.substring(with: match.range(at: 1))
        let body = ns.substring(with: match.range(at: 2))
        let bodyNS = body as NSString
        var arguments: [Qwen4ToolArgument] = []
        for parameter in parameterRegex.matches(in: body, range: NSRange(location: 0, length: bodyNS.length)) {
            arguments.append(Qwen4ToolArgument(name: bodyNS.substring(with: parameter.range(at: 1)),
                                               value: bodyNS.substring(with: parameter.range(at: 2))))
        }
        return ParsedToolCall(name: name, arguments: arguments)
    }
}
