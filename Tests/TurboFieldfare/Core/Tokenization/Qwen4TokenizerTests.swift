import Foundation
import Testing
@testable import TurboFieldfare

// Goldens come from the official Qwen4 tokenizer (tiktoken over
// `tiktoken.model` + `encoding_qwen4.py` from huggingface.co/Qwen/Qwen4-35B-A3B),
// produced offline by
// results/benchmark-results-2026-12-04-qwen4-port/tokenizer_goldens.py.
// The "Compat" arrays are the same rendered string tokenized in one pass by
// `tokenizers` over tokenizer-compat/tokenizer.json, kept to pin where the
// two paths differ.
//
// The suites that need the vocabulary look for `tokenizer.json` (20 MB, not
// checked in) in `$QWEN4_TOKENIZER_DIR`, then in
// `scratch/qwen4.gturbo/tokenizer/`, and are skipped when neither has it. Any
// copy works: unsloth/Qwen4-35B-A3B-MLX-4bit's `tokenizer.json` or the
// official `tokenizer-compat/tokenizer.json` (same content). Set
// `QWEN4_TOKENIZER_CORPUS` to a goldens JSON written with `--corpus` to run
// the larger differential check as well.

enum Qwen4TokenizerFixture {
    static let folder: URL? = {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let dir = ProcessInfo.processInfo.environment["QWEN4_TOKENIZER_DIR"], !dir.isEmpty {
            candidates.append(URL(fileURLWithPath: dir))
        }
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        candidates.append(root.appendingPathComponent("scratch/qwen4.gturbo/tokenizer"))
        return candidates.first { fm.fileExists(atPath: $0.appendingPathComponent("tokenizer.json").path) }
    }()

    static let tokenizer: Qwen4Tokenizer? = folder.flatMap { try? Qwen4Tokenizer(folder: $0) }

    static func require() throws -> Qwen4Tokenizer {
        try #require(tokenizer, "tokenizer.json found but failed to load")
    }
}

enum Qwen4Goldens {
    static let text: [(name: String, text: String, ids: [Int32])] = [
        ("ascii", "Hello, world! The quick brown fox jumps over the lazy dog.", [
            9419, 11, 1814, 0, 561, 3841, 13477, 37550, 33075, 888, 279, 15217,
            5388, 13,
        ]),
        ("russian", "Привет, мир! Съешь же ещё этих мягких французских булок, да выпей чаю.", [
            51844, 26125, 7921, 11, 160202, 0, 196551, 160694, 169892, 173011, 171864, 160334,
            148797, 189962, 150584, 151379, 171144, 11, 88645, 68553, 148298, 152132, 11577, 13,
        ]),
        ("chinese", "你好，世界！今天天气很好，我们去公园散步吧。", [
            109266, 3709, 96748, 6115, 97375, 101618, 98692, 3709, 116450, 99192, 112869, 97198,
            1710,
        ]),
        ("emoji", "Emoji: 👋🏽 🇺🇦 👨\u{200D}👩\u{200D}👧\u{200D}👦 ❤\u{FE0F} 🙂!", [
            89535, 25, 59720, 233, 9008, 237, 121, 10838, 229, 118, 9008, 229,
            99, 59720, 101, 373, 235, 9008, 239, 102, 373, 235, 9008, 239,
            100, 373, 235, 9008, 239, 99, 68089, 29545, 26594, 0,
        ]),
        ("code", "def merge(a, b):\n    if not a:\n        return b\n    return [x for x in a + b]  # TODO\n", [
            727, 10562, 2784, 11, 292, 1590, 198, 262, 413, 524, 264, 25,
            198, 285, 460, 292, 198, 262, 460, 498, 87, 364, 830, 303,
            264, 478, 292, 60, 220, 653, 5175, 198,
        ]),
        ("whitespace", "a  b   c\t\td\n\n\ne \r\n f    \n\n  \u{A0}end   ", [
            64, 220, 292, 256, 272, 197, 2611, 1358, 68, 2449, 281, 14379,
            256, 3966, 400, 262,
        ]),
        ("numbers", "In 2026, 3.14159 × 10^5 = 314159.", [
            623, 220, 17, 15, 17, 21, 11, 220, 18, 13, 16, 19,
            16, 20, 24, 23985, 220, 16, 15, 61, 20, 283, 220, 18,
            16, 19, 16, 20, 24, 13,
        ]),
        ("scripts", "Cafe\u{301} vs Café, Ελληνικά, العربية, हिन्दी, 日本語のテキスト", [
            34, 5468, 52033, 5972, 63457, 11, 150098, 164594, 159778, 11, 171405, 11,
            190488, 150127, 177453, 11, 220, 247359, 15303, 210342,
        ]),
        ("specials_as_text", "Literal <|im_end|> and <think> stay text.", [
            16839, 79790, 316, 6018, 91, 29, 321, 361, 26003, 29, 4565, 1414,
            13,
        ]),
        ("ignore_merges", "加拿大\n新加坡\n俱乐部\n不可思议", [
            108918, 198, 109160, 198, 104328, 198, 116769,
        ]),
        ("regex_edges", "IT'S it'Ll x\u{B}y\u{85}z\u{1C}w \u{2003}\u{2003}q\r\n\r\n", [
            922, 12887, 424, 88279, 75, 830, 199, 88, 126, 227, 89, 216,
            86, 618, 225, 373, 225, 80, 845,
        ]),
    ]

    // readme_example
    static let readme_exampleRendered = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think><|im_end|>\n<|im_start|>assistant\n<think>"
    static let readme_exampleIDs: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
        198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300,
        10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ]
    static let readme_exampleCompatIDs: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
        198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300,
        10278, 11140, 13, 220, 248068, 248046, 198, 248045, 74455, 198, 248068,
    ]
    // multi_turn_high
    static let multi_turn_highRendered = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>Simple arithmetic.</think>2 + 2 = 4.<|im_end|>\n<|im_start|>user\n\n\nAnd in Russian? Ответь кратко.\n<|im_end|>\n<|im_start|>assistant\n<think>"
    static let multi_turn_highIDs: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
        198, 248045, 8678, 198, 2523, 513, 264, 10631, 17313, 13, 248046, 198,
        248045, 846, 198, 3710, 369, 220, 17, 10, 17, 30, 248046, 198,
        248045, 74455, 198, 248068, 15893, 33633, 13, 248069, 17, 478, 220, 17,
        283, 220, 19, 13, 248046, 198, 248045, 846, 198, 271, 2939, 303,
        8260, 30, 180419, 4669, 233996, 13, 198, 248046, 198, 248045, 74455, 198,
        248068,
    ]
    static let multi_turn_highCompatIDs: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
        198, 248045, 8678, 198, 2523, 513, 264, 10631, 17313, 13, 248046, 198,
        248045, 846, 198, 3710, 369, 220, 17, 10, 17, 30, 248046, 198,
        248045, 74455, 198, 248068, 15893, 33633, 13, 248069, 17, 478, 220, 17,
        283, 220, 19, 13, 248046, 198, 248045, 846, 1358, 2939, 303, 8260,
        30, 180419, 4669, 233996, 13, 198, 248046, 198, 248045, 74455, 198, 248068,
    ]
    // thinking_off
    static let thinking_offRendered = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    static let thinking_offIDs: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046,
        198, 248045, 846, 198, 44240, 15131, 13, 248046, 198, 248045, 74455, 198,
        248068, 248069,
    ]
    // tool_turn
    static let tool_turnRendered = "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nSunny, 21 C.\n<|im_end|>\n<|im_start|>assistant\n<think>"
    static let tool_turnIDs: [Int32] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 3238, 13, 248046,
        198, 248045, 846, 198, 28034, 30, 248046, 198, 248045, 74455, 198, 248068,
        248069, 248058, 198, 27, 1628, 27362, 67017, 29, 198, 27, 15704, 28,
        8656, 29, 198, 57590, 198, 510, 15704, 29, 198, 510, 1628, 29,
        198, 248059, 248046, 198, 248045, 13766, 198, 50, 26415, 11, 220, 17,
        16, 351, 13, 198, 248046, 198, 248045, 74455, 198, 248068,
    ]
    static let multi_turn_highSegments: [(String, Bool)] = [
        ("<|im_start|>system\n", true), ("Reasoning effort is set to high.", false), ("<|im_end|>\n", true),
        ("<|im_start|>system\n", true), ("You are a helpful assistant.", false), ("<|im_end|>\n", true),
        ("<|im_start|>user\n", true), ("What is 2+2?", false), ("<|im_end|>\n", true),
        ("<|im_start|>assistant\n", true), ("<think>", true), ("Simple arithmetic.", false),
        ("</think>", true), ("2 + 2 = 4.", false), ("<|im_end|>", true), ("\n", true),
        ("<|im_start|>user\n", true), ("\n\nAnd in Russian? Ответь кратко.\n", false),
        ("<|im_end|>\n", true), ("<|im_start|>assistant\n", true), ("<think>", true),
    ]

    static let readmeMessages: [Qwen4ChatMessage] = [
        .user("Write a Python function to merge two sorted linked lists. <think>"),
    ]
    static let multiTurnMessages: [Qwen4ChatMessage] = [
        .system("You are a helpful assistant."),
        .user("What is 2+2?"),
        .assistant("\n\n2 + 2 = 4. ", reasoning: "\nSimple arithmetic.\n"),
        .user("\n\nAnd in Russian? Ответь кратко.\n"),
    ]
    static let thinkingOffMessages: [Qwen4ChatMessage] = [.user("Say hi.")]
    static let toolTurnMessages: [Qwen4ChatMessage] = [
        .user("Weather?"),
        .assistant("", toolCalls: [Qwen4ToolCall(
            name: "get_weather", arguments: [Qwen4ToolArgument(name: "city", value: "Paris")])]),
        .tool("Sunny, 21 C."),
    ]
}

@Suite("Qwen4 chat encoder")
struct Qwen4ChatEncoderTests {
    @Test("Rendered strings match the official encoder")
    func renderedStringsMatch() throws {
        #expect(try Qwen4ChatEncoder.render(Qwen4Goldens.readmeMessages, reasoningEffort: .high)
                == Qwen4Goldens.readme_exampleRendered)
        #expect(try Qwen4ChatEncoder.render(Qwen4Goldens.multiTurnMessages)
                == Qwen4Goldens.multi_turn_highRendered)
        #expect(try Qwen4ChatEncoder.render(Qwen4Goldens.thinkingOffMessages, enableThinking: false)
                == Qwen4Goldens.thinking_offRendered)
        #expect(try Qwen4ChatEncoder.render(Qwen4Goldens.toolTurnMessages, reasoningEffort: .low)
                == Qwen4Goldens.tool_turnRendered)
    }

    @Test("Segments and their special-token flags match the official encoder")
    func segmentsMatch() throws {
        let segments = try Qwen4ChatEncoder.segments(Qwen4Goldens.multiTurnMessages)
        #expect(segments.map(\.text) == Qwen4Goldens.multi_turn_highSegments.map(\.0))
        #expect(segments.map(\.allowSpecial) == Qwen4Goldens.multi_turn_highSegments.map(\.1))
    }

    @Test("Thinking controls follow THINKING_MAPPING")
    func thinkingMapping() throws {
        #expect(try Qwen4ReasoningEffort.effective(enableThinking: nil, reasoningEffort: nil) == .high)
        #expect(try Qwen4ReasoningEffort.effective(enableThinking: true, reasoningEffort: nil) == .high)
        #expect(try Qwen4ReasoningEffort.effective(enableThinking: false, reasoningEffort: nil) == .off)
        #expect(try Qwen4ReasoningEffort.effective(enableThinking: false, reasoningEffort: .off) == .off)
        for effort in Qwen4ReasoningEffort.allCases {
            #expect(try Qwen4ReasoningEffort.effective(enableThinking: nil, reasoningEffort: effort) == effort)
        }
        for effort in [Qwen4ReasoningEffort.xhigh, .high, .low] {
            #expect(try Qwen4ReasoningEffort.effective(enableThinking: true, reasoningEffort: effort) == effort)
            #expect(throws: Qwen4TokenizerError.self) {
                try Qwen4ReasoningEffort.effective(enableThinking: false, reasoningEffort: effort)
            }
        }
        #expect(throws: Qwen4TokenizerError.self) {
            try Qwen4ReasoningEffort.effective(enableThinking: true, reasoningEffort: .off)
        }
        #expect(Qwen4SamplingParameters.recommended(for: .high) == .thinking)
        #expect(Qwen4SamplingParameters.recommended(for: .off) == .nonThinking)
        #expect(Qwen4SamplingParameters.thinking.temperature == 1.0)
        #expect(Qwen4SamplingParameters.thinking.topP == 0.95)
        #expect(Qwen4SamplingParameters.thinking.topK == 20)
    }

    @Test("preserveThinking false drops reasoning before the last user turn only")
    func preserveThinkingFalse() throws {
        let messages: [Qwen4ChatMessage] = [
            .user("a"), .assistant("b", reasoning: "early"), .user("c"), .assistant("d", reasoning: "late"),
        ]
        let kept = try Qwen4ChatEncoder.render(messages, addGenerationPrompt: false)
        let dropped = try Qwen4ChatEncoder.render(messages, addGenerationPrompt: false, preserveThinking: false)
        #expect(kept.contains("<think>early</think>b"))
        #expect(dropped.contains("<think></think>b"))
        #expect(dropped.contains("<think>late</think>d"))
    }

    @Test("Developer renders as system; assistant text is stripped the Python way")
    func rolesAndStrip() throws {
        let developer = try Qwen4ChatEncoder.render([.init(role: .developer, content: "rules")])
        #expect(developer.contains("<|im_start|>system\nrules<|im_end|>\n"))
        #expect(Qwen4ChatEncoder.pythonStrip("\u{1C} x \u{3000}\u{85}") == "x")
        #expect(Qwen4ChatEncoder.pythonStrip("\u{200B}x") == "\u{200B}x")
        // User content is not stripped.
        let user = try Qwen4ChatEncoder.render([.user("  hi  ")])
        #expect(user.contains("user\n  hi  <|im_end|>"))
    }

    @Test("A user continuation is what a full render adds after the reply")
    func continuationIsRenderSuffix() throws {
        let first: [Qwen4ChatMessage] = [.user("Hi")]
        for effort in Qwen4ReasoningEffort.allCases {
            // With thinking off the prompt prefills `<think></think>`, so the
            // reply that matches a history render has no reasoning.
            let reasoning = effort == .off ? nil : "Greet."
            let full = first + [.assistant("Hello!", reasoning: reasoning), .user("Bye")]
            let prompt = try Qwen4ChatEncoder.render(first, reasoningEffort: effort)
            let reply = (reasoning.map { $0 + "</think>" } ?? "") + "Hello!"
            let continuation = Qwen4ChatEncoder.userContinuationSegments("Bye", effort: effort)
                .map(\.text).joined()
            #expect(prompt + reply + continuation
                    == (try Qwen4ChatEncoder.render(full, reasoningEffort: effort)), "effort \(effort)")
        }
    }

    @Test("The pipeline check accepts the pinned tokenizer.json shape and rejects others")
    func pipelineCheck() throws {
        func root(pattern: String = Qwen4Tokenizer.pretokenizePattern,
                  normalizer: Any = NSNull()) -> [String: Any] {
            ["normalizer": normalizer,
             "pre_tokenizer": ["type": "Sequence", "pretokenizers": [
                ["type": "Split", "pattern": ["Regex": pattern], "behavior": "Isolated", "invert": false],
                ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false],
             ]]]
        }
        let model: [String: Any] = ["type": "BPE", "ignore_merges": true, "byte_fallback": false]
        try Qwen4Tokenizer.verifyPipeline(root: root(), model: model)
        #expect(throws: Qwen4TokenizerError.self) {
            try Qwen4Tokenizer.verifyPipeline(root: root(pattern: #"\s+"#), model: model)
        }
        #expect(throws: Qwen4TokenizerError.self) {
            try Qwen4Tokenizer.verifyPipeline(root: root(normalizer: ["type": "NFC"]), model: model)
        }
        var noIgnore = model
        noIgnore["ignore_merges"] = false
        #expect(throws: Qwen4TokenizerError.self) {
            try Qwen4Tokenizer.verifyPipeline(root: root(), model: noIgnore)
        }
    }

    @Test("The streaming decoder holds only an unfinished UTF-8 tail")
    func completePrefixLength() {
        let smile = Array("🙂".utf8)   // F0 9F 99 82
        #expect(Qwen4Detokenizer.completePrefixLength([]) == 0)
        #expect(Qwen4Detokenizer.completePrefixLength([0x61]) == 1)
        #expect(Qwen4Detokenizer.completePrefixLength([0x61] + smile.prefix(1)) == 1)
        #expect(Qwen4Detokenizer.completePrefixLength([0x61] + smile.prefix(3)) == 1)
        #expect(Qwen4Detokenizer.completePrefixLength([0x61] + smile) == 5)
        #expect(Qwen4Detokenizer.completePrefixLength(Array(Array("é".utf8).prefix(1))) == 0)
    }
}

@Suite("Qwen4 tokenizer", .serialized,
       .enabled(if: Qwen4TokenizerFixture.folder != nil,
                "needs tokenizer.json in $QWEN4_TOKENIZER_DIR or scratch/qwen4.gturbo/tokenizer"))
struct Qwen4TokenizerTests {
    @Test("Plain text encodes to the official IDs and decodes back")
    func textGoldens() throws {
        let tok = try Qwen4TokenizerFixture.require()
        for (name, text, ids) in Qwen4Goldens.text {
            #expect(tok.encode(text) == ids, "\(name)")
            #expect(tok.decode(ids) == text, "\(name)")
        }
    }

    @Test("Chat transcripts encode to the official IDs, not the one-pass compat IDs")
    func chatGoldens() throws {
        let tok = try Qwen4TokenizerFixture.require()
        let readme = try tok.encodeChat(Qwen4Goldens.readmeMessages, reasoningEffort: .high)
        #expect(readme == Qwen4Goldens.readme_exampleIDs)
        #expect(readme != Qwen4Goldens.readme_exampleCompatIDs)
        let multi = try tok.encodeChat(Qwen4Goldens.multiTurnMessages)
        #expect(multi == Qwen4Goldens.multi_turn_highIDs)
        #expect(multi != Qwen4Goldens.multi_turn_highCompatIDs)
        #expect(try tok.encodeChat(Qwen4Goldens.thinkingOffMessages, enableThinking: false)
                == Qwen4Goldens.thinking_offIDs)
        #expect(try tok.encodeChat(Qwen4Goldens.toolTurnMessages, reasoningEffort: .low)
                == Qwen4Goldens.tool_turnIDs)
        // The one-pass encoding of the rendered string is the compat path's.
        #expect(tok.encodeAllowingSpecial(Qwen4Goldens.readme_exampleRendered)
                == Qwen4Goldens.readme_exampleCompatIDs)
        #expect(tok.encodeAllowingSpecial(Qwen4Goldens.multi_turn_highRendered)
                == Qwen4Goldens.multi_turn_highCompatIDs)
    }

    @Test("Special tokens resolve to the pinned IDs")
    func specialTokens() throws {
        let tok = try Qwen4TokenizerFixture.require()
        for (text, id) in Qwen4SpecialTokens.pinned {
            #expect(tok.specialTokenID(text) == id, "\(text)")
            #expect(tok.decode([id], skipSpecialTokens: false) == text)
            #expect(tok.decode([id]) == "")
        }
        #expect(tok.specialTokenID("<|reserved_token_248100|>") == 248_100)
        #expect(tok.stopTokenIDs == [248_046, 248_044])
        #expect(tok.encodeAllowingSpecial("<|im_start|>user\n") == [248_045, 846, 198])
        #expect(tok.encode("<|im_start|>").contains(248_045) == false)
        #expect(tok.decode([248_320, -1, 9419]) == "Hello")
    }

    @Test("Streaming decode equals batch decode and holds split codepoints")
    func streaming() throws {
        let tok = try Qwen4TokenizerFixture.require()
        for (name, text, ids) in Qwen4Goldens.text {
            var detok = Qwen4Detokenizer(tokenizer: tok)
            var streamed = ""
            for id in ids { streamed += detok.push(id) }
            streamed += detok.flush()
            #expect(streamed == text, "\(name)")
        }
        // " 👋" is 59720 (20 F0 9F 91) + 233 (8B): the space comes out at
        // once, the emoji with the token that finishes it.
        var detok = Qwen4Detokenizer(tokenizer: tok)
        #expect(detok.push(59720) == " ")
        #expect(detok.push(233) == "👋")
    }

    @Test("A continuation's tokens are what a full encode adds after the reply")
    func continuationTokens() throws {
        let tok = try Qwen4TokenizerFixture.require()
        let first: [Qwen4ChatMessage] = [.system("Be brief."), .user("Привет!")]
        let full = first + [.assistant("Здравствуйте.", reasoning: "Greeting."), .user("\nКак дела?")]
        let prompt = try tok.encodeChat(first)
        let reply = tok.encode("Greeting.") + [Qwen4SpecialTokens.thinkEnd] + tok.encode("Здравствуйте.")
        let continuation = tok.encodeUserContinuation("\nКак дела?", effort: .high)
        #expect(continuation.first == Qwen4SpecialTokens.imEnd)
        #expect(prompt + reply + continuation == (try tok.encodeChat(full)))
    }

    @Test("The router splits reasoning, answer and tool calls by control token")
    func router() throws {
        let tok = try Qwen4TokenizerFixture.require()
        let call = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
        let body = tok.encode("Check 🙂") + [Qwen4SpecialTokens.thinkEnd] + tok.encode("Sure.")
            + [Qwen4SpecialTokens.toolCall] + tok.encode(call) + [Qwen4SpecialTokens.toolCallEnd]
            + [Qwen4SpecialTokens.imEnd] + tok.encode("ignored")
        var router = Qwen4OutputRouter(tokenizer: tok, promptEffort: .high)
        var text: [Qwen4OutputRouter.Channel: String] = [:]
        for id in body {
            for delta in router.push(id) { text[delta.channel, default: ""] += delta.text }
        }
        for delta in router.flush() { text[delta.channel, default: ""] += delta.text }
        #expect(router.finished)
        #expect(text[.reasoning] == "Check 🙂")
        #expect(text[.content] == "Sure.")
        #expect(text[.toolCall] == call)

        let parsed = try Qwen4AssistantResponse.parse([Qwen4SpecialTokens.think] + body, tokenizer: tok)
        #expect(parsed.reasoning == "Check 🙂")
        #expect(parsed.content == "Sure.")
        #expect(parsed.toolCalls == [.init(name: "get_weather",
                                           arguments: [Qwen4ToolArgument(name: "city", value: "Paris")])])
        #expect(throws: Qwen4TokenizerError.self) {
            try Qwen4AssistantResponse.parse([Qwen4SpecialTokens.think] + tok.encode("no end"), tokenizer: tok)
        }
    }

    @Test("Corpus differential against the official tokenizer",
          .enabled(if: ProcessInfo.processInfo.environment["QWEN4_TOKENIZER_CORPUS"] != nil))
    func corpus() throws {
        let tok = try Qwen4TokenizerFixture.require()
        let path = try #require(ProcessInfo.processInfo.environment["QWEN4_TOKENIZER_CORPUS"])
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let root = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let cases = try #require(root["corpus"] as? [[String: Any]])
        var mismatches = 0
        for entry in cases {
            let text = try #require(entry["text"] as? String)
            let ids = try #require(entry["ids"] as? [NSNumber]).map { Int32($0.intValue) }
            if tok.encode(text) != ids {
                mismatches += 1
                Issue.record("mismatch on \(text.prefix(60).debugDescription)")
            }
        }
        #expect(mismatches == 0, "\(mismatches) of \(cases.count) paragraphs differ")
    }
}
