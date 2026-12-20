import Foundation
import TurboFieldfareAppCore

/// `--context-fill-check`: grows one chat through the chat's own `AppModel`
/// until it holds more than `target` tokens (default 2,300; `--fill-target N`),
/// a message is refused, or the turn limit has run (14; `--fill-max-turns N`),
/// then logs where it stopped. A smoke test that the app's context reaches
/// its size for the model the app is on, with the app's own settings, or with
/// the context set for the run by `--fill-context N`. Writes
/// `Documents/decode-context-fill-<stamp>.log`.
///
/// Test-only, like `--background-generation-check`, and it leaves the phone
/// as it found it: the chat it wrote is deleted, and a context set by
/// `--fill-context` is put back. If iOS ends the app mid-run, the context
/// stays as set: `--fill-context <old> --fill-target 0` puts it back and
/// keeps it, without loading the model or running a turn.
@MainActor
enum ContextFillCheck {
    static let isRequested = LaunchArguments.all.contains("--context-fill-check")

    private static let prompts = [
        "Write a detailed essay of about 700 words on the history of the bicycle, "
            + "from the draisine to modern carbon racing bikes.",
        "Now write about 700 words on how bicycle gears work, from single speeds to "
            + "derailleurs and hub gears.",
        "Next, about 700 words on the history of bicycle tyres, from solid rubber to "
            + "tubeless.",
        "In one paragraph: what was the first thing I asked you to write about?",
        "Then about 500 words on bicycle safety equipment.",
    ]
    /// Sent after `prompts` run out, so `--fill-target 8000` can fill an 8K
    /// chat the way a person does (results/validation-results-2026-12-20-ios-qwen4-realuse-25/).
    private static let continuation =
        "Continue with another 1,500 words on a different aspect of bicycles."
    private static let defaultMaxTurns = 14

    static func run(_ model: AppModel) async {
        let log = RunLog(label: "context-fill")
        func emit(_ event: String, _ detail: String = "") { log.write(event, detail) }
        let args = LaunchArguments.all
        func number(after flag: String) -> Int? {
            args.firstIndex(of: flag).flatMap { $0 + 1 < args.count ? Int(args[$0 + 1]) : nil }
        }
        let target = number(after: "--fill-target") ?? 2_300
        let maxTurns = max(1, number(after: "--fill-max-turns") ?? defaultMaxTurns)
        func kv() -> Int? { model.history.selection.flatMap { model.history.entry($0)?.kvTokens } }

        // Through the settings, as Settings sets it, before the load.
        let key = model.settingsModelKey
        let storedContext = model.generationSettings(forModelKey: key).contextTokens
        if let context = number(after: "--fill-context"), context != storedContext {
            model.updateGenerationSettings(forModelKey: key) { $0.contextTokens = context }
            emit("context-set", "from=\(storedContext) to=\(model.maxContextTokens)")
        }
        // A target of 0 only sets the context; the `defer` below would undo it.
        guard target > 0 else {
            return emit("done", "context-kept=\(model.generationSettings(forModelKey: key).contextTokens)")
        }
        defer {
            if model.generationSettings(forModelKey: key).contextTokens != storedContext {
                model.updateGenerationSettings(forModelKey: key) { $0.contextTokens = storedContext }
                emit("context-restored", "to=\(model.generationSettings(forModelKey: key).contextTokens)")
            }
        }

        if !model.loadState.isReady { model.loadModel() }
        while !(model.loadState.isReady || model.loadState.isFailed) {
            try? await Task.sleep(for: .milliseconds(500))
        }
        guard model.loadState.isReady else { return emit("abort", "load failed: \(model.loadState)") }
        emit("loaded", "model=\(model.settingsModelKey) context=\(model.maxContextTokens) "
            + "effective=\(model.effectiveMaxContextTokens) slots=\(model.runtimeOptions.expertCacheSlots) "
            + "target=\(target) max-turns=\(maxTurns)")

        model.newChat()
        for turn in 1...maxTurns {
            model.promptText = turn <= prompts.count ? prompts[turn - 1] : continuation
            guard model.canRun else {
                emit("refused", "turn=\(turn) kv=\(kv().map(String.init) ?? "nil") canRun=false")
                break
            }
            model.send()
            while !model.isTurnInFlight && model.error == nil {
                try? await Task.sleep(for: .milliseconds(100))
            }
            while model.isTurnInFlight { try? await Task.sleep(for: .seconds(1)) }
            // The stored entry's count lands after the turn is saved.
            try? await Task.sleep(for: .seconds(2))
            let error = model.error.map { String(describing: $0) } ?? "none"
            emit("turn", "turn=\(turn) kv=\(kv().map(String.init) ?? "nil") "
                + "chars=\(model.outputText.count) error=\(error) "
                + "state=\(model.openedConversationState)")
            if model.error != nil { break }
            if let k = kv(), k > target { break }
        }
        let final = kv() ?? 0
        emit(final > target ? "passed" : "fell-short", "kv=\(final) target=\(target)")

        try? await Task.sleep(for: .seconds(2))
        if let id = model.history.selection {
            model.newChat()
            model.deleteConversation(id: id)
            emit("done", "deleted the chat")
        } else {
            emit("done", "no stored chat to delete")
        }
    }
}
