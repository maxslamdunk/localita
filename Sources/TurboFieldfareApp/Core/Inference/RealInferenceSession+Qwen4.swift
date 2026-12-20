import Foundation
import TurboFieldfare

/// The loaded Qwen4 model and its one conversation. Owned by
/// `RealInferenceSession`, which holds either this or the Gemma objects,
/// never both.
final class Qwen4SessionState: @unchecked Sendable {
    let key: SessionLoadKey
    let engine: Qwen4Engine
    let tokenizer: Qwen4Tokenizer
    let conversation: Qwen4Conversation

    init(key: SessionLoadKey, engine: Qwen4Engine, tokenizer: Qwen4Tokenizer) {
        self.key = key
        self.engine = engine
        self.tokenizer = tokenizer
        self.conversation = Qwen4Conversation(engine: engine, tokenizer: tokenizer)
    }

    func resetConversation() { conversation.reset() }

    var hasConversation: Bool { conversation.kvTokenCount > 0 }

    /// Whether `other` asks for this same load. The logits-head flag is a
    /// Gemma control; Qwen4 always computes the full head.
    func serves(_ other: SessionLoadKey) -> Bool {
        key.directory == other.directory
            && Qwen4SessionState.context(for: other) == engine.maxContext
            && key.options.expertCacheSlots == other.options.expertCacheSlots
    }

    /// The app's context setting, capped at what the runtime allocates.
    static func context(for key: SessionLoadKey) -> Int {
        min(key.maxContext, Qwen4Engine.maxContextLimit)
    }

    /// Most expert slots Qwen4 gets on a phone under 12 GB.
    static let smallPhoneSlotCap = 16

    /// The slot setting, capped at 16 below 12 GB. It counts memory in units
    /// of the former affine expert size: on the i-quant experts the engine
    /// fits more slots in it (`Qwen4Engine`'s `slotsAsSettingMemory`). iOS wires Qwen4's whole
    /// resident buffer (2.52 GB), so on the 8 GB iPhone 17 it was killed at
    /// 24 slots and at 16 with the embedding table still in that buffer. At
    /// 16 slots with the table read by `pread`, wired memory stayed at
    /// 5.32–5.43 GB and seven runs finished; 16 cost 5.5% tok/s against 24
    /// (`results/benchmark-results-2026-12-05-ios-qwen4-slots16/`,
    /// `…-qwen4-embedding-off-gpu/`). 12 GB phones keep the setting.
    static func slots(requested: Int, physicalMemoryBytes: UInt64) -> Int {
        BenchmarkSweep.isOffered(physicalMemoryBytes: physicalMemoryBytes)
            ? requested : min(requested, smallPhoneSlotCap)
    }

    /// The `-Qwen4IQSlots N` launch argument: i-quant slots per layer, taken
    /// literally as the harness's `--slots` is, to try a slot count in the
    /// app itself. It lives only in the launch's argument domain, so nothing
    /// is saved: a launch from the Home Screen goes back to the setting.
    static let iqSlotsArgument = "Qwen4IQSlots"

    /// The override in `arguments` (the argument domain), or nil. Values
    /// below 8 or above 256, the experts in a layer, are ignored.
    static func iqSlotsOverride(arguments: [String: Any]) -> Int? {
        let value = arguments[iqSlotsArgument]
        guard let n = (value as? NSNumber)?.intValue ?? (value as? String).flatMap({ Int($0) }),
              (8...256).contains(n) else { return nil }
        return n
    }

    static var iqSlotsOverride: Int? {
        iqSlotsOverride(arguments: UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain))
    }

    static func slots(for key: SessionLoadKey) -> Int {
        slots(requested: key.options.expertCacheSlots,
              physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory)
    }
}

extension RealInferenceSession {
    func ensureQwen4Loaded(key: SessionLoadKey,
                           onState: @Sendable (AppModelLoadState) -> Void) async throws {
        if let qwen4, qwen4.serves(key) {
            markLoaded(key)
            return
        }
        // One model alive at a time: drop the old one before mapping the new.
        qwen4 = nil
        await releaseGemmaState()
        let start = Date()
        do {
            onState(.loading(.validatingDirectory))
            onState(.loading(.tokenizer))
            let tokenizer: Qwen4Tokenizer
            do {
                tokenizer = try await Qwen4Tokenizer.load(
                    from: Qwen4Tokenizer.tokenizerFolder(forModelDirectory: key.directory))
            } catch {
                throw AppInferenceError.tokenizerUnavailable("\(error)")
            }
            try Task.checkCancellation()

            onState(.loading(.verifyingWeights))
            let configuration = try key.options.resolvedRuntimeConfiguration(forceLogitsHead: false)
            let context = try sharedMetalContext()
            onState(.loading(.preparingRunner))
            // The slot setting counts memory in units of the former affine
            // expert size: 16 of those hold 25 of today's experts. A `-Qwen4IQSlots` launch
            // argument replaces it with i-quant slots, taken literally.
            let override = Qwen4SessionState.iqSlotsOverride
            let engine = try Qwen4Engine(modelDirectory: key.directory, context: context,
                                         slots: override ?? Qwen4SessionState.slots(for: key),
                                         maxContext: Qwen4SessionState.context(for: key),
                                         slotsAsSettingMemory: override == nil)
            if let override {
                // stderr, unbuffered, so an attached console sees it at load.
                FileHandle.standardError.write(Data("qwen4-app-slots iq=\(override) (launch argument)\n".utf8))
            }
            // Off unless the user picked a threshold: it changes the output.
            try engine.setExpertSkip(missThreshold: configuration.expertSkipMissThreshold)
            try Task.checkCancellation()
            // Reads the resident weights into the file cache, so the first
            // prompt's GPU work does not fault them in page by page.
            try engine.warmResidentWeights(Qwen4Engine.defaultWarmup, isCancelled: { Task.isCancelled })
            try Task.checkCancellation()

            qwen4 = Qwen4SessionState(key: key, engine: engine, tokenizer: tokenizer)
            markLoaded(key)
            onState(.ready(modelDirectory: key.directory,
                           loadSeconds: Date().timeIntervalSince(start)))
        } catch is CancellationError {
            throw CancellationError()
        } catch let appError as AppInferenceError {
            onState(.failed(appError))
            throw appError
        } catch {
            let appError = AppInferenceError.modelLoadFailed("\(error)")
            onState(.failed(appError))
            throw appError
        }
    }

    func restoreQwen4Conversation(
        _ lineage: MultimodalConversationLineage,
        onProgress: @escaping @Sendable (RawDecodeProgress) -> Void
    ) throws -> Int {
        guard let qwen4 else { throw AppInferenceError.modelNotLoaded }
        qwen4.resetConversation()
        conversationTokens.withLock { $0 = 0 }
        guard lineage.images.isEmpty else {
            throw AppInferenceError.conversationRestoreFailed("this model reads text only")
        }
        do {
            try qwen4.conversation.restore(
                tokenIDs: lineage.tokenIDs,
                boundaryTokenIDs: lineage.uncommittedBoundary,
                boundaryNeedsReplay: lineage.boundaryNeedsReplay,
                checkCancellation: { try Task.checkCancellation() },
                onProgress: { event in
                    if case .prefill(let done, let total) = event {
                        onProgress(.prefill(done: done, total: total))
                    }
                })
        } catch is CancellationError {
            qwen4.resetConversation()
            throw CancellationError()
        } catch {
            qwen4.resetConversation()
            throw AppInferenceError.conversationRestoreFailed("\(error)")
        }
        let count = qwen4.conversation.kvTokenCount
        conversationTokens.withLock { $0 = count }
        return count
    }

    func runQwen4(request: AppGenerationRequest,
                  memorySampler: AppMemorySampler,
                  continuation: AsyncThrowingStream<AppInferenceEvent, Error>.Continuation) async {
        let clock = Qwen4TurnClock()
        memorySampler.resetPeak()
        _ = memorySampler.sample()
        do {
            try request.validate()
            guard request.imageAttachments.isEmpty else {
                throw AppInferenceError.invalidRequest("This model reads text only.")
            }
            let requestKey = SessionLoadKey(directory: request.modelDirectory,
                                            maxContext: request.maxContextTokens,
                                            options: request.runtimeOptions)
            guard let qwen4 else { throw AppInferenceError.modelNotLoaded }
            guard qwen4.serves(requestKey) else { throw AppInferenceError.reloadRequired }
            let conversation = qwen4.conversation
            if !request.continuesConversation {
                conversation.reset()
                conversationTokens.withLock { $0 = 0 }
            }

            let memoryLog = AppMemoryLog.shared
            let slots = qwen4.engine.slotCount, capacity = qwen4.engine.maxContext
            memoryLog?.record("generate-start", model: "qwen4", contextTokens: conversation.kvTokenCount,
                              contextCapacity: capacity, slots: slots)
            let ticker = memoryLog.map {
                AppMemoryLog.Ticker(log: $0, model: "qwen4", contextCapacity: capacity, slots: slots)
            }
            defer { ticker?.stop() }

            var router = Qwen4OutputRouter(
                tokenizer: qwen4.tokenizer,
                startingIn: Qwen4Conversation.firstChannel(enableThinking: request.enableThinking))
            let sampling = Qwen4Engine.Sampling(
                temperature: request.temperature,
                topP: request.topP ?? 1,
                topK: request.topK ?? 256,
                seed: UInt64.random(in: 0...UInt64.max))
            let gate = gpuWorkGate
            func emit(_ deltas: [Qwen4OutputRouter.Delta], index: Int) {
                var visible = "", thought = ""
                for d in deltas {
                    if d.channel == .reasoning { thought += d.text } else { visible += d.text }
                }
                guard !visible.isEmpty || !thought.isEmpty else { return }
                continuation.yield(.token(AppTokenEvent(
                    index: index,
                    textDelta: visible,
                    elapsedDecodeSeconds: clock.decodeSeconds,
                    thinkingDelta: thought)))
            }

            clock.prefillStart = Date()
            let turn = try conversation.send(
                request.prompt,
                enableThinking: request.enableThinking,
                maxNewTokens: request.maxNewTokens,
                sampling: sampling,
                shouldStop: { self.stopRequested.withLock { $0 } },
                checkCancellation: { try Task.checkCancellation() },
                onProgress: { event in
                    gate.endWaiting()
                    switch event {
                    case .prefill(let done, let total):
                        if done == total {
                            self.decodeBegan.withLock { $0 = true }
                            clock.decodeStart = Date()
                        }
                        continuation.yield(.prefillProgress(done: done, total: total))
                    case .token(let index, let id):
                        if clock.firstToken == nil { clock.firstToken = Date() }
                        clock.generated = index + 1
                        clock.noteToken()
                        ticker?.update(generated: index + 1)
                        if index % 8 == 0 { _ = memorySampler.sample() }
                        if AppMemoryLog.isTokenSample(index + 1) {
                            memoryLog?.record("generate", model: "qwen4", contextTokens: conversation.kvTokenCount,
                                              contextCapacity: capacity, slots: slots, generated: index + 1)
                        }
                        emit(router.push(id), index: index)
                    }
                })
            emit(router.flush(), index: max(turn.completionTokens - 1, 0))
            conversationTokens.withLock { $0 = turn.kvTokens }
            memoryLog?.record("generate-end", model: "qwen4", contextTokens: turn.kvTokens,
                              contextCapacity: capacity, slots: slots, generated: turn.completionTokens)

            let diagnostics = qwen4Diagnostics(request: request, memorySampler: memorySampler,
                                               clock: clock, turn: turn)
            continuation.yield(.finished(diagnostics))
            continuation.finish()
        } catch {
            AppMemoryLog.shared?.record(error is CancellationError ? "generate-cancelled" : "generate-failed",
                                        model: "qwen4", generated: clock.generated)
            let appError: AppInferenceError
            switch error {
            case is CancellationError:
                continuation.yield(.cancelled(qwen4PartialDiagnostics(
                    request: request, memorySampler: memorySampler, clock: clock, reason: .cancelled)))
                continuation.finish(throwing: AppInferenceError.cancelled)
                return
            case let e as AppInferenceError:
                appError = e
            case let e as Qwen4ConversationError:
                if case .contextExhausted(let prompt, let reserve, let maxContext) = e {
                    appError = .conversationContextExhausted(prompt: prompt, reserve: reserve,
                                                             maxContext: maxContext)
                } else {
                    appError = .invalidRequest(e.description)
                }
            default:
                appError = .unknown("\(error)")
            }
            let partial = clock.generated > 0
                ? qwen4PartialDiagnostics(request: request, memorySampler: memorySampler,
                                          clock: clock, reason: .failed)
                : nil
            continuation.yield(.failed(appError, partial: partial))
            continuation.finish(throwing: appError)
        }
    }

    private func qwen4Diagnostics(request: AppGenerationRequest, memorySampler: AppMemorySampler,
                                  clock: Qwen4TurnClock, turn: Qwen4Conversation.Turn) -> AppDiagnostics {
        _ = memorySampler.sample()
        let reason: AppStopReason
        switch turn.reason {
        case .endOfTurn: reason = .endOfTurn
        case .endOfText: reason = .eos
        case .maxTokens, .contextFull: reason = .maxTokens
        case .stopped: reason = .cancelled
        }
        // The last sampled token runs no forward.
        let forwards = Double(max(turn.completionTokens - 1, 0))
        let runner: AppRunnerDiagnostics? = forwards > 0
            ? AppRunnerDiagnostics(
                cb1MillisecondsPerToken: turn.cb1WaitSeconds * 1000 / forwards,
                ioMillisecondsPerToken: turn.ioSeconds * 1000 / forwards,
                expertCacheHitRate: turn.expertsRequested > 0
                    ? 1 - Double(turn.expertsMissed) / Double(turn.expertsRequested) : nil,
                expertCacheRequestsPerToken: Double(turn.expertsRequested) / forwards,
                expertReadsPerToken: Double(turn.expertsMissed) / forwards)
            : nil
        return AppDiagnostics(
            generatedTokens: turn.completionTokens,
            stopReason: reason,
            promptTokenCount: turn.promptTokenIDs.count,
            cachedPromptTokens: turn.cachedTokens,
            computedPrefillTokens: turn.computedPrefillTokens,
            conversationTokens: turn.kvTokens,
            promptTokenIDs: turn.promptTokenIDs,
            generatedTokenIDs: turn.generatedTokenIDs,
            boundaryTokenIDs: turn.boundaryTokenIDs,
            boundaryNeedsReplay: turn.boundaryNeedsReplay,
            prefillSeconds: turn.prefillSeconds,
            timeToFirstTokenSeconds: clock.timeToFirstToken,
            decodeSeconds: turn.decodeSeconds,
            tokensPerSecond: turn.decodeSeconds > 0
                ? Double(turn.completionTokens) / turn.decodeSeconds : 0,
            peakMemoryBytes: memorySampler.peakBytes,
            visionTowerMappedBytes: nil,
            runtimeOptions: request.runtimeOptions,
            prefill: nil,
            runner: runner)
    }

    private func qwen4PartialDiagnostics(request: AppGenerationRequest, memorySampler: AppMemorySampler,
                                         clock: Qwen4TurnClock, reason: AppStopReason) -> AppDiagnostics {
        _ = memorySampler.sample()
        let decode = clock.decodeSeconds
        return AppDiagnostics(
            generatedTokens: clock.generated,
            stopReason: reason,
            prefillSeconds: clock.prefillSeconds,
            timeToFirstTokenSeconds: clock.timeToFirstToken,
            decodeSeconds: decode,
            tokensPerSecond: decode > 0 ? Double(clock.generated) / decode : 0,
            peakMemoryBytes: memorySampler.peakBytes,
            visionTowerMappedBytes: nil,
            runtimeOptions: request.runtimeOptions,
            prefill: nil,
            runner: nil)
    }
}

/// Timestamps of one Qwen4 turn, written from the decode callbacks.
final class Qwen4TurnClock: @unchecked Sendable {
    var prefillStart: Date?
    var decodeStart: Date? {
        didSet { if let decodeStart { pauses.start(at: decodeStart) } }
    }
    var firstToken: Date?
    var generated = 0
    /// Waits on a locked phone or a backgrounded app, kept out of
    /// `decodeSeconds` so the live tokens-per-second counter does not sag.
    private(set) var pauses = DecodePauseTracker()

    func noteToken(at date: Date = Date()) {
        pauses.token(at: date)
    }

    var prefillSeconds: Double? {
        guard let prefillStart else { return nil }
        return (decodeStart ?? Date()).timeIntervalSince(prefillStart)
    }

    var decodeSeconds: Double { decodeSeconds(at: Date()) }

    /// Decode time since `decodeStart`, without the pauses.
    func decodeSeconds(at now: Date) -> Double {
        decodeStart.map { pauses.activeSeconds(since: $0, now: now) } ?? 0
    }

    var timeToFirstToken: Double? {
        guard let firstToken, let decodeStart else { return nil }
        return firstToken.timeIntervalSince(decodeStart)
    }
}
