import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

@Suite struct AppReplyMetricsTests {
    private static let identity = ConversationIdentity(
        modelID: "google/gemma-4-26B-A4B-it", sourceSnapshotHash: "0d77464e",
        templateIdentity: "t", imageProcessingVersion: 1)

    // MARK: - The value

    @Test func aReplyWithNoTokensHasNoFigures() {
        #expect(AppReplyMetrics(tokens: 0, tokensPerSecond: 7, secondsToFirstToken: 3) == nil)
    }

    @Test func aFigureThatIsNotKnownIsNilRatherThanZero() throws {
        let metrics = try #require(AppReplyMetrics(
            tokens: 5, tokensPerSecond: 0, secondsToFirstToken: .infinity))
        #expect(metrics.tokensPerSecond == nil)
        #expect(metrics.secondsToFirstToken == nil)
        // One token has nothing to measure a speed over.
        let one = try #require(AppReplyMetrics(
            tokens: 1, tokensPerSecond: 900, secondsToFirstToken: 3))
        #expect(one.tokensPerSecond == nil)
        #expect(one.secondsToFirstToken == 3)
    }

    // MARK: - The first token's wait

    @Test func theFirstTokenStopsTheTimerAndLaterOnesDoNotMoveIt() throws {
        let start = ContinuousClock.now
        var timer = FirstTokenTimer(gate: nil, now: start)
        #expect(timer.seconds == nil)
        timer.token(gate: nil, now: start + .milliseconds(3_400))
        timer.token(gate: nil, now: start + .seconds(20))
        #expect(abs(try #require(timer.seconds) - 3.4) < 1e-9)
    }

    @Test func aLockBeforeTheFirstTokenLeavesTheWaitUnknown() {
        let gate = GPUWorkGate()
        var timer = FirstTokenTimer(gate: gate)
        gate.setAvailable(false)
        gate.setAvailable(true)
        timer.token(gate: gate)
        #expect(timer.seconds == nil)
    }

    @Test func aRefusedPrefillLeavesTheWaitUnknown() {
        let gate = GPUWorkGate()
        var timer = FirstTokenTimer(gate: gate)
        gate.beginWaiting()
        gate.endWaiting()
        timer.token(gate: gate)
        #expect(timer.seconds == nil)
    }

    @Test func aLockAfterTheFirstTokenDoesNotTouchTheWait() {
        let gate = GPUWorkGate()
        gate.setAvailable(false)
        gate.setAvailable(true)
        var timer = FirstTokenTimer(gate: gate)
        timer.token(gate: gate)
        gate.setAvailable(false)
        timer.token(gate: gate)
        #expect(timer.seconds != nil)
    }

    // MARK: - The run

    @MainActor
    private func runToTwoTokens() -> AppModel {
        let model = AppModel()
        model.apply(.token(AppTokenEvent(index: 0, textDelta: "a", elapsedDecodeSeconds: 0)))
        model.apply(.token(AppTokenEvent(index: 1, textDelta: "b", elapsedDecodeSeconds: 0.5)))
        return model
    }

    private func diagnostics(_ reason: AppStopReason, tokens: Int) -> AppDiagnostics {
        // A raw rate that disagrees with the live one, as after a lock.
        AppDiagnostics(generatedTokens: tokens, stopReason: reason,
                       timeToFirstTokenSeconds: nil, decodeSeconds: 60,
                       tokensPerSecond: 0.03, peakMemoryBytes: nil,
                       runtimeOptions: AppRuntimeOptions())
    }

    @MainActor
    @Test func theFinalSpeedIsTheLastLiveOne() {
        let model = runToTwoTokens()
        #expect(model.outputMetrics == nil, "nothing before the reply ends")
        let live = model.liveTokensPerSecond
        model.apply(.finished(diagnostics(.eos, tokens: 3)))
        #expect(model.outputMetrics?.tokensPerSecond == live)
        #expect(model.outputMetrics?.tokens == 2)
    }

    @MainActor
    @Test func aStoppedOrFailedReplyWithTokensHasFigures() {
        let cancelled = runToTwoTokens()
        cancelled.apply(.cancelled(diagnostics(.cancelled, tokens: 2)))
        #expect(cancelled.outputMetrics?.tokens == 2)
        let failed = runToTwoTokens()
        failed.apply(.failed(.unknown("x"), partial: nil))
        #expect(failed.outputMetrics?.tokens == 2)
    }

    @MainActor
    @Test func aFailedReplyWithNoTokensHasNone() {
        let model = AppModel()
        model.apply(.failed(.unknown("x"), partial: nil))
        #expect(model.outputMetrics == nil)
    }

    // MARK: - On disk

    @Test func aTurnWrittenBeforeTheFiguresStillLoadsAndHasNone() throws {
        let line = """
        {"type":"turn","turn":{"id":"E621E1F8-C36C-495A-93FC-0C247A3E6E5F",\
        "role":"assistant","at":"2026-09-02T10:00:00Z","text":"hi","images":[],\
        "tokens":[4],"generatedTokens":312}}
        """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard case .turn(let turn) = try decoder.decode(
            TranscriptRecord.self, from: Data(line.utf8)) else {
            Issue.record("not a turn")
            return
        }
        #expect(turn.metrics == nil)
        #expect(turn.generatedTokens == 312)
    }

    @Test func theFiguresSurviveASaveAndLoad() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("metrics-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let id = UUID()
        let full = try #require(AppReplyMetrics(
            tokens: 312, tokensPerSecond: 7.2, secondsToFirstToken: 3.4))
        let partial = try #require(AppReplyMetrics(
            tokens: 1, tokensPerSecond: nil, secondsToFirstToken: nil))
        do {
            let store = ConversationStore(rootURL: root)
            try await store.activate()
            _ = try await store.create(
                id: id, title: "t", identity: Self.identity,
                session: ConversationSessionSettings(
                    contextTokens: 8_192, expertCacheSlots: 24,
                    visionResidencyPolicy: "onDemand"),
                sampling: .windowDefaults, now: Date())
            var records: [TranscriptRecord] = []
            for metrics in [full, partial, nil] {
                records.append(.turn(ConversationTurnRecord(role: .user, at: Date(), text: "q")))
                records.append(.turn(ConversationTurnRecord(
                    role: .assistant, at: Date(), text: "a", metrics: metrics)))
            }
            try await store.append(records, to: id)
        }
        let reopened = ConversationStore(rootURL: root)
        let document = ConversationDocument.load(
            try await reopened.open(id: id), directory: root)
        #expect(document.pairs.map(\.assistant.metrics) == [full, partial, nil])
    }
}
