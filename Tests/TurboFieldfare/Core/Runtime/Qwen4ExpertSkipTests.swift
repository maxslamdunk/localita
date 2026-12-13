import Foundation
import Testing
@testable import TurboFieldfare

/// Qwen4 decode's use of Gemma's `ExpertSkipPolicy` (`Qwen4ForwardRunner.applySkip`).
@Suite struct Qwen4ExpertSkipTests {
    /// 256 router logits. The top 8 are experts 10...17; 16 and 17 weigh about
    /// 0.02 each, 15 about 0.09 and the rest more.
    private static func logits() -> [Float] {
        var z = [Float](repeating: -10, count: Qwen4ForwardRunner.numExperts)
        let top: [Float] = [2.0, 1.8, 1.6, 1.4, 1.2, 1.0, -0.5, -0.6]
        for i in 0..<8 { z[10 + i] = top[i] }
        return z
    }

    private static let experts = Array(10...17)

    /// The router kernel's weights: the softmax of the top 8 logits.
    private static func routerWeights() -> [Float] {
        let z = experts.map { logits()[$0] }
        let m = z.max()!
        let e = z.map { Foundation.exp(Double($0 - m)) }
        let s = e.reduce(0, +)
        return e.map { Float($0 / s) }
    }

    private static func skip(_ spec: String) throws -> ExpertSkipPolicy {
        try #require(try ExpertSkipPolicy(environment: [ExpertSkipPolicy.environmentKey: spec]))
    }

    @Test func untouchedRoutingKeepsTheRoutersOwnWeights() throws {
        // Every expert is resident, so `miss` drops nothing.
        let weights = Self.routerWeights().map { $0 * 1.0001 }
        let out = Qwen4ForwardRunner.applySkip(
            try Self.skip("miss:0.10"), experts: Self.experts, weights: weights, logits: Self.logits(),
            resident: Set(Self.experts), residentByUse: Self.experts, pendingEarly: [],
            averageLogitRange: 0)
        #expect(out.decision.dropped == 0)
        #expect(out.experts == Self.experts)
        #expect(out.weights == weights)
    }

    @Test func lightForegroundMissesAreDroppedForResidentFillersAtWeightZero() throws {
        let resident: [Int] = [10, 11, 12, 13, 14, 15, 200, 201]
        let out = Qwen4ForwardRunner.applySkip(
            try Self.skip("miss:0.10"), experts: Self.experts, weights: Self.routerWeights(),
            logits: Self.logits(), resident: Set(resident), residentByUse: resident,
            pendingEarly: [], averageLogitRange: 0)
        #expect(out.decision.dropped == 2)
        #expect(Array(out.experts.prefix(6)) == Array(10...15))
        #expect(Set(out.experts.suffix(2)) == [200, 201])
        #expect(out.weights.suffix(2) == [0, 0])
        // The kept experts are renormalized to the full set's sum, 1.
        #expect(abs(out.weights.reduce(0, +) - 1) < 1e-5)
        let kept = Self.routerWeights().prefix(6)
        let gain = 1 / kept.reduce(0, +)
        for (w, k) in zip(out.weights.prefix(6), kept) { #expect(abs(w - k * gain) < 1e-5) }
    }

    @Test func pendingEarlyReadsAndHeavyMissesAreKept() throws {
        // 16 is on its way in an early read; 10–15 weigh over 0.05 but only
        // 10 is resident. Only 17 goes.
        let out = Qwen4ForwardRunner.applySkip(
            try Self.skip("miss:0.05"), experts: Self.experts, weights: Self.routerWeights(),
            logits: Self.logits(), resident: [10, 200], residentByUse: [10, 200],
            pendingEarly: [16], averageLogitRange: 0)
        #expect(out.decision.dropped == 1)
        #expect(out.experts == [10, 11, 12, 13, 14, 15, 16, 200])
    }
}
