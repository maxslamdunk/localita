import Foundation
import Testing
@testable import TurboFieldfare

/// When Qwen4 decode runs the GPU keep-alive (`Qwen4GPUKeepAlive`).
@Suite struct Qwen4KeepAliveModeTests {
    private static let states: [ProcessInfo.ThermalState] = [.nominal, .fair, .serious, .critical]

    @Test func offNeverRuns() {
        #expect(Self.states.allSatisfy { !Qwen4GPUKeepAlive.off.runs(at: $0) })
    }

    @Test func onAlwaysRuns() {
        #expect(Self.states.allSatisfy { Qwen4GPUKeepAlive.on.runs(at: $0) })
    }

    @Test func thermalRunsBelowSerious() {
        #expect(Self.states.map { Qwen4GPUKeepAlive.thermal.runs(at: $0) } == [true, true, false, false])
    }

    @Test func modesParseFromTheirNames() {
        #expect(Qwen4GPUKeepAlive.allCases.map(\.rawValue) == ["off", "on", "thermal"])
        #expect(Qwen4GPUKeepAlive(rawValue: "thermal") == .thermal)
    }
}
