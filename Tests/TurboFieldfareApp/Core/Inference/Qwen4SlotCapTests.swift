import Foundation
import Testing
@testable import TurboFieldfareAppCore

@Suite struct Qwen4SlotCapTests {
    private let eightGB: UInt64 = 8 * 1_073_741_824
    private let twelveGB: UInt64 = 12 * 1_073_741_824

    @Test func phonesUnderTwelveGBGetAtMostSixteenSlots() {
        #expect(Qwen4SessionState.slots(requested: 24, physicalMemoryBytes: eightGB) == 16)
        #expect(Qwen4SessionState.slots(requested: 32, physicalMemoryBytes: eightGB) == 16)
        #expect(Qwen4SessionState.slots(requested: 16, physicalMemoryBytes: eightGB) == 16)
    }

    @Test func aSettingBelowTheCapIsKept() {
        #expect(Qwen4SessionState.slots(requested: 8, physicalMemoryBytes: eightGB) == 8)
    }

    @Test func twelveGBPhonesKeepTheSetting() {
        #expect(Qwen4SessionState.slots(requested: 24, physicalMemoryBytes: twelveGB) == 24)
        #expect(Qwen4SessionState.slots(requested: 32, physicalMemoryBytes: twelveGB) == 32)
    }

    @Test func theLaunchArgumentOverridesInIQSlots() {
        #expect(Qwen4SessionState.iqSlotsOverride(arguments: ["Qwen4IQSlots": "33"]) == 33)
        #expect(Qwen4SessionState.iqSlotsOverride(arguments: ["Qwen4IQSlots": NSNumber(value: 29)]) == 29)
    }

    @Test func noOrOutOfRangeArgumentMeansTheSetting() {
        #expect(Qwen4SessionState.iqSlotsOverride(arguments: [:]) == nil)
        #expect(Qwen4SessionState.iqSlotsOverride(arguments: ["Qwen4IQSlots": "7"]) == nil)
        #expect(Qwen4SessionState.iqSlotsOverride(arguments: ["Qwen4IQSlots": "257"]) == nil)
        #expect(Qwen4SessionState.iqSlotsOverride(arguments: ["Qwen4IQSlots": "many"]) == nil)
    }
}
