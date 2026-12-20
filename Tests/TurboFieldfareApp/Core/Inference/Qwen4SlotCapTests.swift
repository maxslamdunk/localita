import Foundation
import Testing
@testable import TurboFieldfareAppCore

@Suite struct Qwen4SlotCapTests {
    private let eightGB: UInt64 = 8 * 1_073_741_824
    private let twelveGB: UInt64 = 12 * 1_073_741_824

    @Test func theSettingIsClampedToThePhonesRange() {
        #expect(Qwen4SessionState.slots(requested: 25, physicalMemoryBytes: eightGB) == 25)
        #expect(Qwen4SessionState.slots(requested: 33, physicalMemoryBytes: eightGB) == 33)
        #expect(Qwen4SessionState.slots(requested: 48, physicalMemoryBytes: eightGB) == 48)
        #expect(Qwen4SessionState.slots(requested: 64, physicalMemoryBytes: eightGB) == 48)
        #expect(Qwen4SessionState.slots(requested: 8, physicalMemoryBytes: eightGB) == 16)
    }

    @Test func twelveGBPhonesGoHigher() {
        #expect(Qwen4SessionState.slots(requested: 38, physicalMemoryBytes: twelveGB) == 38)
        #expect(Qwen4SessionState.slots(requested: 64, physicalMemoryBytes: twelveGB) == 64)
        #expect(Qwen4SessionState.slots(requested: 100, physicalMemoryBytes: twelveGB) == 64)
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
