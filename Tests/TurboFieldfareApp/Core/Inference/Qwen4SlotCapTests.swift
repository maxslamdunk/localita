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
}
