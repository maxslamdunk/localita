import Foundation
import Testing
@testable import TurboFieldfare

@Suite struct Qwen4IQSlotsTests {
    /// ISTA's IQ3_XXS build: the per-layer strides from its `iq_layout.json`.
    private let istaStrideSum: UInt64 = 47_628_288
    private let unit = Qwen4Model.settingSlotBytes

    @Test func istaBuildFitsTwentyFiveSlotsInASettingOfSixteen() {
        #expect(unit == 1_900_544)
        #expect(Qwen4Model.iqSlots(settingSlots: 16, numLayers: 40, settingSlotBytes: unit,
                                   iqStrideSum: istaStrideSum) == 25)
        #expect(Qwen4Model.iqSlots(settingSlots: 24, numLayers: 40, settingSlotBytes: unit,
                                   iqStrideSum: istaStrideSum) == 38)
    }

    @Test func neverFewerThanTheSetting() {
        #expect(Qwen4Model.iqSlots(settingSlots: 16, numLayers: 40, settingSlotBytes: unit,
                                   iqStrideSum: unit * 80) == 16)
        #expect(Qwen4Model.iqSlots(settingSlots: 16, numLayers: 40, settingSlotBytes: unit,
                                   iqStrideSum: 0) == 16)
    }
}
