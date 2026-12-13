import Foundation
import Testing
@testable import TurboFieldfare

@Suite struct Qwen4IQSlotsTests {
    /// ISTA's IQ3_XXS build: the per-layer strides from its `iq_layout.json`.
    private let istaStrideSum: UInt64 = 47_628_288
    private let affineStride = UInt64(Qwen4ExpertLayout.stride())

    @Test func istaBuildFitsTwentyFiveSlotsInSixteenAffineSlotsMemory() {
        #expect(affineStride == 1_900_544)
        #expect(Qwen4Model.iqSlots(sameMemoryAs: 16, numLayers: 40, affineStride: affineStride,
                                   iqStrideSum: istaStrideSum) == 25)
        #expect(Qwen4Model.iqSlots(sameMemoryAs: 24, numLayers: 40, affineStride: affineStride,
                                   iqStrideSum: istaStrideSum) == 38)
    }

    @Test func neverFewerThanTheAffineCount() {
        #expect(Qwen4Model.iqSlots(sameMemoryAs: 16, numLayers: 40, affineStride: affineStride,
                                   iqStrideSum: affineStride * 80) == 16)
        #expect(Qwen4Model.iqSlots(sameMemoryAs: 16, numLayers: 40, affineStride: affineStride,
                                   iqStrideSum: 0) == 16)
    }

    @Test func installedIQExpertsNeedsTheLayoutFile() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-iq-installed-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let iq = dir.appendingPathComponent(Qwen4Engine.defaultIQExpertsDirectory, isDirectory: true)
        try FileManager.default.createDirectory(at: iq, withIntermediateDirectories: true)
        #expect(Qwen4Engine.installedIQExperts(in: dir) == nil)
        try Data("{}".utf8).write(to: iq.appendingPathComponent("iq_layout.json"))
        #expect(Qwen4Engine.installedIQExperts(in: dir) == "packed_experts_iq")
    }
}
