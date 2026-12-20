import Testing
@testable import TurboFieldfare

@Suite struct RuntimeConfigurationTests {
    @Test func productionDefaultsAreStable() {
        let runtime = RuntimeConfiguration.production
        #expect(runtime.fp16RingEnabled)
        // Literals per platform, not `productionExpertCacheSlots`, which would
        // assert the constant against itself. `swift test` only ever runs the
        // macOS branch; the iOS branch is asserted by the on-device test bundle
        // in `iOS/`, which is the only thing that stops the iOS default from
        // drifting unnoticed.
        #if os(iOS)
        #expect(runtime.expertCacheSlots == 24)
        #else
        #expect(runtime.expertCacheSlots == 16)
        #endif
        #expect(runtime.expertCachePolicy == .lfu)
        #expect(runtime.rdadvisePolicy == .off)
        #expect(!runtime.rdadviseEnabled)
        #expect(runtime.prefillPolicy == .chunked)
        #expect(runtime.prefillChunkTokens == 128)
        #expect(runtime.prefillAttentionPath == .fullTensorOps2DPreferred)
        #expect(runtime.headPath == .fusedRows)
    }

    /// Any slot count in the bounds, not only the Mac tools' list, since
    /// 2026-12-20; the list stays inside the bounds, and the prefill tiles
    /// fit the smallest count chunked prefill allows.
    @Test(arguments: [8, 17, 28, 40, 48, 64])
    func anySlotCountInTheBoundsIsTaken(slots: Int) {
        #expect(RuntimeConfiguration(expertCacheSlots: slots).expertCacheSlots == slots)
    }

    @Test func theMacListSitsInsideTheBounds() {
        #expect(RuntimeConfiguration.allowedExpertCacheSlots.allSatisfy {
            RuntimeConfiguration.expertCacheSlotBounds.contains($0)
        })
        #expect(RuntimeConfiguration.expertCacheSlotBounds == 8...64)
    }

    @Test func retainedControlsReachTypedRuntime() {
        let runtime = RuntimeConfiguration(
            expertCacheSlots: 32,
            expertCachePolicy: .lru,
            rdadvisePolicy: .adaptive,
            prefillEnabled: false,
            prefillChunkTokens: 64,
            prefillAttentionPath: .causalTiled,
            forceLogitsHead: true)
        #expect(runtime.expertCacheSlots == 32)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.rdadviseEnabled)
        #expect(runtime.prefillConfig == .off)
        #expect(runtime.prefillAttentionPath == .causalTiled)
        #expect(runtime.headPath == .logits)
    }

    @Test(arguments: [32, 64, 128])
    func productionPrefillSupportsPublicChunkSizes(_ chunkTokens: Int) {
        let runtime = RuntimeConfiguration(prefillChunkTokens: chunkTokens)
        #expect(runtime.prefillConfig.mode == .chunked)
        #expect(runtime.prefillConfig.chunkTokens == chunkTokens)
    }
}
