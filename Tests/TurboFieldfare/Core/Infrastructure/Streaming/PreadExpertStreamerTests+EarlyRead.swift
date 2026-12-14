import Darwin
import Foundation
import Metal
import Testing

@testable import TurboFieldfare

extension PreadExpertStreamerTests {
  /// An adopted early read serves the planned miss from the staging buffer,
  /// skips that read, and hands the slot's previous buffer back as staging.
  @Test func adoptedEarlyReadServesMissWithoutRereading() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let device = try MetalContext().device
    let streamer = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: device, slotCount: 4)
    _ = try streamer.loadExpertsCached(experts: [0, 1])

    let staging = try streamer.makeStagingBuffer()
    let stagedBuffer = staging.buffer
    try streamer.readEarly(expert: 3, into: staging.pointer)
    let before = streamer.counters.snapshot()

    let plan = streamer.planExpertsCached(experts: [0, 3, 2])
    let index = try #require(plan.experts.firstIndex(of: 3))
    #expect(plan.misses.contains(index))
    let evictedBuffer = streamer.expertCachePlanBuffers(plan)[index].buffer
    streamer.adoptStagedExpert(staging, plan: plan, index: index)
    var waited = false
    let results = try streamer.executeExpertCachePlan(
      plan, skippingMisses: [index], beforeAdmitting: { waited = true })

    #expect(waited)
    #expect(results[index].buffer === stagedBuffer)
    #expect(staging.buffer === evictedBuffer)
    for (offset, result) in results.enumerated() {
      let got = Self.bytes(of: result.buffer, offset: 0, count: Self.expertStride)
      #expect(got.allSatisfy { $0 == Self.tagByte(plan.experts[offset]) })
    }
    let delta = streamer.counters.snapshot().delta(since: before)
    #expect(delta.reads == 1)  // expert 2 only; 3 came from staging
    #expect(delta.earlyReadsUsed == 1)
    #expect(streamer.residentExperts() == [0, 1, 2, 3])  // 4 slots: nothing evicted

    // The next plan finds 3 resident in the adopted buffer.
    let again = streamer.planExpertsCached(experts: [3])
    #expect(again.misses.isEmpty)
    let got = Self.bytes(of: streamer.expertCachePlanBuffers(again)[0].buffer,
                         offset: 0, count: Self.expertStride)
    #expect(got.allSatisfy { $0 == Self.tagByte(3) })
  }

  /// An early read counts as a read and an early read, and its bytes count
  /// toward bytes read; leaving it unused changes nothing in the cache.
  @Test func unusedEarlyReadLeavesCacheUnchanged() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let device = try MetalContext().device
    let streamer = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: device, slotCount: 4)
    _ = try streamer.loadExpertsCached(experts: [0, 1])
    let before = streamer.counters.snapshot()

    let staging = try streamer.makeStagingBuffer()
    try streamer.readEarly(expert: 3, into: staging.pointer)
    let delta = streamer.counters.snapshot().delta(since: before)
    #expect(delta.reads == 1)
    #expect(delta.earlyReads == 1)
    #expect(delta.earlyReadsUsed == 0)
    #expect(delta.bytesRead == UInt64(Self.expertStride))
    #expect(streamer.residentExperts() == [0, 1])
    let staged = Self.bytes(of: staging.buffer, offset: 0, count: Self.expertStride)
    #expect(staged.allSatisfy { $0 == Self.tagByte(3) })
  }

  @Test func earlyGuessIsBestNonResidentExpert() {
    let scores: [Float] = [0.5, 2.0, 1.5, 3.0]
    scores.withUnsafeBufferPointer { p in
      #expect(NextLayerExpertPrefetcher.choose(
        scores: p.baseAddress!, count: 4, resident: [3]) == [1])
      #expect(NextLayerExpertPrefetcher.choose(
        scores: p.baseAddress!, count: 4, resident: []) == [3])
      #expect(NextLayerExpertPrefetcher.choose(
        scores: p.baseAddress!, count: 4, resident: [0, 1, 2, 3]) == [])
    }
  }

  @Test func earlyGuessesAreBestNonResidentExpertsBestFirst() {
    let scores: [Float] = [0.5, 2.0, 1.5, 3.0, 2.0]
    scores.withUnsafeBufferPointer { p in
      #expect(NextLayerExpertPrefetcher.choose(
        scores: p.baseAddress!, count: 5, resident: [], limit: 2) == [3, 1])
      // Ties go to the lower ID.
      #expect(NextLayerExpertPrefetcher.choose(
        scores: p.baseAddress!, count: 5, resident: [3], limit: 2) == [1, 4])
      #expect(NextLayerExpertPrefetcher.choose(
        scores: p.baseAddress!, count: 5, resident: [1, 3, 4], limit: 3) == [2, 0])
    }
  }

  @Test func earlyReadsPerLayerComesFromTheEnvironment() {
    let key = NextLayerExpertPrefetcher.readsEnvironmentKey
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [:]) == 1)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "2"]) == 2)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "8"]) == 8)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "0"]) == 1)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "9"]) == 1)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "two"]) == 1)
  }

  /// The configuration's count applies unless the environment names a valid one.
  @Test func earlyReadsPerLayerDefaultsToTheConfiguration() {
    let key = NextLayerExpertPrefetcher.readsEnvironmentKey
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [:], byDefault: 2) == 2)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "0"], byDefault: 2) == 2)
    #expect(NextLayerExpertPrefetcher.readsPerLayer(environment: [key: "1"], byDefault: 2) == 1)
    #expect(RuntimeConfiguration().earlyExpertReadsPerLayer == 1)
  }

  /// The prefetcher Qwen4 builds from a streamer alone: an issued read for a
  /// layer is adopted only by that layer's plan, which then skips the read.
  @Test func streamerBuiltPrefetcherAdoptsOnlyItsLayer() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let device = try MetalContext().device
    let streamer = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: device, slotCount: 4)
    _ = try streamer.loadExpertsCached(experts: [0, 1])
    let early = try NextLayerExpertPrefetcher(readsPerLayer: 2, streamer: streamer)
    #expect(early.readsPerLayer == 2)
    #expect(early.guessWeights == nil)

    try early.issue(layer: 5, experts: [3, 2], streamer: streamer)
    #expect(early.pendingExperts(layer: 5) == [3, 2])
    let plan = streamer.planExpertsCached(experts: [0, 3])
    #expect(early.adopt(layer: 4, plan: plan, streamer: streamer).isEmpty)

    let before = streamer.counters.snapshot()
    let adopted = early.adopt(layer: 5, plan: plan, streamer: streamer)
    let index = try #require(plan.experts.firstIndex(of: 3))
    #expect(adopted == [index])
    #expect(early.pendingExperts(layer: 5) == [2])
    let results = try streamer.executeExpertCachePlan(
      plan, skippingMisses: adopted, beforeAdmitting: { try early.waitForAdopted() })
    for (offset, result) in results.enumerated() {
      let got = Self.bytes(of: result.buffer, offset: 0, count: Self.expertStride)
      #expect(got.allSatisfy { $0 == Self.tagByte(plan.experts[offset]) })
    }
    try early.beginForward()
    #expect(early.pendingExperts(layer: 5).isEmpty)
    let delta = streamer.counters.snapshot().delta(since: before)
    #expect(delta.earlyReadsUsed == 1)
  }

  /// Qwen4's i-quant layers differ in stride, so one staging buffer, sized
  /// for the largest, serves slots smaller than itself. Adoption then copies
  /// the finished read in instead of swapping: every slot keeps its size, the
  /// staging buffer stays staging, and the miss is still skipped.
  @Test func largerStagingIsCopiedInNotSwapped() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let device = try MetalContext().device
    let streamer = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: device, slotCount: 4)
    _ = try streamer.loadExpertsCached(experts: [0, 1])
    let larger = streamer.slotBytes + Int(getpagesize())
    let early = try NextLayerExpertPrefetcher(
      readsPerLayer: 1, streamer: streamer, minimumBytes: larger)

    // Counted from before the issue: the early read lands on its own time.
    let before = streamer.counters.snapshot()
    try early.issue(layer: 2, experts: [3], streamer: streamer)
    let plan = streamer.planExpertsCached(experts: [0, 3])
    let index = try #require(plan.experts.firstIndex(of: 3))
    let slotBuffer = streamer.expertCachePlanBuffers(plan)[index].buffer
    let adopted = early.adopt(layer: 2, plan: plan, streamer: streamer)
    #expect(adopted == [index])
    let results = try streamer.executeExpertCachePlan(
      plan, skippingMisses: adopted, beforeAdmitting: { try early.waitForAdopted() })

    #expect(results[index].buffer === slotBuffer)
    #expect(results[index].buffer.length == streamer.slotBytes)
    for (offset, result) in results.enumerated() {
      let got = Self.bytes(of: result.buffer, offset: 0, count: Self.expertStride)
      #expect(got.allSatisfy { $0 == Self.tagByte(plan.experts[offset]) })
    }
    let delta = streamer.counters.snapshot().delta(since: before)
    #expect(delta.reads == 1)  // only the early read: 0 was resident, 3 came from staging
    #expect(delta.earlyReadsUsed == 1)

    // The staging buffer is still the larger one and serves the next read.
    try early.issue(layer: 3, experts: [2], streamer: streamer)
    let next = streamer.planExpertsCached(experts: [2])
    let nextAdopted = early.adopt(layer: 3, plan: next, streamer: streamer)
    #expect(nextAdopted == [0])
    let nextResults = try streamer.executeExpertCachePlan(
      next, skippingMisses: nextAdopted, beforeAdmitting: { try early.waitForAdopted() })
    let got = Self.bytes(of: nextResults[0].buffer, offset: 0, count: Self.expertStride)
    #expect(got.allSatisfy { $0 == Self.tagByte(2) })
  }
}
