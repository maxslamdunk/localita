import Foundation
import Testing
@testable import TurboFieldfareAppCore

@Suite struct AppMemoryLogTests {
    private static let reading = AppMemoryLog.Reading(
        footprint: 1_900_000_000, peak: 2_000_000_000, available: 3_000_000_000,
        sysFreeMB: 96, sysWiredMB: 5_410, sysCompressorMB: 600)
    private static let date = Date(timeIntervalSince1970: 1_766_234_645) // 2025-12-20T12:44:05Z

    private func makeDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AppMemoryLogTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeLog(_ directory: URL, maxBytes: Int = 512 * 1_024) -> AppMemoryLog {
        AppMemoryLog(directory: directory, maxBytes: maxBytes,
                     read: { Self.reading }, now: { Self.date })
    }

    @Test func aLineCarriesTheHarnessCountersAndTheTurn() {
        let entry = AppMemoryLog.Entry(
            date: Self.date, event: "generate", model: "qwen4", contextTokens: 2_310,
            contextCapacity: 8_192, slots: 25, generated: 128, reading: Self.reading,
            thermal: "fair", battery: "80%/unplugged", lowPower: false)
        #expect(entry.line == "2025-12-20T12:44:05Z generate model=qwen4 ctx=2310/8192 slots=25"
            + " generated=128 footprint=1900000000 peak=2000000000 available=3000000000"
            + " sys-free=96 sys-wired=5410 sys-compressor=600"
            + " thermal=fair battery=80%/unplugged low-power=false")
    }

    @Test func absentFieldsAreLeftOut() {
        var reading = Self.reading
        reading.sysFreeMB = nil
        let entry = AppMemoryLog.Entry(
            date: Self.date, event: "generate-failed", model: nil, contextTokens: nil,
            contextCapacity: nil, slots: nil, generated: nil, reading: reading,
            thermal: "nominal", battery: "unknown", lowPower: true)
        #expect(entry.line == "2025-12-20T12:44:05Z generate-failed footprint=1900000000"
            + " peak=2000000000 available=3000000000 sys=unavailable"
            + " thermal=nominal battery=unknown low-power=true")
    }

    @Test func aTurnSamplesEvery128Tokens() {
        #expect(!AppMemoryLog.isTokenSample(0))
        #expect(!AppMemoryLog.isTokenSample(127))
        #expect(AppMemoryLog.isTokenSample(128))
        #expect(!AppMemoryLog.isTokenSample(129))
        #expect(AppMemoryLog.isTokenSample(1_024))
    }

    @Test func recordAppendsOneLinePerEvent() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let log = makeLog(directory)
        log.battery = "55%/charging"
        log.record("generate-start", model: "qwen4", contextTokens: 0, contextCapacity: 8_192, slots: 25)
        log.record("generate", model: "qwen4", contextTokens: 140, contextCapacity: 8_192, slots: 25,
                   generated: 128)
        let lines = try String(contentsOf: log.fileURL, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        #expect(lines.count == 2)
        #expect(lines[0].hasPrefix("2025-12-20T12:44:05Z generate-start model=qwen4 ctx=0/8192 slots=25 footprint="))
        #expect(lines[1].contains(" generated=128 "))
        #expect(lines[1].contains(" battery=55%/charging low-power="))
        #expect(log.fileURL.lastPathComponent == "app-memory.log")
    }

    @Test func appendStampedWritesTheCallersText() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let log = makeLog(directory)
        log.appendStamped("background phone-locked footprint=1")
        #expect(try String(contentsOf: log.fileURL, encoding: .utf8)
            == "2025-12-20T12:44:05Z background phone-locked footprint=1\n")
    }

    @Test func theLogKeepsTwoBoundedFiles() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let log = makeLog(directory, maxBytes: 1_000)
        for i in 0..<60 { log.appendStamped("line \(i) " + String(repeating: "x", count: 40)) }
        let fm = FileManager.default
        let current = try fm.attributesOfItem(atPath: log.fileURL.path)[.size] as? Int ?? 0
        let previous = try fm.attributesOfItem(atPath: log.previousFileURL.path)[.size] as? Int ?? 0
        #expect(current > 0 && current <= 1_000)
        #expect(previous > 0 && previous <= 1_000)
        #expect(try fm.contentsOfDirectory(atPath: directory.path).sorted()
            == ["app-memory.1.log", "app-memory.log"])
        let text = try String(contentsOf: log.fileURL, encoding: .utf8)
        #expect(text.hasSuffix("line 59 " + String(repeating: "x", count: 40) + "\n"))
        let both = try String(contentsOf: log.previousFileURL, encoding: .utf8) + text
        #expect(!both.contains("line 0 "))
    }

    @Test func theMacHasNoSharedLog() {
        #if os(macOS)
        #expect(AppMemoryLog.shared == nil)
        #endif
    }
}

@Suite struct AppMemoryLogCounterTests {
    private static let graphics = AppMemoryLog.Counters.Graphics(
        footprintMB: 310, footprintCompressedMB: 4, noFootprintMB: 2_120,
        noFootprintCompressedMB: 0, neuralMB: 0)
    private static let paging = AppMemoryLog.Paging(
        pageins: 1_000, pageouts: 10, compressions: 50_000, decompressions: 40_000,
        swapins: 0, swapouts: 0)

    @Test func theCountersFollowThePhoneWideFields() {
        let reading = AppMemoryLog.Reading(
            footprint: 1_900_000_000, peak: 2_000_000_000, available: 3_000_000_000,
            sysFreeMB: 96, sysWiredMB: 5_410, sysCompressorMB: 600,
            counters: .init(gpuAllocatedMB: 3_610, internalMB: 1_500, compressedMB: 20,
                            graphics: Self.graphics),
            paging: Self.paging)
        let entry = AppMemoryLog.Entry(
            date: Date(timeIntervalSince1970: 1_766_234_645), event: "tick t=4", model: "qwen4",
            contextTokens: nil, contextCapacity: 8_192, slots: 25, generated: 31, reading: reading,
            thermal: "fair", battery: "80%/charging", lowPower: false,
            pagingDeltas: "dt=2.0 d-pageins=3 d-pageouts=0 d-compressions=900 d-decompressions=850"
                + " d-swapins=0 d-swapouts=0")
        #expect(entry.line == "2025-12-20T12:44:05Z tick t=4 model=qwen4 slots=25 generated=31"
            + " footprint=1900000000 peak=2000000000 available=3000000000"
            + " sys-free=96 sys-wired=5410 sys-compressor=600"
            + " gpu-alloc=3610 internal=1500 compressed=20 gfx=310 gfx-c=4 gfx-nofp=2120"
            + " gfx-nofp-c=0 neural=0"
            + " dt=2.0 d-pageins=3 d-pageouts=0 d-compressions=900 d-decompressions=850"
            + " d-swapins=0 d-swapouts=0"
            + " thermal=fair battery=80%/charging low-power=false")
    }

    @Test func unreadableCountersSayUnavailable() {
        let counters = AppMemoryLog.Counters(gpuAllocatedMB: nil, internalMB: 1, compressedMB: 2,
                                             graphics: nil)
        #expect(counters.fields == "gpu-alloc=unavailable internal=1 compressed=2 gfx=unavailable")
    }

    @Test func pagingDeltasStartAtTheSecondSample() {
        var deltas = AppMemoryLog.PagingDeltas()
        let t0 = Date(timeIntervalSince1970: 1_000)
        #expect(deltas.fields(Self.paging, at: t0) == nil)
        var later = Self.paging
        later.pageins += 7
        later.compressions += 1_200
        later.decompressions -= 5 // a counter going backwards reads 0
        #expect(deltas.fields(later, at: t0.addingTimeInterval(2.04))
            == "dt=2.0 d-pageins=7 d-pageouts=0 d-compressions=1200 d-decompressions=0"
            + " d-swapins=0 d-swapouts=0")
        #expect(deltas.fields(nil, at: t0) == nil)
    }

    @Test func aReadingOnThisMachineHasCountersAndPaging() {
        let reading = AppMemoryLog.Reading.current()
        #expect(reading.counters != nil)
        #expect(reading.paging != nil)
        #expect(AppMemoryLog.counterFields().hasPrefix(" gpu-alloc="))
    }

    /// Waits for the lines instead of a fixed time: a busy CI machine can
    /// hold the ticker's first wake-up back by more than a short window.
    @Test func theTickerWritesWhileRunning() async throws {
        let (log, directory) = try Self.tickerLog()
        defer { try? FileManager.default.removeItem(at: directory) }
        let ticker = AppMemoryLog.Ticker(log: log, model: "qwen4", contextCapacity: 8_192, slots: 25,
                                         interval: .milliseconds(20), window: 3_600)
        ticker.update(generated: 42)
        let deadline = Date().addingTimeInterval(60)
        var lines = Self.lines(of: log)
        while lines.count < 2, Date() < deadline {
            try await Task.sleep(for: .milliseconds(20))
            lines = Self.lines(of: log)
        }
        ticker.stop()
        #expect(lines.count >= 2)
        #expect(lines.allSatisfy { $0.contains(" tick t=") })
        #expect(lines.last?.contains(" generated=42 ") == true)
    }

    /// A window that is over before the first tick: nothing is written,
    /// however late that tick comes.
    @Test func theTickerWritesNothingPastItsWindow() async throws {
        let (log, directory) = try Self.tickerLog()
        defer { try? FileManager.default.removeItem(at: directory) }
        let ticker = AppMemoryLog.Ticker(log: log, model: "qwen4", contextCapacity: 8_192, slots: 25,
                                         interval: .milliseconds(20), window: 0)
        try await Task.sleep(for: .milliseconds(400))
        ticker.stop()
        #expect(Self.lines(of: log).isEmpty)
    }

    private static func tickerLog() throws -> (AppMemoryLog, URL) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AppMemoryLogTicker-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let log = AppMemoryLog(directory: directory, read: {
            AppMemoryLog.Reading(footprint: 1, peak: 1, available: 1, sysFreeMB: 1, sysWiredMB: 1,
                                 sysCompressorMB: 1)
        })
        return (log, directory)
    }

    private static func lines(of log: AppMemoryLog) -> [String] {
        ((try? String(contentsOf: log.fileURL, encoding: .utf8)) ?? "")
            .split(separator: "\n").map(String.init)
    }

    @Test func theTickWindowDefaultsToThirtySeconds() {
        if UserDefaults.standard.object(forKey: "AppMemoryLogTickWindow") == nil {
            #expect(AppMemoryLog.tickWindow == 30)
        }
    }
}
