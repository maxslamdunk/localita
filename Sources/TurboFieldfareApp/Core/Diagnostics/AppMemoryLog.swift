import Darwin
import Darwin.Mach
import Foundation
import Metal
import TurboFieldfare

/// The app's own memory log: the harness's `mem` lines, written while people
/// use the app, so a kill or a panic in real use can be read against
/// phone-wide wired and free memory (results/benchmark-results-2026-12-20-ios-qwen4-slots-v2/).
///
/// The runtime writes one line when a generation starts and ends and every
/// 128 generated tokens, with the context used and the slots. The iOS app's
/// `TurnMemoryLog` writes its turn, load and background lines through the
/// same file. Numbers and states only: no message text. Two files at most,
/// `app-memory.log` and the previous one as `app-memory.1.log`, each kept
/// under `maxBytes`. Every line is synced to storage, so it survives a
/// kernel panic that follows it.
public final class AppMemoryLog: @unchecked Sendable {
    /// What one line records.
    public struct Entry: Sendable, Equatable {
        public var date: Date
        public var event: String
        public var model: String?
        public var contextTokens: Int?
        public var contextCapacity: Int?
        public var slots: Int?
        public var generated: Int?
        public var reading: Reading
        public var thermal: String
        public var battery: String
        public var lowPower: Bool
        /// The phone-wide paging traffic since the previous sample this
        /// process took (`PagingDeltas`), or nil when there is none to
        /// compare with.
        public var pagingDeltas: String? = nil

        /// `2026-12-20T12:44:05Z generate model=qwen4 ctx=2310/8192 slots=25 generated=128 footprint=… …`
        public var line: String {
            var parts = [Self.stamp(date), event]
            if let model { parts.append("model=\(model)") }
            if let contextTokens {
                parts.append("ctx=\(contextTokens)" + (contextCapacity.map { "/\($0)" } ?? ""))
            }
            if let slots { parts.append("slots=\(slots)") }
            if let generated { parts.append("generated=\(generated)") }
            parts.append(reading.fields)
            if let pagingDeltas { parts.append(pagingDeltas) }
            parts.append("thermal=\(thermal) battery=\(battery) low-power=\(lowPower)")
            return parts.joined(separator: " ")
        }

        static func stamp(_ date: Date) -> String {
            let formatter = ISO8601DateFormatter()
            formatter.timeZone = TimeZone(identifier: "UTC")
            return formatter.string(from: date)
        }
    }

    /// The process and phone-wide counters, as the harness logs them:
    /// footprint, peak and available in bytes, phone-wide in MB.
    public struct Reading: Sendable, Equatable {
        public var footprint: UInt64
        public var peak: UInt64
        public var available: Int
        public var sysFreeMB: UInt64?
        public var sysWiredMB: UInt64?
        public var sysCompressorMB: UInt64?
        /// The GPU and VM-ledger counters (`Counters`), nil where unreadable.
        public var counters: Counters?
        /// Cumulative phone-wide paging counters, which `PagingDeltas` turns
        /// into per-sample traffic. Not printed themselves.
        public var paging: Paging?

        public init(footprint: UInt64, peak: UInt64, available: Int,
                    sysFreeMB: UInt64?, sysWiredMB: UInt64?, sysCompressorMB: UInt64?,
                    counters: Counters? = nil, paging: Paging? = nil) {
            self.footprint = footprint
            self.peak = peak
            self.available = available
            self.sysFreeMB = sysFreeMB
            self.sysWiredMB = sysWiredMB
            self.sysCompressorMB = sysCompressorMB
            self.counters = counters
            self.paging = paging
        }

        var fields: String {
            var s = "footprint=\(footprint) peak=\(peak) available=\(available)"
            if let sysFreeMB, let sysWiredMB, let sysCompressorMB {
                s += " sys-free=\(sysFreeMB) sys-wired=\(sysWiredMB) sys-compressor=\(sysCompressorMB)"
            } else {
                s += " sys=unavailable"
            }
            if let counters { s += " " + counters.fields }
            return s
        }

        /// This process and this machine, now.
        public static func current() -> Reading {
            var info = task_vm_info_data_t()
            var count = mach_msg_type_number_t(
                MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
            let kr = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
                }
            }
            let ok = kr == KERN_SUCCESS
            #if os(iOS)
            let available = os_proc_available_memory()
            #else
            let available = 0
            #endif
            var stats = vm_statistics64_data_t()
            var statsCount = mach_msg_type_number_t(
                MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
            let hr = withUnsafeMutablePointer(to: &stats) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(statsCount)) {
                    host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &statsCount)
                }
            }
            let page = UInt64(getpagesize())
            func mb(_ pages: natural_t) -> UInt64 { UInt64(pages) * page / 1_000_000 }
            let sys = hr == KERN_SUCCESS
            return Reading(
                footprint: ok ? UInt64(info.phys_footprint) : 0,
                peak: ok ? UInt64(max(0, info.ledger_phys_footprint_peak)) : 0,
                available: available,
                sysFreeMB: sys ? mb(stats.free_count) : nil,
                sysWiredMB: sys ? mb(stats.wire_count) : nil,
                sysCompressorMB: sys ? mb(stats.compressor_page_count) : nil,
                counters: ok ? Counters(info: info, words: Int(count)) : nil,
                paging: sys ? Paging(stats) : nil)
        }
    }

    /// What tells the app's own GPU allocations from iOS's wiring, added
    /// 2026-12-20 after phone-wide wired rose 3.5–4.7 GB over idle during
    /// Qwen4 generation while the footprint stayed flat
    /// (results/validation-results-2026-12-20-ios-qwen4-realuse-25/). All MB.
    ///
    /// - `gpu-alloc`: `MTLDevice.currentAllocatedSize`, what this process's
    ///   Metal device holds, no-copy buffers over mmapped files included.
    /// - `internal`, `compressed`: this task's anonymous memory, resident and
    ///   in the compressor.
    /// - `gfx`, `gfx-c`: the graphics ledger counted in the footprint, and its
    ///   compressed part; `gfx-nofp`, `gfx-nofp-c`: graphics memory the
    ///   footprint does not count. `neural`: the Neural Engine's ledger.
    ///   "unavailable" when the kernel's `task_vm_info` revision lacks them.
    public struct Counters: Sendable, Equatable {
        public var gpuAllocatedMB: UInt64?
        public var internalMB: UInt64
        public var compressedMB: UInt64
        public var graphics: Graphics?

        public struct Graphics: Sendable, Equatable {
            public var footprintMB: UInt64
            public var footprintCompressedMB: UInt64
            public var noFootprintMB: UInt64
            public var noFootprintCompressedMB: UInt64
            public var neuralMB: UInt64

            public init(footprintMB: UInt64, footprintCompressedMB: UInt64, noFootprintMB: UInt64,
                        noFootprintCompressedMB: UInt64, neuralMB: UInt64) {
                self.footprintMB = footprintMB
                self.footprintCompressedMB = footprintCompressedMB
                self.noFootprintMB = noFootprintMB
                self.noFootprintCompressedMB = noFootprintCompressedMB
                self.neuralMB = neuralMB
            }
        }

        public init(gpuAllocatedMB: UInt64?, internalMB: UInt64, compressedMB: UInt64,
                    graphics: Graphics?) {
            self.gpuAllocatedMB = gpuAllocatedMB
            self.internalMB = internalMB
            self.compressedMB = compressedMB
            self.graphics = graphics
        }

        var fields: String {
            var s = "gpu-alloc=" + (gpuAllocatedMB.map(String.init) ?? "unavailable")
            s += " internal=\(internalMB) compressed=\(compressedMB)"
            if let g = graphics {
                s += " gfx=\(g.footprintMB) gfx-c=\(g.footprintCompressedMB)"
                    + " gfx-nofp=\(g.noFootprintMB) gfx-nofp-c=\(g.noFootprintCompressedMB)"
                    + " neural=\(g.neuralMB)"
            } else {
                s += " gfx=unavailable"
            }
            return s
        }

        /// `words` is the count `task_info` returned: fields past it were not
        /// filled by this kernel.
        init(info: task_vm_info_data_t, words: Int) {
            func mb(_ bytes: UInt64) -> UInt64 { bytes / 1_000_000 }
            func mb(_ bytes: Int64) -> UInt64 { UInt64(max(0, bytes)) / 1_000_000 }
            let filled = words * MemoryLayout<integer_t>.size
            let last = MemoryLayout<task_vm_info_data_t>.offset(of: \.ledger_tag_neural_footprint)
                .map { $0 + MemoryLayout<Int64>.size } ?? .max
            self.init(
                gpuAllocatedMB: AppMemoryLog.metalDevice.map { UInt64($0.currentAllocatedSize) / 1_000_000 },
                internalMB: mb(info.internal),
                compressedMB: mb(info.compressed),
                graphics: filled >= last ? Graphics(
                    footprintMB: mb(info.ledger_tag_graphics_footprint),
                    footprintCompressedMB: mb(info.ledger_tag_graphics_footprint_compressed),
                    noFootprintMB: mb(info.ledger_tag_graphics_nofootprint),
                    noFootprintCompressedMB: mb(info.ledger_tag_graphics_nofootprint_compressed),
                    neuralMB: mb(info.ledger_tag_neural_footprint)) : nil)
        }
    }

    /// The phone-wide cumulative paging counters (`vm_statistics64`).
    public struct Paging: Sendable, Equatable {
        public var pageins: UInt64
        public var pageouts: UInt64
        public var compressions: UInt64
        public var decompressions: UInt64
        public var swapins: UInt64
        public var swapouts: UInt64

        public init(pageins: UInt64, pageouts: UInt64, compressions: UInt64,
                    decompressions: UInt64, swapins: UInt64, swapouts: UInt64) {
            self.pageins = pageins
            self.pageouts = pageouts
            self.compressions = compressions
            self.decompressions = decompressions
            self.swapins = swapins
            self.swapouts = swapouts
        }

        init(_ s: vm_statistics64_data_t) {
            self.init(pageins: UInt64(s.pageins), pageouts: UInt64(s.pageouts),
                      compressions: UInt64(s.compressions), decompressions: UInt64(s.decompressions),
                      swapins: UInt64(s.swapins), swapouts: UInt64(s.swapouts))
        }
    }

    /// Turns cumulative `Paging` into the traffic since the previous sample:
    /// `dt=<s> d-pageins=… d-pageouts=… d-compressions=… d-decompressions=…
    /// d-swapins=… d-swapouts=…`, page counts. A thrash-rate signal: the
    /// 2026-09-24 kill was for `proc-thrashing`, which is paging, not size.
    /// Nil for the first sample. A counter that went backwards reads 0.
    public struct PagingDeltas: Sendable {
        private var last: (paging: Paging, date: Date)?

        public init() {}

        public mutating func fields(_ paging: Paging?, at date: Date) -> String? {
            guard let paging else { return nil }
            defer { last = (paging, date) }
            guard let last else { return nil }
            func d(_ now: UInt64, _ then: UInt64) -> UInt64 { now >= then ? now - then : 0 }
            let p = last.paging
            return String(format: "dt=%.1f", max(0, date.timeIntervalSince(last.date)))
                + " d-pageins=\(d(paging.pageins, p.pageins))"
                + " d-pageouts=\(d(paging.pageouts, p.pageouts))"
                + " d-compressions=\(d(paging.compressions, p.compressions))"
                + " d-decompressions=\(d(paging.decompressions, p.decompressions))"
                + " d-swapins=\(d(paging.swapins, p.swapins))"
                + " d-swapouts=\(d(paging.swapouts, p.swapouts))"
        }
    }

    /// One tracker for the whole process, so `dt` and the deltas on any line,
    /// in this log or the harness's, are since the previous sample anywhere.
    private static let deltasLock = NSLock()
    nonisolated(unsafe) private static var deltas = PagingDeltas()

    static func pagingDeltas(_ paging: Paging?, at date: Date) -> String? {
        deltasLock.withLock { deltas.fields(paging, at: date) }
    }

    /// The counters and paging deltas, now, for lines this type does not
    /// write (the iOS harness's `Mem.line()`): a leading space, then fields.
    public static func counterFields() -> String {
        let reading = Reading.current()
        var s = reading.counters.map { " " + $0.fields } ?? ""
        if let deltas = pagingDeltas(reading.paging, at: Date()) { s += " " + deltas }
        return s
    }

    /// This process's Metal device, the same object the runtime uses. Made
    /// through `MetalContext`, as every device in the app must be.
    nonisolated(unsafe) static let metalDevice: MTLDevice? = MetalContext.makeSystemDefaultDevice()

    /// Every how many generated tokens a turn writes a line.
    public static let tokenInterval = 128
    public static let fileName = "app-memory.log"
    public static let previousFileName = "app-memory.1.log"

    /// The iOS app's log, in its Documents folder. Nil on the Mac, where
    /// Documents is the user's own folder.
    public static let shared: AppMemoryLog? = {
        #if os(iOS)
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            .map { AppMemoryLog(directory: $0) }
        #else
        nil
        #endif
    }()

    public let fileURL: URL
    public let previousFileURL: URL
    public let maxBytes: Int
    /// The battery as "<percent>%/<state>". The app layer keeps it current
    /// where it can read one (on the main actor); "unknown" otherwise.
    public var battery: String {
        get { lock.withLock { batteryText } }
        set { lock.withLock { batteryText = newValue } }
    }

    private let lock = NSLock()
    private var batteryText = "unknown"
    private let read: @Sendable () -> Reading
    private let now: @Sendable () -> Date

    public init(directory: URL, maxBytes: Int = 512 * 1_024,
                read: @escaping @Sendable () -> Reading = { Reading.current() },
                now: @escaping @Sendable () -> Date = { Date() }) {
        self.fileURL = directory.appendingPathComponent(Self.fileName)
        self.previousFileURL = directory.appendingPathComponent(Self.previousFileName)
        self.maxBytes = maxBytes
        self.read = read
        self.now = now
    }

    /// Writes one line. Never throws: a log that cannot be written is skipped.
    public func record(_ event: String, model: String? = nil, contextTokens: Int? = nil,
                       contextCapacity: Int? = nil, slots: Int? = nil, generated: Int? = nil) {
        let date = now(), reading = read()
        let entry = Entry(
            date: date, event: event, model: model, contextTokens: contextTokens,
            contextCapacity: contextCapacity, slots: slots, generated: generated,
            reading: reading, thermal: Self.thermal(ProcessInfo.processInfo.thermalState),
            battery: battery, lowPower: ProcessInfo.processInfo.isLowPowerModeEnabled,
            pagingDeltas: Self.pagingDeltas(reading.paging, at: date))
        append(entry.line + "\n")
    }

    /// Writes `text` as one line after a time stamp, for callers that
    /// format their own (the iOS app's `TurnMemoryLog`).
    public func appendStamped(_ text: String) {
        append(Entry.stamp(now()) + " " + text + "\n")
    }

    /// How long into each generation `Ticker` writes its lines: 30 s by
    /// default, which covers the new turn's prefill and the start of decode,
    /// where a spike between two 128-token lines would be missed. The
    /// `AppMemoryLogTickWindow` default (a launch argument
    /// `-AppMemoryLogTickWindow 100000` sets it) widens it for a measurement.
    public static var tickWindow: TimeInterval {
        let set = UserDefaults.standard.double(forKey: "AppMemoryLogTickWindow")
        return set > 0 ? set : 30
    }

    /// Writes `tick t=<s>` lines every `interval` while a generation runs,
    /// for its first `window` seconds. Reads counters only; never the GPU.
    public final class Ticker: @unchecked Sendable {
        private let lock = NSLock()
        private var generatedTokens = 0
        private var task: Task<Void, Never>?

        public init(log: AppMemoryLog, model: String, contextCapacity: Int?, slots: Int?,
                    interval: Duration = .seconds(2), window: TimeInterval = AppMemoryLog.tickWindow) {
            let start = Date()
            task = Task.detached { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: interval)
                    guard !Task.isCancelled, let self else { return }
                    let elapsed = Date().timeIntervalSince(start)
                    guard elapsed <= window else { return }
                    log.record(String(format: "tick t=%.0f", elapsed), model: model,
                               contextCapacity: contextCapacity, slots: slots,
                               generated: self.generated)
                }
            }
        }

        public var generated: Int { lock.withLock { generatedTokens } }

        public func update(generated: Int) { lock.withLock { generatedTokens = generated } }

        public func stop() { task?.cancel() }

        deinit { task?.cancel() }
    }

    /// Whether a turn writes a line after `generated` tokens.
    public static func isTokenSample(_ generated: Int) -> Bool {
        generated > 0 && generated % tokenInterval == 0
    }

    func append(_ line: String) {
        let data = Data(line.utf8)
        lock.withLock {
            let fm = FileManager.default
            let size = (try? fm.attributesOfItem(atPath: fileURL.path)[.size] as? Int) ?? 0
            if size > 0, size + data.count > maxBytes {
                try? fm.removeItem(at: previousFileURL)
                try? fm.moveItem(at: fileURL, to: previousFileURL)
            }
            if !fm.fileExists(atPath: fileURL.path) {
                fm.createFile(atPath: fileURL.path, contents: nil)
            }
            guard let handle = try? FileHandle(forWritingTo: fileURL) else { return }
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
            try? handle.synchronize()
        }
    }

    static func thermal(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
