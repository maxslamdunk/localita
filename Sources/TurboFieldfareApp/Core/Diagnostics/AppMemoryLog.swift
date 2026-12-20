import Darwin
import Darwin.Mach
import Foundation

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

        public init(footprint: UInt64, peak: UInt64, available: Int,
                    sysFreeMB: UInt64?, sysWiredMB: UInt64?, sysCompressorMB: UInt64?) {
            self.footprint = footprint
            self.peak = peak
            self.available = available
            self.sysFreeMB = sysFreeMB
            self.sysWiredMB = sysWiredMB
            self.sysCompressorMB = sysCompressorMB
        }

        var fields: String {
            var s = "footprint=\(footprint) peak=\(peak) available=\(available)"
            if let sysFreeMB, let sysWiredMB, let sysCompressorMB {
                s += " sys-free=\(sysFreeMB) sys-wired=\(sysWiredMB) sys-compressor=\(sysCompressorMB)"
            } else {
                s += " sys=unavailable"
            }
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
                sysCompressorMB: sys ? mb(stats.compressor_page_count) : nil)
        }
    }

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
        let entry = Entry(
            date: now(), event: event, model: model, contextTokens: contextTokens,
            contextCapacity: contextCapacity, slots: slots, generated: generated,
            reading: read(), thermal: Self.thermal(ProcessInfo.processInfo.thermalState),
            battery: battery, lowPower: ProcessInfo.processInfo.isLowPowerModeEnabled)
        append(entry.line + "\n")
    }

    /// Writes `text` as one line after a time stamp, for callers that
    /// format their own (the iOS app's `TurnMemoryLog`).
    public func appendStamped(_ text: String) {
        append(Entry.stamp(now()) + " " + text + "\n")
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
