import Darwin
import Foundation

/// Source ranges made readable for one job. `read` is bounded by the range
/// it names; the job copies from here through a fixed scratch buffer.
final class Qwen4StagedRanges {
    struct Location {
        let fd: Int32
        let path: String
        let offset: UInt64
        let length: UInt64
    }

    private let locations: [Location]
    private var cleanup: (() -> Void)?

    init(locations: [Location], cleanup: @escaping () -> Void) {
        self.locations = locations
        self.cleanup = cleanup
    }

    deinit { release() }

    func read(range: Int, offset: UInt64, count: Int, into buffer: UnsafeMutableRawPointer) throws {
        guard locations.indices.contains(range), count >= 0,
              offset <= locations[range].length,
              UInt64(count) <= locations[range].length - offset else {
            throw RepackError.configurationInvalid(detail: "qwen4 read outside staged range \(range)")
        }
        let location = locations[range]
        try Posix.preadAll(fd: location.fd, path: location.path, buf: buffer, count: count,
                           offset: location.offset + offset)
    }

    func release() {
        cleanup?()
        cleanup = nil
    }
}

/// Where a Qwen4 repack reads source bytes from: shard files on this
/// machine, or byte ranges of the Hugging Face files staged to a temporary
/// file beside the output.
protocol Qwen4SourceReader: AnyObject {
    /// Stages `ranges`; `progress` gets the bytes fetched so far for this call.
    func stage(_ ranges: [Qwen4SourceRange],
               progress: @escaping @Sendable (UInt64) -> Void) async throws -> Qwen4StagedRanges
}

/// Reads shards in a local checkpoint directory with `pread`. Shards are
/// opened once, with `F_NOCACHE`, so a 35 GB pass does not fill the page
/// cache.
final class Qwen4LocalSourceReader: Qwen4SourceReader {
    private let directory: String
    private var descriptors: [String: Int32] = [:]

    init(directory: String) {
        self.directory = directory
    }

    deinit { descriptors.values.forEach { close($0) } }

    func stage(_ ranges: [Qwen4SourceRange],
               progress: @escaping @Sendable (UInt64) -> Void) async throws -> Qwen4StagedRanges {
        var locations: [Qwen4StagedRanges.Location] = []
        for range in ranges {
            let path = (directory as NSString).appendingPathComponent(range.shard)
            let fd: Int32
            if let existing = descriptors[range.shard] {
                fd = existing
            } else {
                // Hugging Face cache snapshots are symlinks into `blobs/`.
                fd = try Posix.openRead(path)
                _ = fcntl(fd, F_NOCACHE, 1)
                descriptors[range.shard] = fd
            }
            let size = try Posix.fileSize(fd: fd, path: path)
            guard range.offset <= size, range.length <= size - range.offset else {
                throw RepackError.safetensorsTensorOutOfRange(
                    path: path, name: "range", end: range.offset &+ range.length, fileSize: size)
            }
            locations.append(.init(fd: fd, path: path, offset: range.offset, length: range.length))
        }
        progress(ranges.reduce(0) { $0 + $1.length })
        return Qwen4StagedRanges(locations: locations, cleanup: {})
    }
}

/// Downloads each job's ranges from Hugging Face into temporary files in
/// `stagingDirectory`, as the Gemma installer does: the source checkpoint is
/// never on disk, only one job's window of it. Ranges of the same shard
/// closer than `coalesceGapBytes` are fetched as one request.
final class Qwen4RemoteSourceReader: Qwen4SourceReader {
    private let remote: HuggingFaceRemoteSource
    private let files: [String: RemoteFileInfo]
    private let stagingDirectory: String
    private let coalesceGapBytes: UInt64
    private let pieceBytes: UInt64
    private let concurrentRequests: Int
    private let stall: StallPolicy
    private let audit: RepackAudit

    /// When a piece's connection counts as stalled and is restarted on a new
    /// one. Single Hugging Face connections from one home link ran anywhere
    /// from 20 to 330 KB/s side by side (2026-12-04), and a job waits for its
    /// slowest piece, so a near-dead connection held the whole install at
    /// ~40 KB/s. A piece is restarted when it receives under
    /// `minimumBytesPerSecond` over a `windowSeconds` window, at most
    /// `maximumRestarts` times; the last attempt runs unwatched, so a link
    /// that is slow everywhere still finishes.
    struct StallPolicy: Sendable {
        var windowSeconds: Double = 20
        var minimumBytesPerSecond: Double = 48 * 1024
        var maximumRestarts: Int = 4
        static let standard = StallPolicy()
    }

    init(remote: HuggingFaceRemoteSource, files: [String: RemoteFileInfo],
         stagingDirectory: String, coalesceGapBytes: UInt64 = 1 << 20,
         pieceBytes: UInt64 = 4 << 20, concurrentRequests: Int = 16,
         stall: StallPolicy = .standard, audit: RepackAudit) {
        precondition(pieceBytes > 0 && concurrentRequests > 0)
        self.remote = remote
        self.files = files
        self.stagingDirectory = stagingDirectory
        self.coalesceGapBytes = coalesceGapBytes
        self.pieceBytes = pieceBytes
        self.concurrentRequests = concurrentRequests
        self.stall = stall
        self.audit = audit
    }

    struct Span: Equatable {
        let shard: String
        let offset: UInt64
        var length: UInt64
    }

    /// Spans to fetch, and for each input range its span and offset in it.
    static func coalesce(_ ranges: [Qwen4SourceRange],
                         gap: UInt64) -> (spans: [Span], placement: [(span: Int, offset: UInt64)]) {
        let order = ranges.indices.sorted {
            ranges[$0].shard != ranges[$1].shard
                ? ranges[$0].shard < ranges[$1].shard
                : ranges[$0].offset < ranges[$1].offset
        }
        var spans: [Span] = []
        var placement = Array(repeating: (span: 0, offset: UInt64(0)), count: ranges.count)
        for index in order {
            let range = ranges[index]
            if var last = spans.last, last.shard == range.shard,
               range.offset >= last.offset,
               range.offset <= last.offset + last.length + gap {
                let end = max(last.offset + last.length, range.offset + range.length)
                last.length = end - last.offset
                spans[spans.count - 1] = last
            } else {
                spans.append(Span(shard: range.shard, offset: range.offset, length: range.length))
            }
            placement[index] = (spans.count - 1, range.offset - spans[spans.count - 1].offset)
        }
        return (spans, placement)
    }

    /// One request's worth of a span: `length` bytes at `offset` inside it.
    struct Piece: Equatable {
        let span: Int
        let offset: UInt64
        let length: UInt64
    }

    /// Cuts every span into pieces of at most `pieceBytes`, in order.
    static func pieces(of spans: [Span], pieceBytes: UInt64) -> [Piece] {
        var out: [Piece] = []
        for (index, span) in spans.enumerated() {
            var offset: UInt64 = 0
            repeat {
                let length = min(pieceBytes, span.length - offset)
                out.append(Piece(span: index, offset: offset, length: length))
                offset += length
            } while offset < span.length
        }
        return out
    }

    /// Fetches the job's spans as pieces, `concurrentRequests` at a time.
    /// Each Hugging Face connection is slow on its own (0.3–1.7 MB/s
    /// measured on 2026-12-04) while eight together ran ~29 MB/s, so a
    /// serial fetch would take hours for a 20 GB checkpoint. Each piece lands
    /// in its own temporary file and is copied into its span's file at its
    /// offset through a 1 MiB buffer, then removed.
    func stage(_ ranges: [Qwen4SourceRange],
               progress: @escaping @Sendable (UInt64) -> Void) async throws -> Qwen4StagedRanges {
        let (spans, placement) = Self.coalesce(ranges, gap: coalesceGapBytes)
        try Posix.mkdirP(stagingDirectory)
        var opened: [(fd: Int32, path: String)] = []
        let cleanup = {
            for file in opened {
                close(file.fd)
                try? FileManager.default.removeItem(atPath: file.path)
            }
        }
        do {
            for (index, span) in spans.enumerated() {
                guard files[span.shard] != nil else {
                    throw RepackError.configurationInvalid(detail: "missing remote info for \(span.shard)")
                }
                let path = (stagingDirectory as NSString).appendingPathComponent(".qwen4-stage-\(index).tmp")
                if try Posix.entryKind(path) != .absent {
                    try FileManager.default.removeItem(atPath: path)
                }
                let fd = try Posix.openCreateRW(path)
                opened.append((fd, path))
                try Posix.ftruncate(fd, path: path, size: span.length)
            }
            let pieces = Self.pieces(of: spans, pieceBytes: pieceBytes)
            let counter = ByteCounter(pieces: pieces.count)
            let remote = self.remote, files = self.files, staging = self.stagingDirectory
            let stall = self.stall
            let targets = opened
            try await withThrowingTaskGroup(of: Void.self) { group in
                var next = 0
                func add() {
                    let index = next
                    let piece = pieces[index]
                    let span = spans[piece.span]
                    let info = files[span.shard]!
                    let target = targets[piece.span]
                    next += 1
                    group.addTask {
                        try Task.checkCancellation()
                        let path = (staging as NSString).appendingPathComponent(".qwen4-piece-\(index).tmp")
                        if try Posix.entryKind(path) != .absent {
                            try FileManager.default.removeItem(atPath: path)
                        }
                        defer { try? FileManager.default.removeItem(atPath: path) }
                        let file = try await Self.fetchWatched(
                            remote: remote, filename: span.shard, info: info,
                            offset: span.offset + piece.offset, length: Int(piece.length),
                            targetPath: path, stall: stall,
                            progress: { progress(counter.update(index, $0)) })
                        guard file.byteCount == piece.length else {
                            throw RepackError.remoteBodyTruncated(path: span.shard, expected: piece.length,
                                                                  actual: file.byteCount)
                        }
                        try Self.copy(from: file.path, into: target.fd, path: target.path,
                                      at: piece.offset, count: piece.length)
                    }
                }
                while next < min(concurrentRequests, pieces.count) { add() }
                while try await group.next() != nil {
                    if next < pieces.count { add() }
                }
            }
            for span in spans {
                audit.remoteBytesDownloaded += span.length
                audit.largestRemoteTransferBytes = max(audit.largestRemoteTransferBytes,
                                                       Int(min(span.length, pieceBytes)))
            }
            audit.remoteRangeRequests += UInt64(pieces.count)
            progress(spans.reduce(0) { $0 + $1.length })
            let locations = ranges.enumerated().map { index, range -> Qwen4StagedRanges.Location in
                let place = placement[index]
                return .init(fd: opened[place.span].fd, path: opened[place.span].path,
                             offset: place.offset, length: range.length)
            }
            return Qwen4StagedRanges(locations: locations, cleanup: cleanup)
        } catch {
            cleanup()
            throw error
        }
    }

    private struct Stalled: Error {}

    /// One piece, restarted on a fresh connection whenever it stalls.
    static func fetchWatched(remote: HuggingFaceRemoteSource, filename: String, info: RemoteFileInfo,
                             offset: UInt64, length: Int, targetPath: String, stall: StallPolicy,
                             progress: @escaping @Sendable (UInt64) -> Void) async throws -> TemporaryRangeFile {
        var restarts = 0
        while true {
            if restarts >= stall.maximumRestarts {
                return try await remote.downloadRangeToTempFile(
                    filename: filename, info: info, offset: offset, length: length,
                    targetPath: targetPath, progress: progress)
            }
            let watch = StallWatch()
            do {
                return try await withThrowingTaskGroup(of: TemporaryRangeFile?.self) { group in
                    group.addTask {
                        try await remote.downloadRangeToTempFile(
                            filename: filename, info: info, offset: offset, length: length,
                            targetPath: targetPath, progress: { watch.note($0); progress($0) })
                    }
                    group.addTask {
                        let tick = UInt64(stall.windowSeconds * 1e9 / 4)
                        while true {
                            try await Task.sleep(nanoseconds: tick)
                            if watch.stalled(window: stall.windowSeconds,
                                             minimumBytesPerSecond: stall.minimumBytesPerSecond) {
                                return nil
                            }
                        }
                    }
                    defer { group.cancelAll() }
                    guard let first = try await group.next(), let file = first else { throw Stalled() }
                    return file
                }
            } catch is Stalled {
                restarts += 1
                progress(0)
            }
        }
    }

    /// Bytes received over time for one attempt.
    private final class StallWatch: @unchecked Sendable {
        private let lock = NSLock()
        private let start = DispatchTime.now().uptimeNanoseconds
        private var samples: [(time: UInt64, bytes: UInt64)] = []

        func note(_ bytes: UInt64) {
            lock.lock(); defer { lock.unlock() }
            samples.append((DispatchTime.now().uptimeNanoseconds, bytes))
            if samples.count > 4096 { samples.removeFirst(2048) }
        }

        /// True once the attempt is a full window old and received under the
        /// floor during the last window.
        func stalled(window: Double, minimumBytesPerSecond: Double) -> Bool {
            lock.lock(); defer { lock.unlock() }
            let now = DispatchTime.now().uptimeNanoseconds
            let windowNs = UInt64(window * 1e9)
            guard now - start >= windowNs else { return false }
            let cutoff = now - windowNs
            let latest = samples.last?.bytes ?? 0
            let before = samples.last(where: { $0.time <= cutoff })?.bytes ?? 0
            // An inner retry restarts the count at zero.
            let received = latest >= before ? latest - before : latest
            return Double(received) < minimumBytesPerSecond * window
        }
    }

    private static func copy(from source: String, into fd: Int32, path: String,
                             at offset: UInt64, count: UInt64) throws {
        let input = try Posix.openReadNoFollow(source)
        defer { close(input) }
        let chunk = 1 << 20
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: chunk, alignment: 16 * 1024)
        defer { buffer.deallocate() }
        var done: UInt64 = 0
        while done < count {
            let n = Int(min(UInt64(chunk), count - done))
            try Posix.preadAll(fd: input, path: source, buf: buffer, count: n, offset: done)
            try Posix.pwriteAll(fd: fd, path: path, buf: UnsafeRawPointer(buffer), count: n, offset: offset + done)
            done += UInt64(n)
        }
    }

    /// Sums the per-piece progress of in-flight requests.
    private final class ByteCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var bytes: [UInt64]
        private var total: UInt64 = 0
        init(pieces: Int) { bytes = Array(repeating: 0, count: pieces) }
        func update(_ piece: Int, _ value: UInt64) -> UInt64 {
            lock.lock(); defer { lock.unlock() }
            total = total - bytes[piece] + value
            bytes[piece] = value
            return total
        }
    }
}
