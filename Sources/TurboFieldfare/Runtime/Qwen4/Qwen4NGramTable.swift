import Foundation

/// The Qwen4 n-gram tables (`ngram.bin`) and the CPU row gather that feeds
/// `Qwen4PLE.encodeDequantRows`.
///
/// Each row is one 72 B record: 64 B of 4-bit weights (128 values, MLX
/// packing, low nibble first) | 2 BF16 scales | 2 BF16 biases. Head `h`'s
/// table holds `headSizes[h]` records starting at `headByteOffsets[h]`; by
/// default the tables are packed back to back in head order.
///
/// Format 2.0 (ISTA) rows are GGUF Q8_0, 136 B (`rowBytes`), and head `h`'s
/// table starts at the manifest's `fileOffset` (its `rowOffset` × 136; the
/// runtime never computes it).
///
/// Records are read with `pread`, never mapped: the file is ~11.5 GB, and
/// without the extended-virtual-addressing entitlement an iOS app may not be
/// able to map that much address space. A decode token reads 16 records
/// (1,152 B), so the syscalls are cheap; the file cache keeps repeated rows.
public final class Qwen4NGramTable: @unchecked Sendable {
    public static let recordBytes = 72
    /// Format 2.0 (ISTA): a GGUF Q8_0 row of 128 values, 4 blocks of 34 B.
    public static let q8_0RecordBytes = 136

    /// Bytes per row: `recordBytes` (1.x) or `q8_0RecordBytes` (2.0).
    public let rowBytes: Int

    public let headSizes: [UInt64]
    public let headByteOffsets: [Int]
    public let byteCount: Int
    private let fd: Int32

    public enum TableError: Error, Equatable {
        case open(String, Int32)
        case tooSmall(expected: Int, actual: Int)
        case read(Int32)
    }

    /// Back-to-back layout: `offset_h = rowBytes * sum_{j < h} size_j`.
    public static func packedOffsets(headSizes: [UInt64], rowBytes: Int = recordBytes) -> [Int] {
        var offsets: [Int] = []
        var running = 0
        for size in headSizes {
            offsets.append(running)
            running += Int(size) * rowBytes
        }
        return offsets
    }

    public init(url: URL, headSizes: [UInt64], headByteOffsets: [Int]? = nil,
                rowBytes: Int = Qwen4NGramTable.recordBytes) throws {
        precondition(rowBytes > 0 && rowBytes % 2 == 0, "rows are whole 16-bit words")
        let offsets = headByteOffsets ?? Self.packedOffsets(headSizes: headSizes, rowBytes: rowBytes)
        precondition(offsets.count == headSizes.count, "one offset per head")
        var needed = 0
        for (size, offset) in zip(headSizes, offsets) {
            needed = max(needed, offset + Int(size) * rowBytes)
        }
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw TableError.open(url.path, errno) }
        var info = stat()
        guard fstat(fd, &info) == 0 else {
            let code = errno
            close(fd)
            throw TableError.open(url.path, code)
        }
        let length = Int(info.st_size)
        guard length >= needed else {
            close(fd)
            throw TableError.tooSmall(expected: needed, actual: length)
        }
        self.fd = fd
        self.byteCount = length
        self.headSizes = headSizes
        self.headByteOffsets = offsets
        self.rowBytes = rowBytes
    }

    deinit {
        close(fd)
    }

    /// Copies the record of each id into `destination`, in order:
    /// `ids[t * heads + h]` is head `h`'s row for token `t`, and its record
    /// lands at `destination + (t * heads + h) * rowBytes`. `ids.count` must be a
    /// multiple of the head count.
    public func gather(ids: UnsafeBufferPointer<UInt32>, into destination: UnsafeMutableRawPointer) throws {
        let heads = headSizes.count
        precondition(ids.count % heads == 0, "ids must hold whole tokens")
        for index in 0..<ids.count {
            let h = index % heads
            let row = UInt64(ids[index])
            precondition(row < headSizes[h], "row \(row) out of range for head \(h)")
            let offset = off_t(headByteOffsets[h]) + off_t(row) * off_t(rowBytes)
            let target = destination + index * rowBytes
            var done = 0
            while done < rowBytes {
                let n = pread(fd, target + done, rowBytes - done, offset + off_t(done))
                if n < 0 {
                    if errno == EINTR { continue }
                    throw TableError.read(errno)
                }
                if n == 0 { throw TableError.read(EIO) }
                done += n
            }
        }
    }

    public func gather(ids: [UInt32], into destination: UnsafeMutableRawPointer) throws {
        try ids.withUnsafeBufferPointer { try gather(ids: $0, into: destination) }
    }
}
