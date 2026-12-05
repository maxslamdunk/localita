import Darwin
import Foundation

/// The embedding table's weight bytes, read from `model_weights.bin` one row
/// per token instead of mapped into the resident `MTLBuffer`.
///
/// iOS wires every page of a buffer the GPU uses, for as long as the GPU uses
/// it. The 8-bit table is 508.6 MB, and a token reads one 2 KB row of it. Kept
/// in the resident buffer, the table counted 0.51 GB toward the ~6.3 GB of
/// wired memory at which iOS killed the app on the iPhone 17
/// (`results/benchmark-results-2026-12-05-ios-qwen4-slots16/`). Read with
/// `pread`, its pages are ordinary file cache that iOS can drop.
///
/// The table's scales and biases (31.8 MB) stay in the resident buffer.
final class Qwen4EmbeddingRows: @unchecked Sendable {
    /// Where the resident `MTLBuffer` should start in the file so it leaves
    /// out a leading tensor of `weightSize` bytes, or 0 to keep it in. The
    /// tensor must start the file and end on a page boundary inside it, so
    /// the buffer can begin right after it.
    static func gpuStart(weightOffset: UInt64, weightSize: UInt64,
                         residentSize: UInt64, pageSize: UInt64) -> UInt64 {
        guard weightOffset == 0, weightSize > 0, weightSize < residentSize,
              pageSize > 0, weightSize % pageSize == 0 else { return 0 }
        return weightSize
    }

    let rows: Int
    let rowBytes: Int
    private let fd: Int32
    private let fileOffset: UInt64

    init(fileURL: URL, fileOffset: UInt64, rows: Int, rowBytes: Int) throws {
        guard rows > 0, rowBytes > 0 else {
            throw ModelError.indexCorrupt(detail: "embedding table of \(rows) rows × \(rowBytes) B")
        }
        let fd = open(fileURL.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw ModelError.posixFailed(call: "open(\(fileURL.path))", errno: errno)
        }
        var info = stat()
        guard fstat(fd, &info) == 0 else {
            let e = errno
            close(fd)
            throw ModelError.posixFailed(call: "fstat(\(fileURL.path))", errno: e)
        }
        guard UInt64(max(0, info.st_size)) >= fileOffset + UInt64(rows) * UInt64(rowBytes) else {
            close(fd)
            throw ModelError.indexCorrupt(detail: "embedding table runs past the end of \(fileURL.lastPathComponent)")
        }
        self.fd = fd
        self.fileOffset = fileOffset
        self.rows = rows
        self.rowBytes = rowBytes
    }

    deinit { close(fd) }

    /// Copies each token's row to `destination`, token `i` at `i × rowBytes`.
    func read(tokens: [Int32], into destination: UnsafeMutableRawPointer) throws {
        for (i, token) in tokens.enumerated() {
            guard token >= 0, Int(token) < rows else {
                throw ModelError.indexCorrupt(detail: "token \(token) outside the \(rows)-row embedding table")
            }
            let start = off_t(fileOffset + UInt64(token) * UInt64(rowBytes))
            let row = destination.advanced(by: i * rowBytes)
            var done = 0
            while done < rowBytes {
                let n = pread(fd, row.advanced(by: done), rowBytes - done, start + off_t(done))
                if n < 0 {
                    if errno == EINTR { continue }
                    throw ModelError.posixFailed(call: "pread(embedding row)", errno: errno)
                }
                guard n > 0 else {
                    throw ModelError.indexCorrupt(detail: "embedding row \(token) cut short")
                }
                done += n
            }
        }
    }
}
