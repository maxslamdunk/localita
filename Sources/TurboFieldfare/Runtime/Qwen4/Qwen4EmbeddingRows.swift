import Darwin
import Foundation

/// The embedding table, `token_embd.bin` (BF16 rows), read one row per
/// token instead of mapped into a `MTLBuffer`.
///
/// iOS wires every page of a buffer the GPU uses, for as long as the GPU uses
/// it, and a token reads one 4 KB row of the table. Kept in a GPU buffer, 1.x's
/// smaller 8-bit table counted 0.51 GB toward the ~6.3 GB of wired memory at
/// which iOS killed the app on the iPhone 17
/// (`results/benchmark-results-2026-12-05-ios-qwen4-slots16/`). Read with
/// `pread`, its pages are ordinary file cache that iOS can drop.
final class Qwen4EmbeddingRows: @unchecked Sendable {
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
