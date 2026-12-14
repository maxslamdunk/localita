import CryptoKit
import Darwin
import Foundation
import Metal

/// Qwen4's fitted next-layer guess for the early read, mapped read-only from
/// the file `fit_qwen4_guess.py` writes. For each target layer 1..numLayers-1
/// it holds one router-shaped matrix: that layer's router plus a ridge
/// correction fitted offline, so that scoring layer L's router input with it
/// predicts layer L+1's router logits better than L+1's own router does. It is
/// stored as the router is, BF16 `[numExperts][hidden]`, so
/// `qwen4_router_logits_bf16` runs it unchanged. See
/// `results/benchmark-results-2026-12-14-ios-qwen4-fitted-guess/`.
///
/// Layout, little-endian: a 64-byte header (8-byte magic `TFQ4G1\0\0`, then
/// UInt32 numLayers, numExperts, hidden, firstTargetLayer, targetLayerCount,
/// zero padding), then per target layer BF16 `[numExperts][hidden]`.
///
/// The runtime ships the fitted file in its `NextLayerGuess/` resources, listed
/// in `index.json` with `"format": "qwen4"`, by the manifest's
/// `sourceSnapshotHash` and the file's SHA-256, as Gemma's guess is. A model
/// with no entry scores the early read with the next layer's own router.
public final class Qwen4NextLayerGuess {
    static let magic: [UInt8] = Array("TFQ4G1".utf8) + [0, 0]
    static let headerBytes = 64

    /// The whole mapped file; `weightsOffset(targetLayer:)` indexes into it.
    let buffer: MTLBuffer
    /// File name and SHA-256 of the mapped bytes, for logs.
    public let name: String
    public let sha256: String
    private let numLayers: Int
    private let matrixBytes: Int

    init(fileURL: URL, numLayers: Int, numExperts: Int, hidden: Int,
         device: MTLDevice) throws {
        matrixBytes = numExperts * hidden * MemoryLayout<UInt16>.size
        let expectedSize = Self.headerBytes + (numLayers - 1) * matrixBytes

        var info = stat()
        guard stat(fileURL.path, &info) == 0 else {
            throw ModelError.posixFailed(call: "stat(\(fileURL.path))", errno: errno)
        }
        guard Int(info.st_size) == expectedSize else {
            throw ModelError.indexCorrupt(detail: "Qwen4 next-layer guess file is \(info.st_size) "
                + "bytes, expected \(expectedSize)")
        }
        // The buffer's deallocator unmaps the file.
        buffer = try ResidentBuffer(fileURL: fileURL, fileOffset: 0,
                                    residentSize: UInt64(expectedSize), device: device).buffer

        let header = UnsafeRawBufferPointer(start: buffer.contents(), count: Self.headerBytes)
        let fields = (0..<5).map {
            UInt32(littleEndian: header.loadUnaligned(fromByteOffset: 8 + 4 * $0, as: UInt32.self))
        }
        let expected = [numLayers, numExperts, hidden, 1, numLayers - 1].map(UInt32.init)
        guard Array(header.prefix(8)) == Self.magic, fields == expected else {
            throw ModelError.indexCorrupt(detail: "Qwen4 next-layer guess header \(fields) does "
                + "not match this model \(expected)")
        }
        self.numLayers = numLayers
        name = fileURL.lastPathComponent
        sha256 = SHA256.hash(data: UnsafeRawBufferPointer(start: buffer.contents(), count: expectedSize))
            .map { String(format: "%02x", $0) }.joined()
    }

    private struct IndexEntry: Decodable {
        let format: String?
        let sourceSnapshotHash: String
        let file: String
        let sha256: String
    }

    /// The fitted guess the runtime ships for the Qwen4 model whose manifest
    /// has `sourceSnapshotHash`, or nil when it ships none. Throws when the
    /// shipped file is damaged: its hash must match the index.
    static func bundled(sourceSnapshotHash: String?, numLayers: Int, numExperts: Int,
                        hidden: Int, device: MTLDevice,
                        bundle: Bundle = .module) throws -> Qwen4NextLayerGuess? {
        guard let sourceSnapshotHash,
              let indexURL = bundle.url(forResource: "index", withExtension: "json",
                                        subdirectory: "NextLayerGuess") else { return nil }
        let entries = try JSONDecoder().decode([IndexEntry].self, from: Data(contentsOf: indexURL))
        guard let entry = entries.first(where: {
            $0.format == "qwen4" && $0.sourceSnapshotHash == sourceSnapshotHash
        }) else { return nil }
        let url = indexURL.deletingLastPathComponent().appendingPathComponent(entry.file)
        let guess = try Qwen4NextLayerGuess(fileURL: url, numLayers: numLayers,
                                            numExperts: numExperts, hidden: hidden, device: device)
        guard guess.sha256 == entry.sha256 else {
            throw ModelError.indexCorrupt(detail: "shipped Qwen4 next-layer guess \(entry.file) has "
                + "SHA-256 \(guess.sha256), expected \(entry.sha256)")
        }
        return guess
    }

    /// Where the matrix that scores `targetLayer`'s experts starts, 1..numLayers-1.
    func weightsOffset(targetLayer: Int) -> Int {
        precondition(targetLayer >= 1 && targetLayer < numLayers)
        return Self.headerBytes + (targetLayer - 1) * matrixBytes
    }
}
