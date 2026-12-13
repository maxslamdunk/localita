import Darwin
import Foundation

/// Where the i-quant experts come from: a GGUF on Hugging Face at a pinned
/// commit, and what each layer file built from it must be.
public struct Qwen4IQExpertSource: Sendable {
    public let repoID: String
    public let revision: String
    public let file: String
    public let ggufBytes: UInt64
    public let source: String
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let experts: Int
    public let alignment: Int
    public let partAlignment: Int
    public let layers: [Qwen4IQExpertTable.Layer]

    public init(repoID: String, revision: String, file: String, ggufBytes: UInt64, source: String,
                hiddenSize: Int, intermediateSize: Int, experts: Int, alignment: Int, partAlignment: Int,
                layers: [Qwen4IQExpertTable.Layer]) {
        self.repoID = repoID
        self.revision = revision
        self.file = file
        self.ggufBytes = ggufBytes
        self.source = source
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.experts = experts
        self.alignment = alignment
        self.partAlignment = partAlignment
        self.layers = layers
    }

    /// ISTA's GSQ-RCO IQ3_XXS build, the Qwen4 default since 2026-12-13.
    public static let ista = Qwen4IQExpertSource(
        repoID: Qwen4IQExpertTable.repoID, revision: Qwen4IQExpertTable.revision,
        file: Qwen4IQExpertTable.file, ggufBytes: Qwen4IQExpertTable.ggufBytes,
        source: Qwen4IQExpertTable.source, hiddenSize: Qwen4IQExpertTable.hiddenSize,
        intermediateSize: Qwen4IQExpertTable.intermediateSize, experts: Qwen4IQExpertTable.experts,
        alignment: Qwen4IQExpertTable.alignment, partAlignment: Qwen4IQExpertTable.partAlignment,
        layers: Qwen4IQExpertTable.layers)

    /// One layer file's size: a stride per expert.
    public func fileBytes(_ layer: Qwen4IQExpertTable.Layer) -> UInt64 { layer.stride * UInt64(experts) }

    /// Every layer file, summed.
    public var totalFileBytes: UInt64 { layers.reduce(0) { $0 + fileBytes($1) } }
}

/// Installs the i-quant routed experts beside an installed Qwen4 model, into
/// `<model>/packed_experts_iq/`, where `Qwen4Engine.installedIQExperts(in:)`
/// finds them. Byte for byte what `gguf_experts_relayout.py` writes: per
/// layer, 256 blobs of gate | up | down, each part one expert's slice of the
/// GGUF's stacked tensor, padded to the layer's stride.
///
/// Per layer, the three tensors are fetched by range into temporary files
/// (`Qwen4RemoteSourceReader`, the base install's concurrent fetcher), then
/// the layer file is written start to end through a 256 KiB buffer and
/// hashed as it goes; a hash that differs from the pinned one fails the
/// install. Memory stays bounded: nothing larger than the buffer is in the
/// heap. Each finished layer is fsynced and renamed into place, so a resumed
/// install keeps it. The layout file is written last and the folder renamed
/// from `packed_experts_iq.partial`, so the runtime never sees half a set.
public enum Qwen4IQExpertInstall {
    public static let directoryName = "packed_experts_iq"
    public static let layoutFile = "iq_layout.json"
    static let formatTag = "qwen4-iq-experts"
    static let copyBytes = 256 * 1024

    public struct Result: Sendable, Equatable {
        /// The finished folder, or nil when `layers` named a subset.
        public let directory: String?
        public let layersWritten: Int
        public let layersReused: Int
        public let bytesDownloaded: UInt64
    }

    public static func finalDirectory(modelDirectory: String) -> String {
        (modelDirectory as NSString).appendingPathComponent(directoryName)
    }

    /// Whether the set is in place: its layout file is written last.
    public static func isInstalled(modelDirectory: String) -> Bool {
        let layout = (finalDirectory(modelDirectory: modelDirectory) as NSString)
            .appendingPathComponent(layoutFile)
        return FileManager.default.fileExists(atPath: layout)
    }

    /// Layer-file bytes still to write: none once installed, else the
    /// layers a stopped install has not finished.
    public static func remainingBytes(modelDirectory: String, source: Qwen4IQExpertSource = .ista) -> UInt64 {
        if isInstalled(modelDirectory: modelDirectory) { return 0 }
        guard let paths = try? RemoteInstallPaths(outputDirectory: finalDirectory(modelDirectory: modelDirectory)) else {
            return source.totalFileBytes
        }
        return source.layers.reduce(0) { sum, layer in
            finished(layer, source: source, in: paths.partialDirectory) ? sum : sum + source.fileBytes(layer)
        }
    }

    /// The largest layer's three tensors: the staging a layer needs on disk
    /// beside its file.
    public static func stagingBytes(source: Qwen4IQExpertSource = .ista) -> UInt64 {
        source.layers.map { ($0.gateUpBytes * 2 + $0.downBytes) * UInt64(source.experts) }.max() ?? 0
    }

    /// `layers` limits the run to some layers (a check against the real
    /// source without fetching all of it): those files are written into the
    /// partial folder and kept, and the set is not finished.
    ///
    /// Once the set is in place, an install from before 2026-12-13 loses its
    /// affine experts (`Qwen4AffineExpertRemoval`).
    public static func run(
        modelDirectory: String,
        source: Qwen4IQExpertSource = .ista,
        layers: [Int]? = nil,
        token: String? = nil,
        downloadSession: RemoteDownloadSession = RemoteDownloadSession(),
        baseURL: URL = URL(string: "https://huggingface.co")!,
        retryPolicy: RemoteRetryPolicy = RemoteRetryPolicy(),
        concurrentRequests: Int = 16,
        audit: RepackAudit = RepackAudit(),
        progress: @escaping @Sendable (ModelInstallProgress) -> Void = { _ in }
    ) async throws -> Result {
        try validate(source)
        let final = finalDirectory(modelDirectory: modelDirectory)
        if isInstalled(modelDirectory: modelDirectory) {
            try Qwen4AffineExpertRemoval.run(modelDirectory: modelDirectory)
            return Result(directory: final, layersWritten: 0, layersReused: source.layers.count, bytesDownloaded: 0)
        }
        let lock = try InstallLock.acquire(outputDirectory: final)
        defer { withExtendedLifetime(lock) {} }
        let paths = lock.paths
        if try Posix.entryKind(final) != .absent {
            // A folder without its layout file is not a finished set.
            try FileManager.default.removeItem(atPath: final)
        }
        try Posix.mkdirP(paths.partialDirectory)
        let selected = layers.map(Set.init)
        let todo = source.layers.filter { selected?.contains($0.layer) ?? true }
        let pending = todo.filter { !finished($0, source: source, in: paths.partialDirectory) }
        let reused = todo.count - pending.count
        let total = todo.reduce(UInt64(0)) { $0 + source.fileBytes($1) }
        let reusedBytes = total - pending.reduce(UInt64(0)) { $0 + source.fileBytes($1) }
        progress(.planning(downloadBytes: total - reusedBytes, outputBytes: total))
        let need = pending.reduce(UInt64(0)) { $0 + source.fileBytes($1) } + stagingBytes(source: source)
        progress(.checkingDisk(try DiskSpaceChecker.requireAvailable(path: paths.partialDirectory, bytes: need)))

        progress(.downloadingMetadata)
        let remote = HuggingFaceRemoteSource(
            repoID: source.repoID, requestedRevision: source.revision, token: token,
            downloadSession: downloadSession, baseURL: baseURL,
            tempDirectory: paths.partialDirectory, retryPolicy: retryPolicy)
        let info = try await remote.resolveFileInfo(filename: source.file, audit: audit)
        guard info.resolvedCommit == source.revision else {
            throw RepackError.remoteProtocolInvalid(
                detail: "\(source.file) resolved to \(info.resolvedCommit), pinned \(source.revision)")
        }
        guard info.acceptsRanges, info.size == source.ggufBytes else {
            throw RepackError.remoteProtocolInvalid(
                detail: "\(source.file): \(info.size) bytes, ranges \(info.acceptsRanges); pinned \(source.ggufBytes)")
        }
        let staging = (paths.partialDirectory as NSString).appendingPathComponent(".iq-staging")
        defer { try? FileManager.default.removeItem(atPath: staging) }
        let reader = Qwen4RemoteSourceReader(remote: remote.pinned(commit: info.resolvedCommit),
                                             files: [source.file: info], stagingDirectory: staging,
                                             concurrentRequests: concurrentRequests, audit: audit)
        let scratch = UnsafeMutableRawBufferPointer.allocate(byteCount: copyBytes, alignment: 16384)
        defer { scratch.deallocate() }

        var downloaded: UInt64 = 0
        for layer in pending {
            try Task.checkCancellation()
            let base = downloaded
            let fetched = source.fileBytes(layer)
            progress(.copyingPayload(reusedBytes: reusedBytes, downloadedThisRunBytes: base, totalBytes: total))
            let n = UInt64(source.experts)
            let staged = try await reader.stage([
                Qwen4SourceRange(shard: source.file, offset: layer.ggufGateOffset, length: layer.gateUpBytes * n),
                Qwen4SourceRange(shard: source.file, offset: layer.ggufUpOffset, length: layer.gateUpBytes * n),
                Qwen4SourceRange(shard: source.file, offset: layer.ggufDownOffset, length: layer.downBytes * n),
            ], progress: { bytes in
                // Source bytes count toward the layer's file bytes, which
                // differ only by padding.
                let staged = min(bytes, fetched)
                progress(.copyingPayload(reusedBytes: reusedBytes, downloadedThisRunBytes: base + staged,
                                         totalBytes: total))
            })
            try write(layer, from: staged, source: source, into: paths.partialDirectory,
                      scratch: scratch)
            staged.release()
            downloaded += source.fileBytes(layer)
            progress(.copyingPayload(reusedBytes: reusedBytes, downloadedThisRunBytes: downloaded, totalBytes: total))
        }

        guard selected == nil else {
            return Result(directory: nil, layersWritten: pending.count, layersReused: reused,
                          bytesDownloaded: downloaded)
        }
        progress(.finalizing)
        try? FileManager.default.removeItem(atPath: staging)
        let layoutPath = (paths.partialDirectory as NSString).appendingPathComponent(layoutFile)
        try Posix.atomicWrite(try layoutJSON(source), to: layoutPath, durableIn: paths.partialDirectory)
        try Posix.rename(from: paths.partialDirectory, to: final)
        try Posix.fsyncDirectory(paths.parentDirectory)
        try Qwen4AffineExpertRemoval.run(modelDirectory: modelDirectory)
        return Result(directory: final, layersWritten: pending.count, layersReused: reused,
                      bytesDownloaded: downloaded)
    }

    /// Discards a stopped install's layers.
    public static func discardPartial(modelDirectory: String) throws {
        let paths = try RemoteInstallPaths(outputDirectory: finalDirectory(modelDirectory: modelDirectory))
        if try Posix.entryKind(paths.partialDirectory) != .absent {
            try FileManager.default.removeItem(atPath: paths.partialDirectory)
        }
    }

    // MARK: - Internals

    /// A layer is finished once its file is renamed into place at full size;
    /// it was hashed and fsynced before the rename.
    static func finished(_ layer: Qwen4IQExpertTable.Layer, source: Qwen4IQExpertSource,
                         in directory: String) -> Bool {
        let path = (directory as NSString).appendingPathComponent(layer.file)
        guard let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? NSNumber else {
            return false
        }
        return size.uint64Value == source.fileBytes(layer)
    }

    static func validate(_ source: Qwen4IQExpertSource) throws {
        for layer in source.layers {
            let gate = layer.gateUpBytes, down = layer.downBytes
            let partAlign = UInt64(source.partAlignment)
            func up(_ v: UInt64, _ a: UInt64) -> UInt64 { (v + a - 1) / a * a }
            guard layer.upOffset == up(gate, partAlign),
                  layer.downOffset == up(layer.upOffset + gate, partAlign),
                  layer.stride == up(layer.downOffset + down, UInt64(source.alignment)),
                  !layer.file.contains("/"), layer.file.hasSuffix(".bin"), layer.sha256.count == 64 else {
                throw RepackError.configurationInvalid(detail: "IQ experts: layer \(layer.layer) table is inconsistent")
            }
            for offset in [layer.ggufGateOffset, layer.ggufUpOffset] where offset + gate * UInt64(source.experts) > source.ggufBytes {
                throw RepackError.configurationInvalid(detail: "IQ experts: layer \(layer.layer) lies past the file")
            }
            guard layer.ggufDownOffset + down * UInt64(source.experts) <= source.ggufBytes else {
                throw RepackError.configurationInvalid(detail: "IQ experts: layer \(layer.layer) lies past the file")
            }
        }
    }

    /// Writes the layer file start to end: for each expert its gate, up and
    /// down slices, zero padding between them, hashed as written.
    static func write(_ layer: Qwen4IQExpertTable.Layer, from staged: Qwen4StagedRanges,
                      source: Qwen4IQExpertSource, into directory: String,
                      scratch: UnsafeMutableRawBufferPointer) throws {
        let path = (directory as NSString).appendingPathComponent(layer.file)
        let partPath = path + ".part"
        if try Posix.entryKind(partPath) != .absent { try FileManager.default.removeItem(atPath: partPath) }
        let fd = try Posix.openCreateRW(partPath)
        var closed = false
        defer { if !closed { close(fd) } }
        var hasher = Sha256Stream()
        var offset: UInt64 = 0
        let base = scratch.baseAddress!

        func emit(range: Int, from start: UInt64, count: UInt64) throws {
            var done: UInt64 = 0
            while done < count {
                let n = Int(min(UInt64(scratch.count), count - done))
                try staged.read(range: range, offset: start + done, count: n, into: base)
                try put(n)
                done += UInt64(n)
            }
        }
        func zeros(_ count: UInt64) throws {
            var done: UInt64 = 0
            while done < count {
                let n = Int(min(UInt64(scratch.count), count - done))
                memset(base, 0, n)
                try put(n)
                done += UInt64(n)
            }
        }
        func put(_ n: Int) throws {
            hasher.update(UnsafeRawBufferPointer(start: base, count: n))
            try Posix.pwriteAll(fd: fd, path: partPath, buf: UnsafeRawPointer(base), count: n, offset: offset)
            offset += UInt64(n)
        }

        for expert in 0..<UInt64(source.experts) {
            try Task.checkCancellation()
            try emit(range: 0, from: expert * layer.gateUpBytes, count: layer.gateUpBytes)
            try zeros(layer.upOffset - layer.gateUpBytes)
            try emit(range: 1, from: expert * layer.gateUpBytes, count: layer.gateUpBytes)
            try zeros(layer.downOffset - layer.upOffset - layer.gateUpBytes)
            try emit(range: 2, from: expert * layer.downBytes, count: layer.downBytes)
            try zeros(layer.stride - layer.downOffset - layer.downBytes)
        }
        let digest = hasher.finalizeHexString()
        guard digest == layer.sha256 else {
            try? FileManager.default.removeItem(atPath: partPath)
            throw RepackError.configurationInvalid(
                detail: "IQ experts: \(layer.file) hashed \(digest), pinned \(layer.sha256)")
        }
        try Posix.fsync(fd, path: partPath)
        close(fd)
        closed = true
        try Posix.rename(from: partPath, to: path)
    }

    /// `iq_layout.json` as `Qwen4IQExpertSet` reads it.
    static func layoutJSON(_ source: Qwen4IQExpertSource) throws -> Data {
        var layers: [String: [String: Any]] = [:]
        for layer in source.layers {
            layers[String(layer.layer)] = [
                "file": layer.file, "gate_up_type_id": layer.gateUpType, "down_type_id": layer.downType,
                "gate_offset": 0, "up_offset": layer.upOffset, "down_offset": layer.downOffset,
                "payload_bytes": layer.downOffset + layer.downBytes, "stride": layer.stride,
                "file_bytes": source.fileBytes(layer), "sha256": layer.sha256,
            ]
        }
        let root: [String: Any] = [
            "format": formatTag, "version": 1, "source": source.source,
            "hidden_size": source.hiddenSize, "intermediate_size": source.intermediateSize,
            "experts": source.experts, "num_layers": source.layers.count,
            "alignment": source.alignment, "part_alignment": source.partAlignment, "layers": layers,
        ]
        return try JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
    }
}
