import Foundation
import TurboFieldfareFormat

/// The Qwen4 checkpoints this installer knows how to repack.
public enum Qwen4SupportedSource {
    /// `--source` key for the CLI and the stem of the installed folder.
    public static let unslothKey = "qwen4-unsloth"
    public static let unslothRepoID = "unsloth/Qwen4-35B-A3B-MLX-4bit"
    /// The commit `main` resolved to on 2026-12-05. Its
    /// `model.safetensors.index.json` has the digest the port was built and
    /// installed against (`AppModelInstallDescriptor.qwen4`), so an install
    /// made from `main` before the pin is the same model.
    public static let unslothRevision = "f8a506500fc92edbc677b9155bf561745b85d942"
}

/// Entry points of the Qwen4 `.gturbo` installer.
public enum Qwen4Repack {
    /// Repacks a checkpoint already on this machine (`config.json`,
    /// `model.safetensors.index.json`, the text shards and the tokenizer
    /// files in `sourceDirectory`).
    public static func runLocal(
        sourceDirectory: String,
        options: Qwen4RepackOptions,
        audit: RepackAudit = RepackAudit(),
        progress: @escaping @Sendable (ModelInstallProgress) -> Void = { _ in }
    ) async throws -> Qwen4RepackResult {
        try await runLocal(sourceDirectory: sourceDirectory, options: options, audit: audit,
                           progress: progress, wrapReader: { $0 })
    }

    /// `wrapReader` lets tests interpose on source reads (to interrupt a run).
    static func runLocal(
        sourceDirectory: String,
        options: Qwen4RepackOptions,
        audit: RepackAudit,
        progress: @escaping @Sendable (ModelInstallProgress) -> Void,
        wrapReader: (Qwen4SourceReader) -> Qwen4SourceReader
    ) async throws -> Qwen4RepackResult {
        try Qwen4RepackEngine.validate(options)
        let lock = try InstallLock.acquire(outputDirectory: options.outputDir)
        defer { withExtendedLifetime(lock) {} }
        let paths = lock.paths
        try Qwen4RepackEngine.preflight(paths: paths, options: options)
        progress(.downloadingMetadata)
        let snapshot = try Qwen4SourceSnapshot.loadLocal(directory: sourceDirectory)
        let plan = try Qwen4InstallPlan.make(snapshot: snapshot, windowBytes: UInt64(options.windowBytes))
        audit.sourceSnapshotSha256 = snapshot.metadata.indexSha256Hex
        audit.tensorsDroppedMultimodal = snapshot.excludedTensorNames
        let engine = Qwen4RepackEngine(
            plan: plan, snapshot: snapshot,
            reader: wrapReader(Qwen4LocalSourceReader(directory: sourceDirectory)),
            options: options, audit: audit,
            fetchTokenizer: { name, destination, required in
                let source = (sourceDirectory as NSString).appendingPathComponent(name)
                guard FileManager.default.fileExists(atPath: source) else {
                    if required { throw RepackError.missingTensor(name: name) }
                    return false
                }
                let data = try Posix.readBoundedData(source, maximumBytes: 64 * 1024 * 1024,
                                                     followCallerSymlink: true)
                try data.write(to: URL(fileURLWithPath: destination), options: [.atomic])
                return true
            })
        return try await run(engine, paths: paths, resume: options.resume, progress: progress)
    }

    /// Streams the checkpoint from Hugging Face by byte range, as the Gemma
    /// installer does on the phone: metadata and shard headers first, then
    /// one job window at a time into a temporary file inside the partial
    /// directory. The source checkpoint is never on disk whole.
    public static func runRemote(
        repoID: String = Qwen4SupportedSource.unslothRepoID,
        revision: String = Qwen4SupportedSource.unslothRevision,
        token: String? = nil,
        options: Qwen4RepackOptions,
        downloadSession: RemoteDownloadSession = RemoteDownloadSession(),
        baseURL: URL = URL(string: "https://huggingface.co")!,
        retryPolicy: RemoteRetryPolicy = RemoteRetryPolicy(),
        audit: RepackAudit = RepackAudit(),
        progress: @escaping @Sendable (ModelInstallProgress) -> Void = { _ in }
    ) async throws -> Qwen4RepackResult {
        try Qwen4RepackEngine.validate(options)
        let lock = try InstallLock.acquire(outputDirectory: options.outputDir)
        defer { withExtendedLifetime(lock) {} }
        let paths = lock.paths
        try Qwen4RepackEngine.preflight(paths: paths, options: options)
        let remote = HuggingFaceRemoteSource(
            repoID: repoID, requestedRevision: revision, token: token,
            downloadSession: downloadSession, baseURL: baseURL,
            tempDirectory: paths.partialDirectory, retryPolicy: retryPolicy)
        progress(.downloadingMetadata)
        do {
            let (snapshot, files, commit) = try await Qwen4RemoteSnapshotLoader.load(
                remote: remote, metadataDirectory: paths.metadataDirectory, audit: audit)
            let pinned = remote.pinned(commit: commit)
            let plan = try Qwen4InstallPlan.make(snapshot: snapshot, windowBytes: UInt64(options.windowBytes))
            audit.remoteRepoID = repoID
            audit.remoteRequestedRevision = revision
            audit.remoteResolvedCommit = commit
            audit.remoteRangeStreamingSupported = true
            audit.sourceSnapshotSha256 = snapshot.metadata.indexSha256Hex
            audit.tensorsDroppedMultimodal = snapshot.excludedTensorNames
            let resolved = Qwen4RepackOptions(
                outputDir: options.outputDir, modelID: options.modelID,
                sourceRevision: commit, windowBytes: options.windowBytes,
                tileBytes: options.tileBytes, minFreeReserveBytes: options.minFreeReserveBytes,
                overwrite: options.overwrite, resume: options.resume)
            let staging = (paths.partialDirectory as NSString).appendingPathComponent(".qwen4-staging")
            let engine = Qwen4RepackEngine(
                plan: plan, snapshot: snapshot,
                reader: Qwen4RemoteSourceReader(remote: pinned, files: files,
                                                stagingDirectory: staging, audit: audit),
                options: resolved, audit: audit,
                fetchTokenizer: { name, destination, required in
                    let info: RemoteFileInfo
                    do { info = try await pinned.resolveFileInfo(filename: name, audit: audit) }
                    catch {
                        if !required, isNotFound(error) { return false }
                        throw error
                    }
                    try await pinned.fetchSmallFile(filename: name, info: info, capBytes: 64 * 1024 * 1024,
                                                    outputPath: destination, audit: audit)
                    return true
                })
            let result = try await run(engine, paths: paths, resume: options.resume, progress: progress,
                                       cleanupBeforePromotion: [staging, paths.metadataDirectory])
            return result
        } catch {
            discardFreshPartial(paths: paths, resume: options.resume)
            throw error
        }
    }

    private static func run(_ engine: Qwen4RepackEngine, paths: RemoteInstallPaths, resume: Bool,
                            progress: @escaping @Sendable (ModelInstallProgress) -> Void,
                            cleanupBeforePromotion: [String] = []) async throws -> Qwen4RepackResult {
        do {
            return try await engine.run(paths: paths, progress: progress,
                                        cleanupBeforePromotion: cleanupBeforePromotion)
        } catch {
            discardFreshPartial(paths: paths, resume: resume)
            throw error
        }
    }

    /// A fresh run that failed before its first checkpoint leaves nothing
    /// to resume; anything later is kept for `resume`.
    private static func discardFreshPartial(paths: RemoteInstallPaths, resume: Bool) {
        guard !resume, (try? Posix.entryKind(paths.checkpointFile)) != .regular else { return }
        try? FileManager.default.removeItem(atPath: paths.partialDirectory)
    }

    private static func isNotFound(_ error: Error) -> Bool {
        if case RepackError.remoteHTTPStatus(_, 404) = error { return true }
        if case RepackError.remoteHTTPResponse(_, 404, _) = error { return true }
        return false
    }
}

/// Fetches the index, the config and the text shards' safetensors headers.
enum Qwen4RemoteSnapshotLoader {
    static func load(remote: HuggingFaceRemoteSource, metadataDirectory: String,
                     audit: RepackAudit) async throws
        -> (snapshot: Qwen4SourceSnapshot, files: [String: RemoteFileInfo], commit: String) {
        try Posix.mkdirP(metadataDirectory)
        let indexInfo = try await remote.resolveFileInfo(filename: "model.safetensors.index.json", audit: audit)
        let pinned = remote.pinned(commit: indexInfo.resolvedCommit)
        let configInfo = try await pinned.resolveFileInfo(filename: "config.json", audit: audit)
        guard configInfo.resolvedCommit == indexInfo.resolvedCommit else {
            throw RepackError.remoteProtocolInvalid(detail: "config commit differs from index commit")
        }
        for (name, info, cap) in [("model.safetensors.index.json", indexInfo, UInt64(4 << 20)),
                                  ("config.json", configInfo, UInt64(4 << 20))] {
            try await pinned.fetchSmallFile(
                filename: name, info: info, capBytes: cap,
                outputPath: (metadataDirectory as NSString).appendingPathComponent(name), audit: audit)
        }
        let metadata = try IndexLoader.load(snapshotDir: metadataDirectory)
        var files: [String: RemoteFileInfo] = [:]
        var headers: [(shard: String, header: Safetensors.Header)] = []
        for shard in Qwen4SourceSnapshot.textShards(metadata: metadata) {
            try Task.checkCancellation()
            let info = try await pinned.resolveFileInfo(filename: shard, audit: audit)
            guard info.resolvedCommit == indexInfo.resolvedCommit else {
                throw RepackError.remoteProtocolInvalid(detail: "shard \(shard) commit differs from index commit")
            }
            guard info.acceptsRanges else {
                throw RepackError.remoteProtocolInvalid(detail: "shard \(shard) does not advertise byte ranges")
            }
            guard info.size >= 8 else {
                throw RepackError.safetensorsHeaderInvalid(path: shard, detail: "remote reports \(info.size) bytes")
            }
            files[shard] = info
            let prefix = try await fetch(pinned, shard, info, offset: 0, length: 8, audit: audit)
            let headerSize = prefix.enumerated().reduce(UInt64(0)) { value, byte in
                value | UInt64(byte.element) << UInt64(byte.offset * 8)
            }
            guard headerSize <= Safetensors.maxHeaderBytes, headerSize <= info.size - 8 else {
                throw RepackError.safetensorsHeaderTooLarge(path: shard, size: headerSize)
            }
            let headerData = try await fetch(pinned, shard, info, offset: 8, length: Int(headerSize), audit: audit)
            headers.append((shard, try Safetensors.parseHeaderBytes(path: shard, fileSize: info.size,
                                                                     headerBytes: headerData)))
        }
        let snapshot = try Qwen4SourceSnapshot.make(metadata: metadata, shardHeaders: headers)
        return (snapshot, files, indexInfo.resolvedCommit)
    }

    private static func fetch(_ remote: HuggingFaceRemoteSource, _ shard: String, _ info: RemoteFileInfo,
                              offset: UInt64, length: Int, audit: RepackAudit) async throws -> Data {
        let file = try await remote.downloadRangeToTempFile(filename: shard, info: info, offset: offset,
                                                            length: length, audit: audit)
        defer { try? FileManager.default.removeItem(atPath: file.path) }
        let data = try Posix.readBoundedData(file.path, maximumBytes: Safetensors.maxHeaderBytes)
        guard data.count == length else {
            throw RepackError.safetensorsHeaderInvalid(path: shard, detail: "short header read")
        }
        return data
    }
}
