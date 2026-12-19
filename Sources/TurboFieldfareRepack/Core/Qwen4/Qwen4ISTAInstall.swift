import Darwin
import Foundation
import TurboFieldfareFormat

/// Installs a Qwen4 `.gturbo` 2.0 from ISTA's GGUF, fresh or over a 1.x
/// install (`docs/QWEN4_ISTA_MIGRATION.md`, Phases 3 and 6).
///
/// Everything is built in `<model>.partial`, the partial folder every model
/// install uses, under the same install lock:
///
/// 1. the small files, cloned from a 1.x install when they match their pins,
///    else fetched from the pinned unsloth revision;
/// 2. both GGUF headers, fetched by range; split 1's must hash to its pin;
/// 3. `model_weights.bin`, `token_embd.bin` and `ngram.bin`, each written
///    start to end from staged source ranges in jobs of at most
///    `windowBytes`, hashed as written and checked against its pin, then
///    renamed into place;
/// 4. `resident_index.json`;
/// 5. ISTA's i-quant experts (`Qwen4IQExpertInstall`), hard-linked from a
///    1.x install that has them, else fetched;
/// 6. the manifest and its receipt;
/// 7. one `renamex_np(RENAME_SWAP)` of the partial folder with the model
///    folder (a plain rename when there is none), then the old folder, now
///    at the partial path, is deleted.
///
/// Until step 7 the installed model is untouched and stays usable; the app
/// reads the install as part-downloaded because the partial folder exists.
/// Each job is fsynced and recorded in `.ista-install.json` inside the
/// partial folder, so a stopped install resumes at the job it stopped in,
/// rehashing what that file already holds. Run again after a stop at any
/// point, it finishes: see `run`.
public enum Qwen4ISTAInstall {
    static let checkpointFile = ".ista-install.json"
    static let checkpointSchema = "TurboFieldfare.Qwen4ISTAInstallCheckpoint.v1"
    static let copyBytes = 1 << 20
    static let smallFileCap: UInt64 = 64 << 20
    public static let defaultWindowBytes: UInt64 = 64 << 20

    public struct Result: Sendable, Equatable {
        /// The finished model folder, or nil when `onlyOutputs` named a subset.
        public let directory: String?
        /// Weight files written by this run, by name.
        public let outputsWritten: [String]
        /// Whether a 1.x install was replaced.
        public let upgraded: Bool
        public let bytesDownloaded: UInt64
    }

    /// What a model folder holds.
    public enum InstalledState: Equatable, Sendable {
        case absent
        /// A 1.x manifest: an install this upgrades.
        case version1
        /// A 2.0 manifest, bound to its receipt, with the i-quant experts.
        case version2
        /// Anything else: a folder this install replaces.
        case unrecognized
    }

    public static func installedState(modelDirectory: String) -> InstalledState {
        let manifestPath = (modelDirectory as NSString).appendingPathComponent(Qwen4FormatV2.manifestFile)
        guard (try? Posix.entryKind(modelDirectory)) == .directory else { return .absent }
        guard let data = try? readSmall(manifestPath),
              let major = try? Qwen4FormatDetection.versionMajor(manifestData: data) else { return .unrecognized }
        if major == Qwen4FormatV1.versionMajor { return .version1 }
        guard major == Qwen4FormatV2.versionMajor, (try? Qwen4ManifestCodecV2.decode(data)) != nil,
              receiptBinds(manifest: data, in: modelDirectory),
              Qwen4IQExpertInstall.isInstalled(modelDirectory: modelDirectory) else { return .unrecognized }
        return .version2
    }

    /// What an installed 2.0 manifest says it was built from.
    public struct InstalledSource: Sendable, Equatable {
        public let modelID: String
        public let revision: String
        /// `sha256:` and split 1's header hash.
        public let sourceSnapshotHash: String
    }

    /// Decodes and validates the folder's 2.0 manifest.
    public static func installedSource(modelDirectory: String) throws -> InstalledSource {
        let path = (modelDirectory as NSString).appendingPathComponent(Qwen4FormatV2.manifestFile)
        let manifest: Qwen4ManifestV2
        do { manifest = try Qwen4ManifestCodecV2.decode(try readSmall(path)) }
        catch let error as RepackError { throw error }
        catch { throw RepackError.installStateCorrupt(path: path, detail: "\(error)") }
        return InstalledSource(modelID: manifest.modelID, revision: manifest.sourceRevision,
                               sourceSnapshotHash: manifest.sourceSnapshotHash)
    }

    /// Bytes still to be written, plus the scratch a run needs beside them:
    /// what the disk check asks for, before its reserve.
    public static func requiredBytes(modelDirectory: String, source: Qwen4ISTASource = .pinned,
                                     iqSource: Qwen4IQExpertSource = .ista,
                                     onlyOutputs: [String]? = nil,
                                     windowBytes: UInt64 = defaultWindowBytes) throws -> UInt64 {
        let paths = try RemoteInstallPaths(outputDirectory: modelDirectory)
        if installedState(modelDirectory: paths.finalDirectory) == .version2 { return 0 }
        let staging = try stagingIsOurs(paths.partialDirectory) ? paths.partialDirectory : nil
        var bytes: UInt64 = 0
        for output in source.outputs where onlyOutputs?.contains(output.path) ?? true {
            if let staging, finished(output, in: staging) { continue }
            bytes += output.size
        }
        bytes += source.smallFileBytes + source.splits[0].dataOffset + 2 * windowBytes
        if onlyOutputs != nil { return bytes }
        // A 1.x install's experts are hard-linked, which takes no room; the
        // expert install still checks for its staging.
        if !Qwen4IQExpertInstall.isInstalled(modelDirectory: paths.finalDirectory) {
            let stagedIQ = staging.map { Qwen4IQExpertInstall.remainingBytes(modelDirectory: $0, source: iqSource) }
            bytes += stagedIQ ?? iqSource.totalFileBytes
        }
        return bytes + Qwen4IQExpertInstall.stagingBytes(source: iqSource)
    }

    /// See the type's comment for the steps.
    ///
    /// Rerun after a stop: a 2.0 model folder is finished, and any partial
    /// folder beside it is the old install, deleted. A partial folder holding
    /// a complete 2.0 install (manifest bound to receipt) is swapped in. One
    /// holding `.ista-install.json` resumes. Any other partial folder (a
    /// stopped 1.x repack) is discarded with its checkpoint.
    ///
    /// The disk check comes before anything is written: when the volume is
    /// short, nothing changes and `RepackError.diskSpaceInsufficient` says by
    /// how much.
    ///
    /// `onlyOutputs` limits the run to some weight files (a check against
    /// the real source without fetching all of it): those are written into
    /// the partial folder with `resident_index.json`, and nothing is swapped.
    public static func run(
        modelDirectory: String,
        source: Qwen4ISTASource = .pinned,
        iqSource: Qwen4IQExpertSource = .ista,
        onlyOutputs: [String]? = nil,
        token: String? = nil,
        downloadSession: RemoteDownloadSession = RemoteDownloadSession(),
        baseURL: URL = URL(string: "https://huggingface.co")!,
        retryPolicy: RemoteRetryPolicy = RemoteRetryPolicy(),
        concurrentRequests: Int = 16,
        windowBytes: UInt64 = defaultWindowBytes,
        reserveBytes: UInt64 = 1 << 30,
        audit: RepackAudit = RepackAudit(),
        progress: @escaping @Sendable (ModelInstallProgress) -> Void = { _ in }
    ) async throws -> Result {
        try await install(modelDirectory: modelDirectory, source: source, iqSource: iqSource,
                          onlyOutputs: onlyOutputs, token: token, downloadSession: downloadSession,
                          baseURL: baseURL, retryPolicy: retryPolicy, concurrentRequests: concurrentRequests,
                          windowBytes: windowBytes, reserveBytes: reserveBytes, audit: audit, progress: progress)
    }

    /// Called at each named point of a run; a test throws from it to stop
    /// the run there, as a crash or a killed app would.
    typealias StopHook = @Sendable (String) throws -> Void

    static func install(
        modelDirectory: String, source: Qwen4ISTASource, iqSource: Qwen4IQExpertSource, onlyOutputs: [String]?,
        token: String?, downloadSession: RemoteDownloadSession, baseURL: URL, retryPolicy: RemoteRetryPolicy,
        concurrentRequests: Int, windowBytes: UInt64, reserveBytes: UInt64, audit: RepackAudit,
        progress: @escaping @Sendable (ModelInstallProgress) -> Void, stop: StopHook = { _ in }
    ) async throws -> Result {
        let lock = try InstallLock.acquire(outputDirectory: modelDirectory)
        defer { withExtendedLifetime(lock) {} }
        let paths = lock.paths
        let final = paths.finalDirectory, staging = paths.partialDirectory
        let state = installedState(modelDirectory: final)

        if state == .version2 {
            try removeIfPresent(staging)
            try removeIfPresent(paths.checkpointFile)
            // An install made before the scratch was cleared left it inside.
            try removeLeftovers(in: final)
            return Result(directory: final, outputsWritten: [], upgraded: false, bytesDownloaded: 0)
        }
        if onlyOutputs == nil, try Posix.entryKind(staging) == .directory,
           installedState(modelDirectory: staging) == .version2 {
            return try promote(paths: paths, replacing: state, written: [], downloaded: 0, stop: stop)
        }
        if try Posix.entryKind(staging) != .absent, !(try stagingIsOurs(staging)) {
            // A stopped 1.x repack, or the old install left by a swap whose
            // cleanup stopped: neither holds anything this install reuses.
            try FileManager.default.removeItem(atPath: staging)
            try removeIfPresent(paths.checkpointFile)
        }

        let outputs = source.outputs.filter { onlyOutputs?.contains($0.path) ?? true }
        guard onlyOutputs == nil || outputs.count == onlyOutputs?.count else {
            throw RepackError.configurationInvalid(detail: "ISTA install: unknown output in \(onlyOutputs ?? [])")
        }
        let need = try requiredBytes(modelDirectory: final, source: source, iqSource: iqSource,
                                     onlyOutputs: onlyOutputs, windowBytes: windowBytes)
        let disk = try DiskSpaceChecker.assess(path: staging, bytes: need, reserveBytes: reserveBytes)
        progress(.checkingDisk(disk))
        guard disk.canInstall else {
            throw RepackError.diskSpaceInsufficient(path: disk.path, required: disk.requiredBytes,
                                                    available: disk.availableBytes)
        }

        try Posix.mkdirP(staging)
        var checkpoint = try loadCheckpoint(staging, source: source, windowBytes: windowBytes)
        try saveCheckpoint(checkpoint, in: staging)

        // 1. Small files.
        progress(.downloadingMetadata)
        let smallRemote = HuggingFaceRemoteSource(
            repoID: source.smallFileRepoID, requestedRevision: source.smallFileRevision, token: token,
            downloadSession: downloadSession, baseURL: baseURL, tempDirectory: staging, retryPolicy: retryPolicy)
        try await installSmallFiles(source: source, remote: smallRemote, staging: staging,
                                    oldModel: state == .version1 ? final : nil, audit: audit)
        try stop("small-files")
        let configPath = tokenizerPath(staging, "config.json")
        let text: Qwen4TextConfigV1
        do { text = try Qwen4TextConfigV1(huggingFaceConfig: try readSmall(configPath)); try text.validate() }
        catch { throw RepackError.configurationInvalid(detail: "ISTA install: config.json: \(error)") }

        // 2. Headers and plan.
        let remote = HuggingFaceRemoteSource(
            repoID: source.repoID, requestedRevision: source.revision, token: token,
            downloadSession: downloadSession, baseURL: baseURL, tempDirectory: staging, retryPolicy: retryPolicy)
        var infos: [String: RemoteFileInfo] = [:]
        for split in source.splits {
            let info = try await remote.resolveFileInfo(filename: split.file, audit: audit)
            guard info.resolvedCommit == source.revision, info.acceptsRanges, info.size == split.size else {
                throw RepackError.remoteProtocolInvalid(
                    detail: "\(split.file): \(info.size) bytes at \(info.resolvedCommit), ranges \(info.acceptsRanges); "
                        + "pinned \(split.size) at \(source.revision)")
            }
            infos[split.file] = info
        }
        let readerStaging = (staging as NSString).appendingPathComponent(readerStagingDirectory)
        defer { try? FileManager.default.removeItem(atPath: readerStaging) }
        let reader = Qwen4RemoteSourceReader(remote: remote.pinned(commit: source.revision), files: infos,
                                             stagingDirectory: readerStaging,
                                             concurrentRequests: concurrentRequests, audit: audit)
        let headers = try await fetchHeaders(source: source, reader: reader)
        let plan = try Qwen4ISTAPlan.make(split1: headers.0, split2: headers.1, text: text, source: source)
        try stop("headers")

        // 3. Weight files.
        let iqTotal = iqSource.totalFileBytes
        let includeIQ = onlyOutputs == nil
        let outputTotal = outputs.reduce(UInt64(0)) { $0 + $1.size }
        // Expert bytes that will not be fetched, a 1.x install's linked
        // experts above all, are left out of the progress total, so the bar
        // runs over what is downloaded (about 24.7 GB on the phone, the size
        // the update announces) instead of jumping at the expert step.
        let iqHeld = includeIQ ? iqBytesHeld(final: final, staging: staging, state: state, source: iqSource) : 0
        let fullTotal = outputTotal + (includeIQ ? iqTotal : 0)
        let total = fullTotal - iqHeld
        var reused = outputs.filter { finished($0, in: staging) }.reduce(UInt64(0)) { $0 + $1.size }
        progress(.planning(downloadBytes: total - reused, outputBytes: total))
        var downloaded: UInt64 = 0
        var written: [String] = []
        let scratch = UnsafeMutableRawBufferPointer.allocate(byteCount: copyBytes, alignment: 16_384)
        defer { scratch.deallocate() }
        for pinned in outputs where !finished(pinned, in: staging) {
            guard let output = plan.outputs.first(where: { $0.path == pinned.path }) else {
                throw RepackError.configurationInvalid(detail: "ISTA install: no plan for \(pinned.path)")
            }
            let jobs = Qwen4ISTAPlan.jobs(for: output, splits: source.splits.map(\.file), windowBytes: windowBytes)
            let base = downloaded, reusedBefore = reused
            let resumed = try await writeOutput(
                output, pinned: pinned, jobs: jobs, reader: reader, staging: staging,
                checkpoint: &checkpoint, scratch: scratch, stop: stop,
                progress: { resumed, fresh in
                    progress(.copyingPayload(reusedBytes: reusedBefore + resumed,
                                             downloadedThisRunBytes: base + fresh, totalBytes: total))
                })
            reused += resumed
            downloaded += pinned.size - resumed
            written.append(pinned.path)
            try stop("output:\(pinned.path)")
        }
        // The reader's scratch is done with: removed here, inside the partial
        // folder, rather than by the `defer`, which runs after the swap and
        // would look for it at the partial path, where the old install is.
        try removeIfPresent(readerStaging)

        // 4. The resident index.
        let indexData: Data
        do { indexData = try Qwen4ResidentIndexCodecV2.encode(plan.residentIndex) }
        catch { throw RepackError.configurationInvalid(detail: "ISTA install: \(error)") }
        try Posix.atomicWrite(indexData, to: (staging as NSString).appendingPathComponent(Qwen4FormatV2.residentIndexFile),
                              durableIn: staging)
        try stop("resident-index")
        guard includeIQ else {
            return Result(directory: nil, outputsWritten: written, upgraded: false, bytesDownloaded: downloaded)
        }

        // 5. The i-quant experts.
        // Not when the partial folder already holds them: a rerun after a
        // stop past this step would link a second set into a partial expert
        // folder that nothing then finishes or removes.
        if state == .version1 || state == .unrecognized,
           !Qwen4IQExpertInstall.isInstalled(modelDirectory: staging),
           Qwen4IQExpertInstall.isInstalled(modelDirectory: final) {
            try linkIQExperts(from: final, into: staging, source: iqSource)
            try stop("iq-linked")
        }
        let outputsDone = reused, outputsFetched = downloaded
        let iq = try await Qwen4IQExpertInstall.run(
            modelDirectory: staging, source: iqSource, token: token, downloadSession: downloadSession,
            baseURL: baseURL, retryPolicy: retryPolicy, concurrentRequests: concurrentRequests, audit: audit,
            progress: { event in
                if case .copyingPayload(let r, let d, _) = event {
                    // r counts the linked experts; credit back what the total
                    // left out. A file that could not be linked after all is
                    // fetched, and the total grows by it.
                    let credited = min(iqHeld, r)
                    progress(.copyingPayload(reusedBytes: outputsDone + r - credited,
                                             downloadedThisRunBytes: outputsFetched + d,
                                             totalBytes: fullTotal - credited))
                } else if case .checkingDisk = event {
                } else {
                    progress(event)
                }
            })
        downloaded += iq.bytesDownloaded
        try stop("iq")

        // 6. Manifest and receipt.
        progress(.finalizing)
        try writeManifest(source: source, plan: plan, text: text, indexData: indexData, staging: staging,
                          finalDirectory: final, stop: stop)
        try stop("manifest")
        return try promote(paths: paths, replacing: state, written: written, downloaded: downloaded, stop: stop)
    }

    /// Discards a stopped install: the partial folder and any checkpoint.
    public static func discardPartial(modelDirectory: String) throws {
        let paths = try RemoteInstallPaths(outputDirectory: modelDirectory)
        try removeIfPresent(paths.partialDirectory)
        try removeIfPresent(paths.checkpointFile)
    }

    // MARK: - Steps

    /// 7. The swap, then the old install's deletion. `.ista-install.json` is
    /// removed first: a partial folder with a bound 2.0 manifest and no
    /// checkpoint is a finished install waiting for this, and a rerun does
    /// just this.
    static func promote(paths: RemoteInstallPaths, replacing state: InstalledState,
                        written: [String], downloaded: UInt64, stop: StopHook) throws -> Result {
        let final = paths.finalDirectory, staging = paths.partialDirectory
        try removeLeftovers(in: staging, expertLock: true)
        try removeIfPresent((staging as NSString).appendingPathComponent(checkpointFile))
        try Posix.fsyncDirectory(staging)
        try stop("checkpoint-removed")
        if try Posix.entryKind(final) == .absent {
            try Posix.rename(from: staging, to: final)
        } else {
            try Posix.renameSwap(staging, final)
        }
        try Posix.fsyncDirectory(paths.parentDirectory)
        try stop("swapped")
        // The old install, if any, is now at the partial path.
        try removeIfPresent(staging)
        try removeIfPresent(paths.checkpointFile)
        try Posix.fsyncDirectory(paths.parentDirectory)
        return Result(directory: final, outputsWritten: written, upgraded: state == .version1,
                      bytesDownloaded: downloaded)
    }

    static func installSmallFiles(source: Qwen4ISTASource, remote: HuggingFaceRemoteSource, staging: String,
                                  oldModel: String?, audit: RepackAudit) async throws {
        try Posix.mkdirP((staging as NSString).appendingPathComponent(Qwen4FormatV2.tokenizerDirectory))
        for file in source.smallFiles {
            try Task.checkCancellation()
            let destination = tokenizerPath(staging, file.path)
            if matches(destination, file) { continue }
            try removeIfPresent(destination)
            if let oldModel {
                let old = tokenizerPath(oldModel, file.path)
                if matches(old, file), copyfile(old, destination, nil, copyfile_flags_t(COPYFILE_CLONE)) == 0,
                   matches(destination, file) {
                    continue
                }
                try removeIfPresent(destination)
            }
            let info = try await remote.resolveFileInfo(filename: file.path, audit: audit)
            guard info.resolvedCommit == source.smallFileRevision else {
                throw RepackError.remoteProtocolInvalid(
                    detail: "\(file.path) resolved to \(info.resolvedCommit), pinned \(source.smallFileRevision)")
            }
            try await remote.pinned(commit: info.resolvedCommit)
                .fetchSmallFile(filename: file.path, info: info, capBytes: smallFileCap, outputPath: destination,
                                audit: audit)
            guard matches(destination, file) else {
                try? FileManager.default.removeItem(atPath: destination)
                throw RepackError.configurationInvalid(
                    detail: "ISTA install: \(file.path) does not match its pinned SHA-256 \(file.sha256)")
            }
        }
    }

    static func fetchHeaders(source: Qwen4ISTASource, reader: Qwen4RemoteSourceReader) async throws
        -> (Qwen4GGUFHeader, Qwen4GGUFHeader) {
        var headers: [Qwen4GGUFHeader] = []
        for (index, split) in source.splits.enumerated() {
            let staged = try await reader.stage([Qwen4SourceRange(shard: split.file, offset: 0,
                                                                  length: split.dataOffset)],
                                                progress: { _ in })
            defer { staged.release() }
            if index == 0 {
                var hasher = Sha256Stream()
                let buffer = UnsafeMutableRawPointer.allocate(byteCount: copyBytes, alignment: 16)
                defer { buffer.deallocate() }
                var offset: UInt64 = 0
                while offset < split.dataOffset {
                    let n = Int(min(UInt64(copyBytes), split.dataOffset - offset))
                    try staged.read(range: 0, offset: offset, count: n, into: buffer)
                    hasher.update(UnsafeRawBufferPointer(start: buffer, count: n))
                    offset += UInt64(n)
                }
                let digest = hasher.finalizeHexString()
                guard digest == source.headerSHA256 else {
                    throw RepackError.configurationInvalid(
                        detail: "ISTA install: \(split.file) header hashed \(digest), pinned \(source.headerSHA256)")
                }
            }
            headers.append(try Qwen4GGUFHeader.parse(
                available: split.dataOffset,
                read: { offset, count, into in try staged.read(range: 0, offset: offset, count: count, into: into) },
                label: split.file))
        }
        return (headers[0], headers[1])
    }

    /// Writes one weight file start to end, resuming at the checkpoint's job
    /// when it names this file. `progress` gets (bytes kept from before this
    /// run, bytes written this run). Returns the bytes kept.
    static func writeOutput(_ output: Qwen4ISTAPlan.Output, pinned: Qwen4ISTASource.PinnedFile,
                            jobs: [Qwen4ISTAPlan.Job], reader: Qwen4RemoteSourceReader, staging: String,
                            checkpoint: inout Checkpoint, scratch: UnsafeMutableRawBufferPointer,
                            stop: StopHook = { _ in },
                            progress: @escaping @Sendable (UInt64, UInt64) -> Void) async throws -> UInt64 {
        let path = (staging as NSString).appendingPathComponent(output.path)
        let partPath = path + ".part"
        var hasher = Sha256Stream()
        var start = 0
        var offset: UInt64 = 0
        let resumable = checkpoint.file == output.path && checkpoint.jobsDone <= jobs.count
            && jobs.prefix(checkpoint.jobsDone).reduce(UInt64(0), { $0 + $1.destinationBytes }) == checkpoint.bytesWritten
            && (try? Posix.entryKind(partPath)) == .regular
        let fd: Int32
        if resumable {
            fd = try Posix.openExistingRW(partPath)
            if try Posix.fileSize(fd: fd, path: partPath) >= checkpoint.bytesWritten {
                try Posix.ftruncate(fd, path: partPath, size: checkpoint.bytesWritten)
                start = checkpoint.jobsDone
                offset = checkpoint.bytesWritten
                var done: UInt64 = 0
                while done < offset {
                    try Task.checkCancellation()
                    let n = Int(min(UInt64(scratch.count), offset - done))
                    try Posix.preadAll(fd: fd, path: partPath, buf: scratch.baseAddress!, count: n, offset: done)
                    hasher.update(UnsafeRawBufferPointer(start: scratch.baseAddress, count: n))
                    done += UInt64(n)
                }
            } else {
                try Posix.ftruncate(fd, path: partPath, size: 0)
            }
        } else {
            try removeIfPresent(partPath)
            fd = try Posix.openCreateRW(partPath)
        }
        var closed = false
        defer { if !closed { close(fd) } }
        let kept = offset
        if start == 0 {
            checkpoint.file = output.path
            checkpoint.jobsDone = 0
            checkpoint.bytesWritten = 0
            try saveCheckpoint(checkpoint, in: staging)
        }
        progress(kept, 0)
        let base = scratch.baseAddress!

        func put(_ n: Int) throws {
            hasher.update(UnsafeRawBufferPointer(start: base, count: n))
            try Posix.pwriteAll(fd: fd, path: partPath, buf: UnsafeRawPointer(base), count: n, offset: offset)
            offset += UInt64(n)
        }

        for index in start..<jobs.count {
            try Task.checkCancellation()
            let job = jobs[index]
            precondition(job.destinationStart == offset)
            let before = offset - kept
            let staged = try await reader.stage(job.ranges, progress: { bytes in
                progress(kept, before + min(bytes, job.destinationBytes))
            })
            defer { staged.release() }
            for step in job.steps {
                switch step {
                case .zero(let length):
                    var done: UInt64 = 0
                    while done < length {
                        let n = Int(min(UInt64(scratch.count), length - done))
                        memset(base, 0, n)
                        try put(n)
                        done += UInt64(n)
                    }
                case .copy(let range, let from, let length):
                    var done: UInt64 = 0
                    while done < length {
                        let n = Int(min(UInt64(scratch.count), length - done))
                        try staged.read(range: range, offset: from + done, count: n, into: base)
                        try put(n)
                        done += UInt64(n)
                    }
                case .narrow(let range, let from, let length, let tensor):
                    var done: UInt64 = 0
                    while done < length {
                        let n = Int(min(UInt64(scratch.count), length - done))
                        try staged.read(range: range, offset: from + done, count: n, into: base)
                        if let bad = narrowF32ToBF16(base, count: n) {
                            throw RepackError.configurationInvalid(
                                detail: "ISTA install: \(tensor) value \((done + UInt64(bad)) / 4) has non-zero low "
                                    + "bits; storing it as BF16 would change it")
                        }
                        try put(n / 2)
                        done += UInt64(n)
                    }
                }
            }
            staged.release()
            guard offset == job.destinationStart + job.destinationBytes else {
                throw RepackError.configurationInvalid(detail: "ISTA install: \(output.path) job \(index) mis-sized")
            }
            try Posix.fsync(fd, path: partPath)
            checkpoint.jobsDone = index + 1
            checkpoint.bytesWritten = offset
            try saveCheckpoint(checkpoint, in: staging)
            progress(kept, offset - kept)
            try stop("job:\(output.path):\(index)")
        }
        let digest = hasher.finalizeHexString()
        guard offset == pinned.size, digest == pinned.sha256 else {
            close(fd)
            closed = true
            try? FileManager.default.removeItem(atPath: partPath)
            checkpoint.file = nil
            checkpoint.jobsDone = 0
            checkpoint.bytesWritten = 0
            try saveCheckpoint(checkpoint, in: staging)
            throw RepackError.configurationInvalid(
                detail: "ISTA install: \(output.path) is \(offset) bytes hashing \(digest); "
                    + "pinned \(pinned.size) bytes, \(pinned.sha256)")
        }
        close(fd)
        closed = true
        try Posix.rename(from: partPath, to: path)
        try Posix.fsyncDirectory(staging)
        checkpoint.file = nil
        checkpoint.jobsDone = 0
        checkpoint.bytesWritten = 0
        try saveCheckpoint(checkpoint, in: staging)
        return kept
    }

    /// Keeps the high half of each little-endian F32 in place, packing
    /// `count` bytes into `count / 2`. Returns the byte index of the first
    /// value whose low half is not zero, and writes nothing useful then.
    static func narrowF32ToBF16(_ buffer: UnsafeMutableRawPointer, count: Int) -> Int? {
        precondition(count % 4 == 0)
        let bytes = buffer.assumingMemoryBound(to: UInt8.self)
        var index = 0
        while index < count {
            if bytes[index] != 0 || bytes[index + 1] != 0 { return index }
            bytes[index / 2] = bytes[index + 2]
            bytes[index / 2 + 1] = bytes[index + 3]
            index += 4
        }
        return nil
    }

    /// I-quant layer-file bytes this install will not fetch: those its
    /// partial folder already holds, plus, for a 1.x install whose experts
    /// are in place, every finished layer file that `linkIQExperts` links.
    static func iqBytesHeld(final: String, staging: String, state: InstalledState,
                            source: Qwen4IQExpertSource) -> UInt64 {
        if Qwen4IQExpertInstall.isInstalled(modelDirectory: staging) { return source.totalFileBytes }
        let partial = try? RemoteInstallPaths(
            outputDirectory: Qwen4IQExpertInstall.finalDirectory(modelDirectory: staging)).partialDirectory
        let linkable = (state == .version1 || state == .unrecognized)
            && Qwen4IQExpertInstall.isInstalled(modelDirectory: final)
        let old = Qwen4IQExpertInstall.finalDirectory(modelDirectory: final)
        var held: UInt64 = 0
        for layer in source.layers {
            let staged = partial.map { Qwen4IQExpertInstall.finished(layer, source: source, in: $0) } ?? false
            let fromOld = linkable && Qwen4IQExpertInstall.finished(layer, source: source, in: old)
            if staged || fromOld { held += source.fileBytes(layer) }
        }
        return held
    }

    /// Hard-links a 1.x install's finished i-quant layer files into the
    /// partial folder's own partial expert folder, where
    /// `Qwen4IQExpertInstall` counts them as done. A file that cannot be
    /// linked is cloned, and failing that left for the install to fetch.
    static func linkIQExperts(from oldModel: String, into staging: String, source: Qwen4IQExpertSource) throws {
        let old = Qwen4IQExpertInstall.finalDirectory(modelDirectory: oldModel)
        let partial = try RemoteInstallPaths(
            outputDirectory: Qwen4IQExpertInstall.finalDirectory(modelDirectory: staging)).partialDirectory
        try Posix.mkdirP(partial)
        for layer in source.layers {
            try Task.checkCancellation()
            if Qwen4IQExpertInstall.finished(layer, source: source, in: partial) { continue }
            let from = (old as NSString).appendingPathComponent(layer.file)
            let to = (partial as NSString).appendingPathComponent(layer.file)
            guard Qwen4IQExpertInstall.finished(layer, source: source, in: old) else { continue }
            try removeIfPresent(to)
            if link(from, to) != 0, copyfile(from, to, nil, copyfile_flags_t(COPYFILE_CLONE_FORCE)) != 0 {
                try? FileManager.default.removeItem(atPath: to)
            }
        }
        try Posix.fsyncDirectory(partial)
    }

    static func writeManifest(source: Qwen4ISTASource, plan: Qwen4ISTAPlan, text: Qwen4TextConfigV1,
                              indexData: Data, staging: String, finalDirectory: String,
                              stop: StopHook = { _ in }) throws {
        var files: [String: GTurboManifestFileV1] = [:]
        for output in source.outputs { files[output.path] = GTurboManifestFileV1(size: output.size, sha256: output.sha256) }
        for file in source.smallFiles {
            files["\(Qwen4FormatV2.tokenizerDirectory)/\(file.path)"] = GTurboManifestFileV1(size: file.size,
                                                                                            sha256: file.sha256)
        }
        files[Qwen4FormatV2.residentIndexFile] = GTurboManifestFileV1(size: UInt64(indexData.count),
                                                                     sha256: sha256(indexData))
        let manifest = Qwen4ManifestV2(
            modelID: source.repoID, sourceRevision: source.revision,
            sourceSnapshotHash: "sha256:" + source.headerSHA256,
            sources: source.splits.map { Qwen4SourceFileV2(file: $0.file, size: $0.size, dataOffset: $0.dataOffset) },
            smallFileSource: Qwen4SmallFileSourceV2(repoID: source.smallFileRepoID, revision: source.smallFileRevision),
            text: text, embedding: plan.embedding, ngram: plan.ngram, files: files)
        let data: Data
        do {
            data = try Qwen4ManifestCodecV2.encode(manifest)
            try Qwen4ManifestCodecV2.crossValidate(manifest: manifest, residentIndex: plan.residentIndex)
        } catch { throw RepackError.configurationInvalid(detail: "ISTA install: \(error)") }
        let receipt = try VerifiedInstallReceiptWriter.encode(
            outputDir: finalDirectory, manifestSha256: sha256(data), manifestSize: UInt64(data.count),
            sourceRepoID: source.repoID, sourceRevision: source.revision,
            files: files.map { .init(relativePath: $0.key, size: $0.value.size, sha256: $0.value.sha256) })
        // Receipt first, bound to the manifest written after it: until the
        // manifest is in place the folder holds no 2.0 install.
        try Posix.atomicWrite(receipt, to: (staging as NSString).appendingPathComponent(Qwen4FormatV2.receiptFile),
                              durableIn: staging)
        try stop("receipt")
        try Posix.atomicWrite(data, to: (staging as NSString).appendingPathComponent(Qwen4FormatV2.manifestFile),
                              durableIn: staging)
    }

    // MARK: - State

    struct Checkpoint: Codable, Equatable {
        var schema: String
        var repoID: String
        var revision: String
        var windowBytes: UInt64
        /// The weight file being written, if any.
        var file: String?
        var jobsDone: Int
        var bytesWritten: UInt64
    }

    /// The range reader's scratch folder, inside the partial folder while
    /// the weight files are written.
    static let readerStagingDirectory = ".ista-staging"

    /// Scratch a finished folder must not carry: the reader's staging and any
    /// weight file's `.part`. A stop can leave either behind in a partial
    /// folder that is otherwise complete, and an install made before the
    /// reader's staging was cleared left it in the model folder.
    ///
    /// `expertLock` also removes the expert install's lock file, which that
    /// install leaves beside its folder, and, once the experts are in place,
    /// its partial folder and checkpoint. Only in the partial folder, under
    /// this install's lock, where no expert install can be running.
    static func removeLeftovers(in directory: String, expertLock: Bool = false) throws {
        try removeIfPresent((directory as NSString).appendingPathComponent(readerStagingDirectory))
        for output in [Qwen4FormatV2.residentWeightsFile, Qwen4FormatV2.embeddingFile, Qwen4FormatV2.ngramFile] {
            try removeIfPresent((directory as NSString).appendingPathComponent(output + ".part"))
        }
        if expertLock {
            let experts = try RemoteInstallPaths(
                outputDirectory: Qwen4IQExpertInstall.finalDirectory(modelDirectory: directory))
            try removeIfPresent(experts.lockFile)
            // Once the experts are in place, their install's partial folder
            // and checkpoint are scratch too.
            if Qwen4IQExpertInstall.isInstalled(modelDirectory: directory) {
                try removeIfPresent(experts.partialDirectory)
                try removeIfPresent(experts.checkpointFile)
            }
        }
    }

    static func stagingIsOurs(_ staging: String) throws -> Bool {
        try Posix.entryKind((staging as NSString).appendingPathComponent(checkpointFile)) == .regular
    }

    static func loadCheckpoint(_ staging: String, source: Qwen4ISTASource, windowBytes: UInt64) throws -> Checkpoint {
        let fresh = Checkpoint(schema: checkpointSchema, repoID: source.repoID, revision: source.revision,
                               windowBytes: windowBytes, file: nil, jobsDone: 0, bytesWritten: 0)
        let path = (staging as NSString).appendingPathComponent(checkpointFile)
        guard try Posix.entryKind(path) == .regular,
              let saved = try? JSONDecoder().decode(Checkpoint.self, from: readSmall(path)),
              saved.schema == checkpointSchema, saved.repoID == source.repoID, saved.revision == source.revision,
              saved.windowBytes == windowBytes else { return fresh }
        return saved
    }

    static func saveCheckpoint(_ checkpoint: Checkpoint, in staging: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try Posix.atomicWrite(try encoder.encode(checkpoint),
                              to: (staging as NSString).appendingPathComponent(checkpointFile), durableIn: staging)
    }

    /// A weight file is finished once renamed into place at its pinned size:
    /// it was hashed and fsynced before the rename.
    static func finished(_ file: Qwen4ISTASource.PinnedFile, in directory: String) -> Bool {
        let path = (directory as NSString).appendingPathComponent(file.path)
        guard let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? NSNumber else {
            return false
        }
        return size.uint64Value == file.size
    }

    static func matches(_ path: String, _ file: Qwen4ISTASource.PinnedFile) -> Bool {
        guard (try? Posix.entryKind(path)) == .regular,
              let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? NSNumber,
              size.uint64Value == file.size,
              let digest = try? Sha256Stream.hashFile(path: path, noFollow: true) else { return false }
        return digest == file.sha256
    }

    static func receiptBinds(manifest: Data, in directory: String) -> Bool {
        let path = (directory as NSString).appendingPathComponent(Qwen4FormatV2.receiptFile)
        guard let data = try? readSmall(path),
              let receipt = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let bound = receipt["manifestSha256"] as? String else { return false }
        return bound.lowercased() == sha256(manifest)
    }

    static func tokenizerPath(_ directory: String, _ name: String) -> String {
        ((directory as NSString).appendingPathComponent(Qwen4FormatV2.tokenizerDirectory) as NSString)
            .appendingPathComponent(name)
    }

    static func removeIfPresent(_ path: String) throws {
        if try Posix.entryKind(path) != .absent { try FileManager.default.removeItem(atPath: path) }
    }

    static func readSmall(_ path: String) throws -> Data {
        let size = try FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber
        guard let size, size.intValue <= 16 << 20 else {
            throw RepackError.installStateCorrupt(path: path, detail: "missing or over 16 MiB")
        }
        return try Data(contentsOf: URL(fileURLWithPath: path))
    }

    static func sha256(_ data: Data) -> String {
        var stream = Sha256Stream()
        data.withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }
}
