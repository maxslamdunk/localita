import Darwin
import Foundation
import TurboFieldfareFormat

/// Options shared by the local and the remote Qwen4 repack.
public struct Qwen4RepackOptions: Sendable {
    public let outputDir: String
    /// Recorded as `manifest.modelID`: the repository the weights came from.
    public let modelID: String
    public let sourceRevision: String?
    /// Source bytes one job stages. On the phone this is the temporary disk
    /// a job needs beside the output (plus coalescing slack).
    public let windowBytes: Int
    /// Scratch for one copy tile; the only payload buffer the repack holds.
    public let tileBytes: Int
    public let minFreeReserveBytes: UInt64
    public let overwrite: Bool
    public let resume: Bool

    public init(outputDir: String, modelID: String, sourceRevision: String? = nil,
                windowBytes: Int = RemoteChunkPolicy.defaultBytes,
                tileBytes: Int = WriterCore.tileBytes,
                minFreeReserveBytes: UInt64 = 1 * 1024 * 1024 * 1024,
                overwrite: Bool = false, resume: Bool = false) {
        self.outputDir = outputDir
        self.modelID = modelID
        self.sourceRevision = sourceRevision
        self.windowBytes = windowBytes
        self.tileBytes = tileBytes
        self.minFreeReserveBytes = minFreeReserveBytes
        self.overwrite = overwrite
        self.resume = resume
    }
}

public struct Qwen4RepackResult: Sendable {
    public let outputDir: String
    public let outputBytes: UInt64
    public let sourceBytes: UInt64
    public let jobsRun: Int
    public let jobsReused: Int
    public let fileCount: Int
}

/// What a Qwen4 repack has finished, saved after every job so an
/// interrupted install resumes at the next job.
struct Qwen4InstallCheckpoint: Codable, Equatable {
    var schema = "TurboFieldfare.Qwen4InstallCheckpoint.v1"
    let modelID: String
    let sourceIndexSHA256: String
    let planFingerprint: String
    /// Output path → jobs of that file already written and fsynced.
    var completedJobs: [String: Int] = [:]
    /// Output path → size and SHA-256 of a finished file.
    var completedFiles: [String: GTurboManifestFileV1] = [:]

    static func load(path: String) throws -> Qwen4InstallCheckpoint {
        let data = try Posix.readBoundedData(path, maximumBytes: 4 * 1024 * 1024)
        do { return try JSONDecoder().decode(Qwen4InstallCheckpoint.self, from: data) }
        catch { throw RepackError.installStateCorrupt(path: path, detail: "\(error)") }
    }

    func write(path: String, directory: String) throws {
        let data: Data
        do { data = try JSONEncoder().encode(self) }
        catch { throw RepackError.installStateCorrupt(path: path, detail: "\(error)") }
        try Posix.atomicWrite(data, to: path, durableIn: directory)
    }
}

/// Copies tokenizer files into `tokenizer/`. Returns false when an optional
/// file is absent from the source.
typealias Qwen4TokenizerFetch = (_ name: String, _ destination: String, _ required: Bool) async throws -> Bool

/// Runs a Qwen4 plan into a `.partial` directory, then promotes it.
///
/// Memory: one `tileBytes` scratch and a 16 KB zero buffer; nothing else of
/// the payload is ever in the heap. Disk: the output plus one staged job
/// window (remote only). Each output file is written in one sequential pass,
/// files one after another (`model_weights.bin`, `layer_00` … `layer_NN`,
/// `ngram.bin`), and hashed as it is written.
final class Qwen4RepackEngine {
    private let plan: Qwen4InstallPlan
    private let snapshot: Qwen4SourceSnapshot
    private let reader: Qwen4SourceReader
    private let options: Qwen4RepackOptions
    private let audit: RepackAudit
    private let fetchTokenizer: Qwen4TokenizerFetch

    init(plan: Qwen4InstallPlan, snapshot: Qwen4SourceSnapshot, reader: Qwen4SourceReader,
         options: Qwen4RepackOptions, audit: RepackAudit,
         fetchTokenizer: @escaping Qwen4TokenizerFetch) {
        self.plan = plan
        self.snapshot = snapshot
        self.reader = reader
        self.options = options
        self.audit = audit
        self.fetchTokenizer = fetchTokenizer
    }

    static func validate(_ options: Qwen4RepackOptions) throws {
        guard options.tileBytes >= 4096, options.tileBytes <= BoundedScratch.defaultLimitBytes else {
            throw RepackError.configurationInvalid(detail: "bad qwen4 tile bytes \(options.tileBytes)")
        }
        guard options.windowBytes >= 4096, options.windowBytes <= RemoteChunkPolicy.maxBytes else {
            throw RepackError.configurationInvalid(detail: "bad qwen4 window bytes \(options.windowBytes)")
        }
        guard !options.modelID.isEmpty else {
            throw RepackError.configurationInvalid(detail: "qwen4 model ID is empty")
        }
    }

    /// Checks the directory state before any metadata is fetched: an
    /// existing output needs `overwrite`, a saved partial needs `resume`.
    static func preflight(paths: RemoteInstallPaths, options: Qwen4RepackOptions) throws {
        if try Posix.entryKind(paths.finalDirectory) == .directory, !options.overwrite {
            throw RepackError.configurationInvalid(detail: "output directory already exists: \(paths.finalDirectory)")
        }
        let hasPartial = try Posix.entryKind(paths.partialDirectory) == .directory
        let hasCheckpoint = try Posix.entryKind(paths.checkpointFile) == .regular
        guard hasPartial == hasCheckpoint else {
            throw RepackError.installStateCorrupt(path: paths.partialDirectory,
                                                  detail: "partial directory and checkpoint must exist together")
        }
        if options.resume {
            guard hasPartial else { throw RepackError.installStateMissing(path: paths.checkpointFile) }
        } else if hasPartial {
            throw RepackError.installStateIncompatible(detail: "saved download exists; resume or discard it")
        }
    }

    func run(paths: RemoteInstallPaths,
             progress: @escaping @Sendable (ModelInstallProgress) -> Void,
             cleanupBeforePromotion: [String] = []) async throws -> Qwen4RepackResult {
        let indexSHA = snapshot.metadata.indexSha256Hex
        var checkpoint: Qwen4InstallCheckpoint
        if options.resume {
            checkpoint = try Qwen4InstallCheckpoint.load(path: paths.checkpointFile)
            guard checkpoint.modelID == options.modelID,
                  checkpoint.sourceIndexSHA256 == indexSHA,
                  checkpoint.planFingerprint == plan.fingerprint else {
                throw RepackError.installStateIncompatible(detail: "saved download source or copy plan changed")
            }
        } else {
            checkpoint = Qwen4InstallCheckpoint(modelID: options.modelID, sourceIndexSHA256: indexSHA,
                                                planFingerprint: plan.fingerprint)
        }
        progress(.planning(downloadBytes: plan.totalSourceBytes, outputBytes: plan.totalOutputBytes))

        var reusedSource: UInt64 = 0
        var reusedOutput: UInt64 = 0
        var reusedJobs = 0
        for output in plan.outputs {
            let done = checkpoint.completedFiles[output.relativePath] != nil
                ? output.jobs.count : min(checkpoint.completedJobs[output.relativePath] ?? 0, output.jobs.count)
            for job in plan.jobs[output.jobs].prefix(done) {
                reusedSource += job.sourceBytes
                reusedOutput += job.destinationBytes
            }
            reusedJobs += done
        }
        let remaining = plan.totalOutputBytes - reusedOutput
        let disk = try DiskSpaceChecker.requireAvailable(
            path: paths.parentDirectory,
            bytes: remaining + 2 * UInt64(options.windowBytes),
            reserveBytes: options.minFreeReserveBytes)
        progress(.checkingDisk(disk))

        try Posix.mkdirP((paths.partialDirectory as NSString)
            .appendingPathComponent(Qwen4FormatV1.packedExpertsDirectory))
        try checkpoint.write(path: paths.checkpointFile, directory: paths.parentDirectory)

        let scratch = UnsafeMutableRawBufferPointer.allocate(byteCount: options.tileBytes, alignment: 16_384)
        defer { scratch.deallocate() }
        let zeros = UnsafeMutableRawBufferPointer.allocate(byteCount: 16_384, alignment: 16_384)
        defer { zeros.deallocate() }
        zeros.initializeMemory(as: UInt8.self, repeating: 0)
        audit.largestScratchBytes = max(audit.largestScratchBytes, scratch.count + zeros.count)

        var fetchedThisRun: UInt64 = 0
        var jobsRun = 0
        let total = plan.totalSourceBytes
        for output in plan.outputs {
            let path = (paths.partialDirectory as NSString).appendingPathComponent(output.relativePath)
            if let finished = checkpoint.completedFiles[output.relativePath] {
                let fd = try Posix.openReadNoFollow(path)
                defer { close(fd) }
                guard try Posix.fileSize(fd: fd, path: path) == output.size, finished.size == output.size else {
                    throw RepackError.installStateCorrupt(path: path, detail: "finished file changed size")
                }
                audit.outputFiles.append(.init(relativePath: output.relativePath,
                                               size: finished.size, sha256: finished.sha256))
                continue
            }
            let fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o644)
            if fd < 0 { throw RepackError.fileOpenFailed(path: path, errno: errno) }
            defer { close(fd) }
            let jobs = Array(plan.jobs[output.jobs])
            let done = min(checkpoint.completedJobs[output.relativePath] ?? 0, jobs.count)
            let resumeOffset = done < jobs.count ? jobs[done].destinationStart : output.size
            // Drop whatever an interrupted job left past the last fsynced job.
            try Posix.ftruncate(fd, path: path, size: resumeOffset)
            var hasher = Sha256Stream()
            if resumeOffset > 0 {
                progress(.hashingOutput(output.relativePath))
                try rehashPrefix(fd: fd, path: path, bytes: resumeOffset, into: &hasher, scratch: scratch)
            }
            for (position, job) in jobs.enumerated().dropFirst(done) {
                try Task.checkCancellation()
                let reused = reusedSource
                let base = fetchedThisRun
                progress(.copyingPayload(reusedBytes: reused, downloadedThisRunBytes: base, totalBytes: total))
                let staged = try await reader.stage(job.ranges) { bytes in
                    progress(.copyingPayload(reusedBytes: reused, downloadedThisRunBytes: base + bytes,
                                             totalBytes: total))
                }
                defer { staged.release() }
                try execute(job, staged: staged, fd: fd, path: path, hasher: &hasher,
                            scratch: scratch, zeros: UnsafeRawBufferPointer(zeros))
                staged.release()
                try Posix.fsync(fd, path: path)
                fetchedThisRun += job.sourceBytes
                jobsRun += 1
                checkpoint.completedJobs[output.relativePath] = position + 1
                try checkpoint.write(path: paths.checkpointFile, directory: paths.parentDirectory)
            }
            guard try Posix.fileSize(fd: fd, path: path) == output.size else {
                throw RepackError.configurationInvalid(detail: "\(output.relativePath) has the wrong size")
            }
            let entry = GTurboManifestFileV1(size: output.size, sha256: hasher.finalizeHexString())
            checkpoint.completedFiles[output.relativePath] = entry
            try checkpoint.write(path: paths.checkpointFile, directory: paths.parentDirectory)
            audit.outputFiles.append(.init(relativePath: output.relativePath, size: entry.size, sha256: entry.sha256))
        }
        progress(.copyingPayload(reusedBytes: reusedSource, downloadedThisRunBytes: fetchedThisRun, totalBytes: total))

        for path in cleanupBeforePromotion {
            try? FileManager.default.removeItem(atPath: path)
        }
        try await writeMetadata(partialDir: paths.partialDirectory, progress: progress)
        progress(.finalizing)
        try Task.checkCancellation()
        if try Posix.entryKind(paths.finalDirectory) == .directory {
            try Posix.renameSwap(paths.partialDirectory, paths.finalDirectory)
            try Posix.fsyncDirectory(paths.parentDirectory)
            try? FileManager.default.removeItem(atPath: paths.partialDirectory)
        } else {
            try Posix.rename(from: paths.partialDirectory, to: paths.finalDirectory)
            try Posix.fsyncDirectory(paths.parentDirectory)
        }
        try? FileManager.default.removeItem(atPath: paths.checkpointFile)
        audit.wholeFileHeapBuffers = false
        return Qwen4RepackResult(outputDir: paths.finalDirectory, outputBytes: plan.totalOutputBytes,
                                 sourceBytes: plan.totalSourceBytes, jobsRun: jobsRun,
                                 jobsReused: reusedJobs, fileCount: audit.outputFiles.count + 2)
    }

    private func rehashPrefix(fd: Int32, path: String, bytes: UInt64, into hasher: inout Sha256Stream,
                              scratch: UnsafeMutableRawBufferPointer) throws {
        var offset: UInt64 = 0
        while offset < bytes {
            try Task.checkCancellation()
            let count = Int(min(UInt64(scratch.count), bytes - offset))
            try Posix.preadAll(fd: fd, path: path, buf: scratch.baseAddress!, count: count, offset: offset)
            hasher.update(UnsafeRawBufferPointer(start: scratch.baseAddress, count: count))
            offset += UInt64(count)
        }
    }

    private func execute(_ job: Qwen4Job, staged: Qwen4StagedRanges, fd: Int32, path: String,
                         hasher: inout Sha256Stream, scratch: UnsafeMutableRawBufferPointer,
                         zeros: UnsafeRawBufferPointer) throws {
        var destination = job.destinationStart
        func emit(_ pointer: UnsafeRawPointer, _ count: Int) throws {
            try Posix.pwriteAll(fd: fd, path: path, buf: pointer, count: count, offset: destination)
            hasher.update(UnsafeRawBufferPointer(start: pointer, count: count))
            audit.recordWrite(bytes: count)
            destination += UInt64(count)
        }
        let buffer = scratch.baseAddress!
        for step in job.steps {
            try Task.checkCancellation()
            switch step {
            case let .copy(range, offset, length):
                var done: UInt64 = 0
                while done < length {
                    let count = Int(min(UInt64(scratch.count), length - done))
                    try staged.read(range: range, offset: offset + done, count: count, into: buffer)
                    audit.recordRead(bytes: count)
                    audit.recordTile(bytes: count)
                    try emit(buffer, count)
                    done += UInt64(count)
                }
            case let .zero(length):
                var done: UInt64 = 0
                while done < length {
                    let count = Int(min(UInt64(zeros.count), length - done))
                    try emit(zeros.baseAddress!, count)
                    done += UInt64(count)
                }
            case let .interleave(rows, parts):
                // Half the scratch holds the parts' rows, half the records.
                let record = parts.reduce(UInt64(0)) { $0 + $1.bytesPerRow }
                let rowsPerTile = UInt64(scratch.count / 2) / record
                guard rowsPerTile > 0 else {
                    throw RepackError.scratchExceeded(requested: Int(record) * 2, limit: scratch.count)
                }
                let output = buffer.advanced(by: scratch.count / 2)
                var row: UInt64 = 0
                while row < rows {
                    let count = min(rowsPerTile, rows - row)
                    var section = 0
                    var sections: [Int] = []
                    for part in parts {
                        sections.append(section)
                        let bytes = Int(count * part.bytesPerRow)
                        try staged.read(range: part.range, offset: part.offset + row * part.bytesPerRow,
                                        count: bytes, into: buffer.advanced(by: section))
                        audit.recordRead(bytes: bytes)
                        section += bytes
                    }
                    var out = 0
                    for r in 0..<Int(count) {
                        for (index, part) in parts.enumerated() {
                            let width = Int(part.bytesPerRow)
                            memcpy(output.advanced(by: out), buffer.advanced(by: sections[index] + r * width), width)
                            out += width
                        }
                    }
                    audit.recordTile(bytes: out)
                    try emit(output, out)
                    row += count
                }
            }
        }
        guard destination == job.destinationStart + job.destinationBytes else {
            throw RepackError.configurationInvalid(detail: "qwen4 job \(job.id) wrote the wrong byte count")
        }
    }

    private func writeMetadata(partialDir: String,
                               progress: @escaping @Sendable (ModelInstallProgress) -> Void) async throws {
        func record(_ relativePath: String) throws {
            let path = (partialDir as NSString).appendingPathComponent(relativePath)
            progress(.hashingOutput(relativePath))
            let fd = try Posix.openReadNoFollow(path)
            let size = try Posix.fileSize(fd: fd, path: path)
            close(fd)
            let sha = try WriterCore.hashEntireFile(path: path, size: size, audit: audit,
                                                    cancellationCheck: Task.checkCancellation)
            audit.outputFiles.removeAll { $0.relativePath == relativePath }
            audit.outputFiles.append(.init(relativePath: relativePath, size: size, sha256: sha))
        }
        func writeSmall(_ relativePath: String, _ data: Data) throws {
            let path = (partialDir as NSString).appendingPathComponent(relativePath)
            try Posix.mkdirP((path as NSString).deletingLastPathComponent)
            try data.write(to: URL(fileURLWithPath: path), options: [.atomic])
            audit.recordWrite(bytes: data.count)
        }
        func formatError(_ error: Error) -> RepackError { .configurationInvalid(detail: "\(error)") }

        let tokenizerDir = (partialDir as NSString).appendingPathComponent(Qwen4FormatV1.tokenizerDirectory)
        try Posix.mkdirP(tokenizerDir)
        let tokenizerFiles = Qwen4FormatV1.requiredTokenizerFiles.map { ($0, true) }
            + Qwen4FormatV1.optionalTokenizerFiles.map { ($0, false) }
        for (name, required) in tokenizerFiles {
            try Task.checkCancellation()
            let destination = (tokenizerDir as NSString).appendingPathComponent(name)
            if try Posix.entryKind(destination) == .regular {
                try FileManager.default.removeItem(atPath: destination)
            }
            if try await fetchTokenizer(name, destination, required) {
                try record("\(Qwen4FormatV1.tokenizerDirectory)/\(name)")
            }
        }

        do {
            try writeSmall(Qwen4FormatV1.residentIndexFile, try Qwen4ResidentIndexCodec.encode(plan.residentIndex))
            let layout = try Qwen4ExpertBlobV1.layout(numLayers: plan.experts.numLayers,
                                                      expertsPerLayer: plan.experts.expertsPerLayer,
                                                      parts: plan.expertParts)
            try writeSmall(Qwen4FormatV1.layoutFile, try GTurboPackedExpertsLayoutCodec.encode(layout))
        } catch let error as RepackError { throw error } catch { throw formatError(error) }
        try record(Qwen4FormatV1.residentIndexFile)
        try record(Qwen4FormatV1.layoutFile)

        progress(.finalizing)
        let files = Dictionary(audit.outputFiles.map {
            ($0.relativePath, GTurboManifestFileV1(size: $0.size, sha256: $0.sha256))
        }, uniquingKeysWith: { _, last in last })
        let manifest = Qwen4ManifestV1(
            modelID: options.modelID, sourceRevision: options.sourceRevision,
            sourceSnapshotHash: "sha256:" + snapshot.metadata.indexSha256Hex,
            text: plan.text, quantization: plan.quantization, experts: plan.experts,
            ngram: plan.ngram, files: files)
        let manifestData: Data
        do { manifestData = try Qwen4ManifestCodec.encode(manifest) } catch { throw formatError(error) }
        try writeSmall(Qwen4FormatV1.manifestFile, manifestData)
        let manifestSHA = try Sha256Stream.hashFile(
            path: (partialDir as NSString).appendingPathComponent(Qwen4FormatV1.manifestFile))
        let receipt = try VerifiedInstallReceiptWriter.encode(
            outputDir: options.outputDir, manifestSha256: manifestSHA,
            manifestSize: UInt64(manifestData.count), sourceRepoID: options.modelID,
            sourceRevision: options.sourceRevision, files: audit.outputFiles)
        try writeSmall(VerifiedInstallReceiptWriter.fileName, receipt)
    }
}
