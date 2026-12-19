import Foundation
import Synchronization
import Testing
@testable import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// The 2.0 installer against a fake Hugging Face: a fresh install, the
/// upgrade of a 1.x install, a stop at every step of it, and the disk check.
@Suite(.serialized) struct Qwen4ISTAInstallTests {
    struct Stop: Error {}

    init() {
        resetFakeHF()
        FakeHFURLProtocol.files = Qwen4ISTAFixture().remoteFiles()
    }

    static func root() throws -> String {
        let root = NSTemporaryDirectory() + "qwen4-ista-install-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        return try Posix.physicalPath(root)
    }

    static func run(_ model: String, _ source: Qwen4ISTASource = Qwen4ISTAFixture().source(),
                    only: [String]? = nil, reserve: UInt64 = 0,
                    progress: @escaping @Sendable (ModelInstallProgress) -> Void = { _ in },
                    stop: @escaping Qwen4ISTAInstall.StopHook = { _ in }) async throws -> Qwen4ISTAInstall.Result {
        try await Qwen4ISTAInstall.install(
            modelDirectory: model, source: source, iqSource: Qwen4IQExpertInstallTests.source(), onlyOutputs: only,
            token: nil, downloadSession: fakeHFSession(), baseURL: URL(string: "https://hf.test")!,
            retryPolicy: RemoteRetryPolicy(attempts: 0, baseDelayNs: 0), concurrentRequests: 3, windowBytes: 4096,
            reserveBytes: reserve, audit: RepackAudit(), progress: progress, stop: stop)
    }

    /// A repacked 1.x install of the synthetic checkpoint, with the i-quant
    /// experts, as the phone holds today.
    static func version1Install(in root: String) async throws -> String {
        let source = root + "/source", model = root + "/qwen4.gturbo"
        try FileManager.default.createDirectory(atPath: source, withIntermediateDirectories: true)
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)
        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: Qwen4RepackOptions(
            outputDir: model, modelID: "test/qwen4-tiny", tileBytes: 4096, minFreeReserveBytes: 0))
        _ = try await Qwen4IQExpertInstall.run(
            modelDirectory: model, source: Qwen4IQExpertInstallTests.source(), downloadSession: fakeHFSession(),
            baseURL: URL(string: "https://hf.test")!, retryPolicy: RemoteRetryPolicy(attempts: 0, baseDelayNs: 0),
            concurrentRequests: 3)
        try FileManager.default.removeItem(atPath: source)
        #expect(Qwen4ISTAInstall.installedState(modelDirectory: model) == .version1)
        return model
    }

    /// Every regular file under `directory` with its SHA-256.
    static func snapshot(_ directory: String) throws -> [String: String] {
        var out: [String: String] = [:]
        let enumerator = FileManager.default.enumerator(atPath: directory)
        while let path = enumerator?.nextObject() as? String {
            let full = directory + "/" + path
            guard try Posix.entryKind(full) == .regular else { continue }
            out[path] = Qwen4ISTAFixture.sha256(try Data(contentsOf: URL(fileURLWithPath: full)))
        }
        return out
    }

    static func inode(_ path: String) throws -> UInt64 {
        (try FileManager.default.attributesOfItem(atPath: path)[.systemFileNumber] as! NSNumber).uint64Value
    }

    /// The finished 2.0 folder, checked file by file.
    static func expectVersion2(_ model: String, fixture: Qwen4ISTAFixture = Qwen4ISTAFixture()) throws {
        #expect(Qwen4ISTAInstall.installedState(modelDirectory: model) == .version2)
        for (name, data) in fixture.expectedOutputs() {
            #expect(try Data(contentsOf: URL(fileURLWithPath: model + "/" + name)) == data, "\(name)")
        }
        for (name, data) in Qwen4ISTAFixture.smallFiles {
            #expect(try Data(contentsOf: URL(fileURLWithPath: model + "/tokenizer/" + name)) == data, "\(name)")
        }
        let manifest = try Qwen4ManifestCodecV2.decode(Data(contentsOf: URL(fileURLWithPath: model + "/manifest.json")))
        let index = try Qwen4ResidentIndexCodecV2.decode(
            Data(contentsOf: URL(fileURLWithPath: model + "/resident_index.json")))
        try Qwen4ManifestCodecV2.crossValidate(manifest: manifest, residentIndex: index)
        #expect(manifest.ngram.heads.map(\.rows) == [101, 103])
        #expect(manifest.ngram.heads.map(\.rowOffset) == [0, 101])
        #expect(manifest.ngram.layer == 1)
        #expect(manifest.embedding.rows == 16 && manifest.embedding.dim == 64)
        let router = try #require(index.tensor(named: "blk.0.ffn_gate_inp.weight"))
        #expect(router.type == .bf16 && router.sourceType == .f32 && router.shape == [4, 64] && router.size == 512)
        #expect(index.tensor(named: "blk.0.ssm_a")?.type == .f32)
        #expect(index.tensor(named: "blk.1.attn_v.weight")?.type == .iq4_XS)
        #expect(index.tensor(named: "output.weight")?.type == .q6_K)
        #expect(index.tensors.count == 11)
        #expect(!index.tensors.contains { $0.name.contains("_exps") || $0.name.hasPrefix("blk.2.")
                                          || $0.name.hasPrefix("nextn.") || $0.name == "token_embd.weight" })
        #expect(Qwen4IQExpertInstall.isInstalled(modelDirectory: model))
        #expect(!FileManager.default.fileExists(atPath: model + ".partial"))
        #expect(!FileManager.default.fileExists(atPath: model + ".resume.json"))
        // Nothing the 1.x layout had is left.
        #expect(!FileManager.default.fileExists(atPath: model + "/packed_experts"))
        #expect(!FileManager.default.fileExists(atPath: model + "/" + Qwen4ISTAInstall.checkpointFile))
        try expectNoLeftovers(model)
    }

    /// What a finished folder holds, and nothing else: no reader staging, no
    /// `.part`, no partial or checkpoint of the expert install, no hidden
    /// scratch anywhere under it.
    static func expectNoLeftovers(_ model: String) throws {
        let top = Set(try FileManager.default.contentsOfDirectory(atPath: model))
        #expect(top == ["manifest.json", "verified-install.json", "resident_index.json", "model_weights.bin",
                        "token_embd.bin", "ngram.bin", "tokenizer", "packed_experts_iq"], "\(top.sorted())")
        #expect(!top.contains(Qwen4ISTAInstall.readerStagingDirectory))
        let enumerator = FileManager.default.enumerator(atPath: model)
        while let path = enumerator?.nextObject() as? String {
            let name = (path as NSString).lastPathComponent
            #expect(!name.hasPrefix(".") && !name.hasSuffix(".part") && !name.hasSuffix(".partial")
                    && !name.hasSuffix(".resume.json") && !name.hasSuffix(".lock"), "left over: \(path)")
        }
        #expect(!FileManager.default.fileExists(atPath: model + "/packed_experts_iq.partial"))
        #expect(!FileManager.default.fileExists(atPath: model + "/packed_experts_iq.resume.json"))
    }

    // MARK: - Plan

    @Test func headerParsesTensorsAndSkipsMetadata() throws {
        let fixture = Qwen4ISTAFixture()
        let (file, dataOffset, offsets) = Qwen4ISTAFixture.gguf(fixture.split1Tensors())
        let header = try file.withUnsafeBytes { raw in
            try Qwen4GGUFHeader.parse(available: UInt64(dataOffset), read: { offset, count, into in
                into.copyMemory(from: raw.baseAddress! + Int(offset), byteCount: count)
            }, label: "test")
        }
        #expect(header.version == 3 && header.alignment == 32 && header.dataOffset == UInt64(dataOffset))
        #expect(header.tensors.map(\.name) == fixture.split1Tensors().map(\.name))
        let router = try #require(header.tensor(named: "blk.0.ffn_gate_inp.weight"))
        #expect(router.dims == [64, 4] && router.typeID == 0)
        #expect(Int(router.relativeOffset) + dataOffset == offsets[router.name])
        // Too few bytes, or not a GGUF.
        #expect(throws: RepackError.self) {
            _ = try file.withUnsafeBytes { raw in
                try Qwen4GGUFHeader.parse(available: 100, read: { offset, count, into in
                    into.copyMemory(from: raw.baseAddress! + Int(offset), byteCount: count)
                }, label: "test")
            }
        }
        var bad = file
        bad[0] = UInt8(ascii: "X")
        #expect(throws: RepackError.self) {
            _ = try bad.withUnsafeBytes { raw in
                try Qwen4GGUFHeader.parse(available: UInt64(dataOffset), read: { offset, count, into in
                    into.copyMemory(from: raw.baseAddress! + Int(offset), byteCount: count)
                }, label: "test")
            }
        }
    }

    @Test func shippedNgramTablesArePrimesRoundedUpTo512Rows() {
        let rows = Qwen4ISTAPlan.ngramHeadRows(vocabSizeBase: 10_000_000, heads: 16)
        #expect(rows.first == 10_000_019 && rows.last == 10_000_339)
        let tableRows: UInt64 = rows.reduce(0, +)
        #expect(tableRows == 160_003_086)
        let multiple = Qwen4ISTAPlan.ngramTensorRowMultiple
        let rounded: UInt64 = (tableRows + multiple - 1) / multiple * multiple
        #expect(rounded == 160_003_584)
    }

    @Test func narrowingKeepsTheHighHalfAndRefusesLowBits() {
        var bytes: [UInt8] = [0, 0, 0x80, 0x3f, 0, 0, 0x00, 0xc0]
        let clean = bytes.withUnsafeMutableBytes { Qwen4ISTAInstall.narrowF32ToBF16($0.baseAddress!, count: 8) }
        #expect(clean == nil)
        #expect(Array(bytes.prefix(4)) == [0x80, 0x3f, 0x00, 0xc0])
        var dirty: [UInt8] = [0, 0, 0x80, 0x3f, 0, 1, 0x00, 0xc0]
        let bad = dirty.withUnsafeMutableBytes { Qwen4ISTAInstall.narrowF32ToBF16($0.baseAddress!, count: 8) }
        #expect(bad == 4)
    }

    @Test func jobsStayInsideTheWindowAndCoverTheFile() throws {
        let output = Qwen4ISTAPlan.Output(path: "x", size: 0, segments: [
            .zero(10), .copy(split: 0, offset: 64, length: 5000), .zero(3),
            .narrow(split: 1, offset: 0, length: 6000, tensor: "t"),
        ])
        let jobs = Qwen4ISTAPlan.jobs(for: output, splits: ["a", "b"], windowBytes: 4096)
        #expect(jobs.allSatisfy { $0.sourceBytes <= 4096 })
        #expect(jobs.reduce(0) { $0 + $1.sourceBytes } == 11_000)
        #expect(jobs.reduce(0) { $0 + $1.destinationBytes } == 10 + 5000 + 3 + 3000)
        var start: UInt64 = 0
        for job in jobs {
            #expect(job.destinationStart == start)
            start += job.destinationBytes
            for range in job.ranges where range.shard == "b" { #expect(range.length % 4 == 0) }
        }
    }

    // MARK: - Fresh install

    @Test func freshInstallWritesVersion2() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = root + "/qwen4.gturbo"
        let events = Mutex<[ModelInstallProgress]>([])
        let result = try await Self.run(model, progress: { event in events.withLock { $0.append(event) } })
        #expect(result.directory == model && !result.upgraded)
        #expect(result.outputsWritten == ["model_weights.bin", "token_embd.bin", "ngram.bin"])
        try Self.expectVersion2(model)
        // Progress ends at its total, and the total counts the experts.
        let last = events.withLock { list in
            list.last { event in if case .copyingPayload = event { true } else { false } }
        }
        if case .copyingPayload(let reused, let downloaded, let total)? = last {
            let source = Qwen4ISTAFixture().source()
            #expect(reused + downloaded == total)
            #expect(total == source.outputBytes + Qwen4IQExpertInstallTests.source().totalFileBytes)
        } else {
            Issue.record("no payload progress")
        }

        // Again: nothing to do.
        FakeHFURLProtocol.requestCounts = [:]
        let again = try await Self.run(model)
        #expect(again.outputsWritten.isEmpty && again.bytesDownloaded == 0)
        #expect(FakeHFURLProtocol.requestCounts.isEmpty)
        #expect(try Qwen4ISTAInstall.requiredBytes(modelDirectory: model, source: Qwen4ISTAFixture().source(),
                                                   iqSource: Qwen4IQExpertInstallTests.source()) == 0)
        // The affine-expert removal leaves a 2.0 folder alone.
        #expect(try Qwen4AffineExpertRemoval.run(modelDirectory: model) == false)
    }

    @Test func lowBitsInANarrowedTensorFailLoudly() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        var fixture = Qwen4ISTAFixture()
        fixture.lowBitsInRouter = true
        FakeHFURLProtocol.files = fixture.remoteFiles()
        let model = root + "/qwen4.gturbo"
        do {
            _ = try await Self.run(model, fixture.source())
            Issue.record("installed despite low bits")
        } catch let error as RepackError {
            #expect("\(error)".contains("blk.0.ffn_gate_inp.weight value 77"))
        }
        #expect(!FileManager.default.fileExists(atPath: model))
        #expect(!FileManager.default.fileExists(atPath: model + ".partial/model_weights.bin"))
    }

    @Test func aFileThatHashesWrongIsNotKept() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = root + "/qwen4.gturbo"
        let source = Qwen4ISTAFixture().source(outputHash: ["ngram.bin": String(repeating: "e", count: 64)])
        await #expect(throws: RepackError.self) { _ = try await Self.run(model, source) }
        #expect(!FileManager.default.fileExists(atPath: model))
        #expect(FileManager.default.fileExists(atPath: model + ".partial/token_embd.bin"))
        #expect(!FileManager.default.fileExists(atPath: model + ".partial/ngram.bin"))
        #expect(!FileManager.default.fileExists(atPath: model + ".partial/ngram.bin.part"))
        // With the right pin, the run keeps what it had and finishes.
        let result = try await Self.run(model)
        #expect(result.outputsWritten == ["ngram.bin"])
        try Self.expectVersion2(model)
    }

    @Test func aChangedHeaderIsRefused() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let fixture = Qwen4ISTAFixture()
        let pinned = fixture.source()
        let source = Qwen4ISTASource(
            repoID: pinned.repoID, revision: pinned.revision, splits: pinned.splits,
            headerSHA256: String(repeating: "0", count: 64), smallFileRepoID: pinned.smallFileRepoID,
            smallFileRevision: pinned.smallFileRevision, smallFiles: pinned.smallFiles, outputs: pinned.outputs)
        do {
            _ = try await Self.run(root + "/qwen4.gturbo", source)
            Issue.record("installed with a different header")
        } catch let error as RepackError {
            #expect("\(error)".contains("header hashed"))
        }
    }

    @Test func aSubsetIsWrittenAndNotSwapped() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = root + "/qwen4.gturbo"
        let result = try await Self.run(model, only: ["model_weights.bin", "token_embd.bin"])
        #expect(result.directory == nil && result.outputsWritten == ["model_weights.bin", "token_embd.bin"])
        #expect(!FileManager.default.fileExists(atPath: model))
        let expected = Qwen4ISTAFixture().expectedOutputs()
        #expect(try Data(contentsOf: URL(fileURLWithPath: model + ".partial/model_weights.bin"))
                == expected["model_weights.bin"])
        #expect(FileManager.default.fileExists(atPath: model + ".partial/resident_index.json"))
        #expect(!FileManager.default.fileExists(atPath: model + ".partial/ngram.bin"))
        #expect(FakeHFURLProtocol.requestedRanges[Qwen4ISTAFixture.split2]?.count == 1)  // the header only
    }

    // MARK: - Upgrade

    @Test func upgradeReplacesVersion1AndDeletesTheOldFiles() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = try await Self.version1Install(in: root)
        let layer = model + "/packed_experts_iq/layer_00.bin"
        let expertInode = try Self.inode(layer)
        FakeHFURLProtocol.requestCounts = [:]
        FakeHFURLProtocol.requestedRanges = [:]

        let events = Mutex<[ModelInstallProgress]>([])
        let result = try await Self.run(model, progress: { event in events.withLock { $0.append(event) } })

        #expect(result.upgraded && result.directory == model)
        // The progress total is what the update downloads: the linked experts
        // are not in it, and it neither moves nor jumps at the expert step.
        let payload = events.withLock { list in
            list.compactMap { event -> (UInt64, UInt64, UInt64)? in
                if case .copyingPayload(let r, let d, let t) = event { return (r, d, t) } else { return nil }
            }
        }
        let outputBytes = Qwen4ISTAFixture().source().outputBytes
        #expect(!payload.isEmpty)
        #expect(payload.allSatisfy { $0.2 == outputBytes })
        #expect(payload.allSatisfy { $0.0 + $0.1 <= $0.2 })
        if let last = payload.last { #expect(last.0 + last.1 == outputBytes) }
        try Self.expectVersion2(model)
        // The experts were linked, not fetched again, and are the same file.
        #expect(FakeHFURLProtocol.requestedRanges[Qwen4IQExpertInstallTests.file] == nil)
        #expect(try Self.inode(layer) == expertInode)
        // The tokenizer files the 1.x install already had were not fetched.
        #expect(FakeHFURLProtocol.requestCounts["GET:tokenizer.json"] == nil)
        #expect(FakeHFURLProtocol.requestCounts["GET:generation_config.json"] == 1)
    }

    @Test func aStopAtEveryStepLeavesTheOldModelOrTheNewOne() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let template = try await Self.version1Install(in: root + "/template")
        let before = try Self.snapshot(template)

        // The points one run passes, in order.
        let points = Mutex<[String]>([])
        let probe = root + "/probe/qwen4.gturbo"
        try FileManager.default.createDirectory(atPath: root + "/probe", withIntermediateDirectories: true)
        try FileManager.default.copyItem(atPath: template, toPath: probe)
        FakeHFURLProtocol.requestedRanges = [:]
        _ = try await Self.run(probe, stop: { point in points.withLock { $0.append(point) } })
        let all = points.withLock { $0 }
        let fullRunRequests = (FakeHFURLProtocol.requestedRanges[Qwen4ISTAFixture.split2] ?? []).count
        #expect(all.first == "small-files" && all.last == "swapped")
        #expect(all.contains("job:ngram.bin:1") && all.contains("receipt") && all.contains("checkpoint-removed"))
        #expect(all.contains("iq-linked"))

        for (number, point) in all.enumerated() {
            let directory = root + "/stop-\(number)"
            try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
            let model = directory + "/qwen4.gturbo"
            try FileManager.default.copyItem(atPath: template, toPath: model)
            await #expect(throws: Stop.self, "\(point)") {
                _ = try await Self.run(model, stop: { if $0 == point { throw Stop() } })
            }
            if point == "swapped" {
                // The new model is in place; the old one waits at the
                // partial path for the rerun to delete it.
                #expect(Qwen4ISTAInstall.installedState(modelDirectory: model) == .version2)
            } else {
                // The old model is untouched, byte for byte.
                #expect(try Self.snapshot(model) == before, "\(point)")
                #expect(FileManager.default.fileExists(atPath: model + ".partial"), "\(point)")
            }

            FakeHFURLProtocol.requestedRanges = [:]
            let result = try await Self.run(model)
            #expect(result.directory == model, "\(point)")
            try Self.expectVersion2(model)
            // A stop inside the n-gram file resumes there: the rerun fetches
            // the header and only the jobs not yet recorded.
            if point.hasPrefix("job:ngram.bin:") || point == "output:ngram.bin" || point == "resident-index" {
                let fetched = (FakeHFURLProtocol.requestedRanges[Qwen4ISTAFixture.split2] ?? []).count
                let ngramJobs = all.filter { $0.hasPrefix("job:ngram.bin:") }.count
                let jobsDone = point.hasPrefix("job:") ? Int(point.split(separator: ":").last!)! + 1 : ngramJobs
                #expect(ngramJobs > 2 && fetched == fullRunRequests - jobsDone, "\(point): \(fetched) requests")
            }
            try FileManager.default.removeItem(atPath: directory)
        }
    }

    @Test func aFinishedInstallLeavesNoStagingBehind() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = root + "/qwen4.gturbo"
        _ = try await Self.run(model)
        try Self.expectNoLeftovers(model)
        #expect(!FileManager.default.fileExists(atPath: model + "/" + Qwen4ISTAInstall.readerStagingDirectory))

        // A folder installed before the fix carries the reader's staging,
        // empty; a rerun clears it without fetching anything.
        try FileManager.default.createDirectory(
            atPath: model + "/" + Qwen4ISTAInstall.readerStagingDirectory, withIntermediateDirectories: true)
        FakeHFURLProtocol.requestCounts = [:]
        let again = try await Self.run(model)
        #expect(again.outputsWritten.isEmpty && FakeHFURLProtocol.requestCounts.isEmpty)
        try Self.expectVersion2(model)
    }

    @Test func aFinishedPartialFolderWithScratchIsCleanedBeforeTheSwap() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = try await Self.version1Install(in: root)
        let before = try Self.snapshot(model)
        // Stopped after the manifest, then scratch a crash could leave beside
        // it: the reader's staging with a staged range, and a stray `.part`.
        await #expect(throws: Stop.self) {
            _ = try await Self.run(model, stop: { if $0 == "manifest" { throw Stop() } })
        }
        #expect(try Self.snapshot(model) == before)
        let staging = model + ".partial/" + Qwen4ISTAInstall.readerStagingDirectory
        try FileManager.default.createDirectory(atPath: staging, withIntermediateDirectories: true)
        try Data([1, 2, 3]).write(to: URL(fileURLWithPath: staging + "/range-0"))
        try Data([4]).write(to: URL(fileURLWithPath: model + ".partial/ngram.bin.part"))
        FakeHFURLProtocol.requestCounts = [:]
        let result = try await Self.run(model)
        #expect(result.upgraded && FakeHFURLProtocol.requestCounts.isEmpty)
        try Self.expectVersion2(model)
    }

    /// A stop while the old install is being deleted, after the swap: the
    /// old folder at the partial path is half gone, and holds no checkpoint.
    /// The next run sees the new model in place and finishes the deletion.
    @Test func aStopWhileDeletingTheOldFilesIsFinishedByTheNextRun() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = try await Self.version1Install(in: root)
        let experts = try Self.snapshot(model + "/packed_experts_iq").filter { $0.key.hasSuffix(".bin") }
        #expect(!experts.isEmpty)
        await #expect(throws: Stop.self) {
            _ = try await Self.run(model, stop: { if $0 == "swapped" { throw Stop() } })
        }
        let old = model + ".partial"
        #expect(Qwen4ISTAInstall.installedState(modelDirectory: old) == .version1)
        // Part of the deletion happened: the manifest and the resident file
        // are gone, the n-gram tables and the experts are not.
        try FileManager.default.removeItem(atPath: old + "/manifest.json")
        try FileManager.default.removeItem(atPath: old + "/model_weights.bin")
        #expect(FileManager.default.fileExists(atPath: old + "/ngram.bin"))
        #expect(Qwen4ISTAInstall.installedState(modelDirectory: model) == .version2)

        FakeHFURLProtocol.requestCounts = [:]
        let result = try await Self.run(model)
        #expect(result.directory == model && result.outputsWritten.isEmpty)
        #expect(FakeHFURLProtocol.requestCounts.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: old))
        try Self.expectVersion2(model)
        // The experts the new folder links survived the old folder's deletion.
        #expect(try Self.snapshot(model + "/packed_experts_iq").filter { $0.key.hasSuffix(".bin") } == experts)
    }

    @Test func shortDiskChangesNothing() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = try await Self.version1Install(in: root)
        let before = try Self.snapshot(model)
        FakeHFURLProtocol.requestCounts = [:]
        do {
            _ = try await Self.run(model, reserve: 1 << 60)
            Issue.record("installed without the room")
        } catch RepackError.diskSpaceInsufficient(_, let required, let available) {
            #expect(required > available)
        }
        #expect(try Self.snapshot(model) == before)
        #expect(!FileManager.default.fileExists(atPath: model + ".partial"))
        #expect(FakeHFURLProtocol.requestCounts.isEmpty)
    }

    @Test func requiredBytesCountWhatIsLeft() async throws {
        let root = try Self.root()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let model = try await Self.version1Install(in: root)
        let source = Qwen4ISTAFixture().source(), iq = Qwen4IQExpertInstallTests.source()
        let full = try Qwen4ISTAInstall.requiredBytes(modelDirectory: model, source: source, iqSource: iq,
                                                      windowBytes: 4096)
        // The 1.x experts are linked, so only the weight files and scratch.
        #expect(full == source.outputBytes + source.smallFileBytes + source.splits[0].dataOffset + 8192
                + Qwen4IQExpertInstall.stagingBytes(source: iq))
        await #expect(throws: Stop.self) {
            _ = try await Self.run(model, stop: { if $0 == "output:token_embd.bin" { throw Stop() } })
        }
        let left = try Qwen4ISTAInstall.requiredBytes(modelDirectory: model, source: source, iqSource: iq,
                                                      windowBytes: 4096)
        #expect(full - left == source.output("model_weights.bin")!.size + source.output("token_embd.bin")!.size)
        try Qwen4ISTAInstall.discardPartial(modelDirectory: model)
        #expect(!FileManager.default.fileExists(atPath: model + ".partial"))
        #expect(Qwen4ISTAInstall.installedState(modelDirectory: model) == .version1)
    }

    @Test func pinnedSourceIsConsistent() {
        let ista = Qwen4ISTASource.pinned
        #expect(ista.splits.map(\.size) == [15_537_914_144, 21_760_487_616])
        #expect(ista.outputs.map(\.path) == ["model_weights.bin", "token_embd.bin", "ngram.bin"])
        #expect(ista.outputs.map(\.size) == [1_873_690_624, 1_017_118_720, 21_760_487_424])
        #expect(ista.outputs.allSatisfy { $0.sha256.count == 64 && $0.sha256.allSatisfy(\.isHexDigit) })
        #expect(ista.smallFiles.map(\.path) == Qwen4FormatV2Names.tokenizerFiles)
        #expect(ista.revision == Qwen4IQExpertTable.revision && ista.repoID == Qwen4IQExpertTable.repoID)
    }
}
