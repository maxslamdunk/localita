import CryptoKit
import Foundation
import Testing
@testable import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

private func qwen4TempDirectory(_ label: String) -> String {
    let path = (NSTemporaryDirectory() as NSString)
        .appendingPathComponent("qwen4-repack-\(label)-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
    return path
}

private func readFile(_ directory: String, _ relativePath: String) throws -> Data {
    try Data(contentsOf: URL(fileURLWithPath: (directory as NSString).appendingPathComponent(relativePath)))
}

private func sha256(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func options(_ output: String, window: Int = RemoteChunkPolicy.defaultBytes,
                     resume: Bool = false, overwrite: Bool = false) -> Qwen4RepackOptions {
    Qwen4RepackOptions(outputDir: output, modelID: "test/qwen4-tiny", windowBytes: window,
                       tileBytes: 4096, minFreeReserveBytes: 0, overwrite: overwrite, resume: resume)
}

private func payloadDigests(_ output: String) throws -> [String: String] {
    let manifest = try Qwen4ManifestCodec.decode(readFile(output, "manifest.json"))
    return manifest.files.mapValues(\.sha256)
}

/// Throws on the `failAt`-th stage call, as a lost connection would.
private final class InterruptingReader: Qwen4SourceReader {
    struct Interrupted: Error {}
    let inner: Qwen4SourceReader
    let failAt: Int
    var calls = 0

    init(_ inner: Qwen4SourceReader, failAt: Int) {
        self.inner = inner
        self.failAt = failAt
    }

    func stage(_ ranges: [Qwen4SourceRange],
               progress: @escaping @Sendable (UInt64) -> Void) async throws -> Qwen4StagedRanges {
        calls += 1
        if calls == failAt { throw Interrupted() }
        return try await inner.stage(ranges, progress: progress)
    }
}

@Suite(.serialized)
struct Qwen4RepackTests {
    /// Checks every output byte against the source tensors.
    private func verifyOutput(_ output: String, _ checkpoint: Qwen4SyntheticCheckpoint) throws {
        let manifestData = try readFile(output, "manifest.json")
        #expect(try Qwen4FormatDetection.detect(manifestData: manifestData) == .qwen4)
        #expect(throws: (any Error).self) { try GTurboManifestCodec.decode(manifestData) }
        let manifest = try Qwen4ManifestCodec.decode(manifestData)
        let index = try Qwen4ResidentIndexCodec.decode(readFile(output, "resident_index.json"))
        let layout = try GTurboPackedExpertsLayoutCodec.decode(readFile(output, "packed_experts/layout.json"))
        try Qwen4ManifestCodec.crossValidate(manifest: manifest, layout: layout, residentIndex: index)

        // Every file listed, with its real size and SHA-256.
        for (path, entry) in manifest.files {
            let data = try readFile(output, path)
            #expect(UInt64(data.count) == entry.size, "\(path) size")
            #expect(sha256(data) == entry.sha256, "\(path) sha256")
        }
        #expect(manifest.files["tokenizer/chat_template.jinja"] != nil)
        #expect(try readFile(output, "tokenizer/tokenizer.json") == Qwen4SyntheticCheckpoint.tokenizerJSON)
        #expect(manifest.text.numLayers == checkpoint.numLayers)
        #expect(manifest.text.generationEosTokenIDs == [62, 60])
        #expect(manifest.text.eosTokenID == 60)
        #expect(manifest.text.ropeTheta == 10_000_000)
        #expect(manifest.sourceSnapshotHash?.hasPrefix("sha256:") == true)
        #expect(FileManager.default.fileExists(atPath: output + "/verified-install.json"))

        // model_weights.bin: each tensor byte for byte, 16 KB aligned, zero gaps.
        let weights = try readFile(output, "model_weights.bin")
        #expect(UInt64(weights.count) == index.size)
        #expect(index.size % 16_384 == 0)
        let routed = Qwen4InstallPlan.routedMarker, ngram = Qwen4InstallPlan.ngramMarker
        let expectedResident = checkpoint.tensors.filter {
            !$0.name.contains(routed) && !$0.name.contains(ngram)
                && !checkpoint.excludedNames.contains($0.name)
        }
        #expect(Set(index.tensors.map(\.name)) == Set(expectedResident.map(\.name)))
        var covered = [Bool](repeating: false, count: weights.count)
        for entry in index.tensors {
            let source = checkpoint.tensor(entry.name)
            #expect(entry.offset % 16_384 == 0)
            #expect(entry.dtype == source.dtype && entry.shape == source.shape)
            let start = Int(entry.offset)
            #expect(weights[start..<(start + Int(entry.size))] == source.data, "\(entry.name)")
            for byte in start..<(start + Int(entry.size)) { covered[byte] = true }
        }
        for (position, isCovered) in covered.enumerated() where !isCovered {
            #expect(weights[position] == 0, "gap byte \(position) of model_weights.bin")
            if weights[position] != 0 { break }
        }
        // Quantization metadata: 8-bit groups carry it, plain BF16 tensors do not.
        let mixDown = try #require(index.tensor(named:
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"))
        #expect(mixDown.bits == 8 && mixDown.groupSize == 64)
        #expect(index.tensor(named: "model.layers.0.attn_hyper_connection.input_mix_weight_down.scales")?.bits == 8)
        #expect(index.tensor(named: "model.layers.0.attn_hyper_connection.hc_norm.weight")?.bits == nil)
        #expect(index.tensor(named: "model.layers.0.mlp.gate.weight")?.dtype == "BF16")
        // The merged hyper-connection tensor keeps all 260 rows; rows 256...259 are the inject.
        #expect(mixDown.shape == [260, 128])
        let rowBytes = 128 * 4
        let injectStart = Int(mixDown.offset) + 256 * rowBytes
        let sourceMixDown = checkpoint.tensor(mixDown.name).data
        #expect(weights[injectStart..<(injectStart + 4 * rowBytes)]
            == sourceMixDown[(256 * rowBytes)..<(260 * rowBytes)])
        #expect(index.tensor(named: "model.hyper_connection_mixer.input_mix_weight_down.weight")?.shape == [256, 128])
        #expect(index.tensor(named: "mtp.layers.0.input_layernorm.weight") == nil)

        // Routed experts: blob parts at e * stride + part.offset, padding zero.
        let parts = try manifest.experts.parts()
        let stride = Int(manifest.experts.expertStride)
        #expect(stride == 16_384)
        let down = try #require(parts.first { $0.projection == "down_proj" && $0.component == "weight" })
        #expect(down.bits == 5 && down.shape == [128, 10])  // 64 inputs at 5 bits: 40 B rows
        for layer in 0..<checkpoint.numLayers {
            let file = try readFile(output, "packed_experts/layer_\(String(format: "%02d", layer)).bin")
            #expect(file.count == stride * checkpoint.experts)
            for expert in 0..<checkpoint.experts {
                let base = expert * stride
                var end = 0
                for part in parts {
                    let source = checkpoint.tensor(
                        "model.layers.\(layer).mlp.switch_mlp.\(part.projection).\(part.component)").data
                    let size = Int(part.size)
                    let start = base + Int(part.offset)
                    #expect(file[start..<(start + size)] == source[(expert * size)..<((expert + 1) * size)],
                            "layer \(layer) expert \(expert) \(part.layoutKey)")
                    end = Int(part.offset) + size
                }
                #expect(file[(base + end)..<(base + stride)].allSatisfy { $0 == 0 })
            }
            // One 5-bit down row, decoded by the spec's bitstream rule, matches the source row.
            let expert = 2, row = 77
            let sourceDown = checkpoint.tensor("model.layers.\(layer).mlp.switch_mlp.down_proj.weight").data
            let sourceRow = (expert * 128 + row) * 40
            let installedRow = expert * stride + Int(down.offset) + row * 40
            func fiveBit(_ data: Data, _ rowStart: Int, _ j: Int) -> UInt8 {
                let group = rowStart + (j / 8) * 5
                var word: UInt64 = 0
                for b in 0..<5 { word |= UInt64(data[data.startIndex + group + b]) << UInt64(8 * b) }
                return UInt8((word >> UInt64(5 * (j % 8))) & 31)
            }
            for j in 0..<64 {
                #expect(fiveBit(file, installedRow, j) == fiveBit(sourceDown, sourceRow, j))
            }
        }

        // ngram.bin: one 72 B record per row, weights | scales | biases.
        let table = try readFile(output, "ngram.bin")
        #expect(manifest.ngram.recordBytes == 72)
        #expect(UInt64(table.count) == manifest.ngram.fileSize)
        var ngramCovered = [Bool](repeating: false, count: table.count)
        for (head, rows) in checkpoint.ngramRows.enumerated() {
            #expect(manifest.ngram.heads[head].rows == rows)
            #expect(manifest.ngram.heads[head].fileOffset % 16_384 == 0)
            let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding.\(head)"
            let w = checkpoint.tensor(prefix + ".weight").data
            let s = checkpoint.tensor(prefix + ".scales").data
            let b = checkpoint.tensor(prefix + ".biases").data
            for row in 0..<Int(rows) {
                let start = Int(try #require(manifest.ngram.recordOffset(head: head, row: UInt64(row))))
                let expected = w[(row * 64)..<((row + 1) * 64)] + s[(row * 4)..<((row + 1) * 4)]
                    + b[(row * 4)..<((row + 1) * 4)]
                #expect(table[start..<(start + 72)] == expected, "head \(head) row \(row)")
                for byte in start..<(start + 72) { ngramCovered[byte] = true }
            }
        }
        #expect(zip(table, ngramCovered).allSatisfy { $1 || $0 == 0 })
    }

    @Test func localRepackPlacesEveryByte() async throws {
        let source = qwen4TempDirectory("source")
        let root = qwen4TempDirectory("out")
        defer { try? FileManager.default.removeItem(atPath: source); try? FileManager.default.removeItem(atPath: root) }
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)
        let output = root + "/qwen4.gturbo"

        let result = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(output))

        #expect(result.jobsReused == 0 && result.jobsRun > 0)
        try verifyOutput(output, checkpoint)
        #expect(!FileManager.default.fileExists(atPath: output + ".partial"))
        #expect(!FileManager.default.fileExists(atPath: output + ".resume.json"))
        // A second run without overwrite refuses; with it, the result is identical.
        await #expect(throws: RepackError.self) {
            _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(output))
        }
        let first = try payloadDigests(output)
        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(output, overwrite: true))
        #expect(try payloadDigests(output) == first)
    }

    @Test func smallWindowSplitsJobsButWritesTheSameBytes() async throws {
        let source = qwen4TempDirectory("source")
        let root = qwen4TempDirectory("out")
        defer { try? FileManager.default.removeItem(atPath: source); try? FileManager.default.removeItem(atPath: root) }
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)

        let snapshot = try Qwen4SourceSnapshot.loadLocal(directory: source)
        let plan = try Qwen4InstallPlan.make(snapshot: snapshot, windowBytes: 4096)
        #expect(plan.jobs.allSatisfy { $0.sourceBytes <= 4096 || $0.ranges.count == 9 })
        #expect(plan.outputs.first { $0.relativePath == "model_weights.bin" }!.jobs.count > 10)
        #expect(plan.outputs.first { $0.relativePath == "ngram.bin" }!.jobs.count > 4)
        #expect(snapshot.excludedTensorNames.sorted() == checkpoint.excludedNames.sorted())
        #expect(!snapshot.shards.contains(Qwen4SyntheticCheckpoint.visionShard))

        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(root + "/a"))
        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(root + "/b", window: 4096))
        try verifyOutput(root + "/b", checkpoint)
        let a = try payloadDigests(root + "/a"), b = try payloadDigests(root + "/b")
        #expect(a.filter { $0.key != "verified-install.json" } == b.filter { $0.key != "verified-install.json" })
    }

    @Test func interruptedRepackResumesAndTruncatesAPartialJob() async throws {
        let source = qwen4TempDirectory("source")
        let root = qwen4TempDirectory("out")
        defer { try? FileManager.default.removeItem(atPath: source); try? FileManager.default.removeItem(atPath: root) }
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)
        let reference = root + "/reference"
        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(reference, window: 4096))

        let output = root + "/resumed"
        let audit = RepackAudit()
        // Fail inside layer 0, after model_weights.bin is finished.
        let snapshot = try Qwen4SourceSnapshot.loadLocal(directory: source)
        let plan = try Qwen4InstallPlan.make(snapshot: snapshot, windowBytes: 4096)
        let residentJobs = plan.outputs[0].jobs.count
        await #expect(throws: InterruptingReader.Interrupted.self) {
            _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(output, window: 4096),
                                               audit: audit, progress: { _ in },
                                               wrapReader: { InterruptingReader($0, failAt: residentJobs + 2) })
        }
        #expect(FileManager.default.fileExists(atPath: output + ".partial"))
        let saved = try Qwen4InstallCheckpoint.load(path: output + ".resume.json")
        #expect(saved.completedFiles["model_weights.bin"] != nil)
        #expect(saved.completedJobs["packed_experts/layer_00.bin"] == 1)
        // Without resume, the saved state blocks a fresh start.
        await #expect(throws: RepackError.self) {
            _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(output, window: 4096))
        }
        // Garbage past the last fsynced job, as a crash mid-write would leave.
        let layerPath = output + ".partial/packed_experts/layer_00.bin"
        let handle = try #require(FileHandle(forWritingAtPath: layerPath))
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(repeating: 0xAB, count: 5000))
        try handle.close()

        let result = try await Qwen4Repack.runLocal(sourceDirectory: source,
                                                    options: options(output, window: 4096, resume: true))
        #expect(result.jobsReused == residentJobs + 1)
        try verifyOutput(output, checkpoint)
        let expected = try payloadDigests(reference), resumed = try payloadDigests(output)
        #expect(expected.filter { $0.key != "verified-install.json" } == resumed.filter { $0.key != "verified-install.json" })
    }

    @Test func remoteRepackStreamsRangesAndMatchesLocal() async throws {
        let source = qwen4TempDirectory("source")
        let root = qwen4TempDirectory("out")
        defer {
            resetFakeHF()
            try? FileManager.default.removeItem(atPath: source)
            try? FileManager.default.removeItem(atPath: root)
        }
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)
        _ = try await Qwen4Repack.runLocal(sourceDirectory: source, options: options(root + "/local", window: 8192))

        resetFakeHF()
        FakeHFURLProtocol.files = try Qwen4SyntheticCheckpoint.remoteFiles(directory: source)
        let recorder = InstallProgressRecorder()
        let result = try await Qwen4Repack.runRemote(
            repoID: "test/qwen4-tiny", revision: "main",
            options: options(root + "/remote", window: 8192),
            downloadSession: fakeHFSession(), baseURL: URL(string: "https://hf.test")!,
            retryPolicy: RemoteRetryPolicy(attempts: 0, baseDelayNs: 0),
            progress: { recorder.append($0) })

        #expect(result.jobsRun > 0)
        try verifyOutput(root + "/remote", checkpoint)
        let local = try payloadDigests(root + "/local"), remote = try payloadDigests(root + "/remote")
        #expect(local == remote)
        let remoteManifest = try Qwen4ManifestCodec.decode(readFile(root + "/remote", "manifest.json"))
        #expect(remoteManifest.sourceRevision == FakeHFURLProtocol.commit)
        // The vision shard is never touched; shards are only read by range.
        #expect(FakeHFURLProtocol.requestCounts.keys.allSatisfy { !$0.contains("model-vision") })
        #expect((FakeHFURLProtocol.requestedRanges[Qwen4SyntheticCheckpoint.shardB] ?? []).count > 3)
        #expect(recorder.values.contains(.finalizing))
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: root + "/remote")
        #expect(!leftovers.contains(".qwen4-staging") && !leftovers.contains(".remote-metadata"))
    }

    @Test func coalescingMergesNearbyRangesOfOneShard() {
        let ranges = [
            Qwen4SourceRange(shard: "b", offset: 100, length: 10),
            Qwen4SourceRange(shard: "a", offset: 5_000, length: 100),
            Qwen4SourceRange(shard: "a", offset: 0, length: 100),
            Qwen4SourceRange(shard: "a", offset: 150, length: 50),
        ]
        let (spans, placement) = Qwen4RemoteSourceReader.coalesce(ranges, gap: 64)
        #expect(spans == [.init(shard: "a", offset: 0, length: 200),
                          .init(shard: "a", offset: 5_000, length: 100),
                          .init(shard: "b", offset: 100, length: 10)])
        #expect(placement.map(\.span) == [2, 1, 0, 0])
        #expect(placement.map(\.offset) == [0, 0, 0, 150])
    }

    @Test func piecesCoverEachSpanInOrder() {
        let spans: [Qwen4RemoteSourceReader.Span] = [
            .init(shard: "a", offset: 0, length: 10),
            .init(shard: "a", offset: 100, length: 4),
            .init(shard: "b", offset: 7, length: 0),
        ]
        let pieces = Qwen4RemoteSourceReader.pieces(of: spans, pieceBytes: 4)
        #expect(pieces == [.init(span: 0, offset: 0, length: 4), .init(span: 0, offset: 4, length: 4),
                           .init(span: 0, offset: 8, length: 2), .init(span: 1, offset: 0, length: 4),
                           .init(span: 2, offset: 0, length: 0)])
    }

    @Test(arguments: [false, true])
    func remoteStageFetchesPiecesConcurrentlyAndReassemblesSpans(stalledConnection: Bool) async throws {
        let source = qwen4TempDirectory("source")
        let staging = qwen4TempDirectory("staging")
        defer {
            resetFakeHF()
            try? FileManager.default.removeItem(atPath: source)
            try? FileManager.default.removeItem(atPath: staging)
        }
        var checkpoint = Qwen4SyntheticCheckpoint()
        try checkpoint.write(to: source)
        resetFakeHF()
        FakeHFURLProtocol.files = try Qwen4SyntheticCheckpoint.remoteFiles(directory: source)
        let shard = Qwen4SyntheticCheckpoint.shardB
        let bytes = FakeHFURLProtocol.files[shard]!
        let remote = HuggingFaceRemoteSource(repoID: "test/qwen4-tiny", requestedRevision: "main",
                                             downloadSession: fakeHFSession(),
                                             baseURL: URL(string: "https://hf.test")!,
                                             tempDirectory: staging,
                                             retryPolicy: RemoteRetryPolicy(attempts: 0, baseDelayNs: 0))
        let info = try await remote.resolveFileInfo(filename: shard)
        if stalledConnection { FakeHFURLProtocol.failures["GET:\(shard)"] = [.stall, .stall] }
        let stall = Qwen4RemoteSourceReader.StallPolicy(windowSeconds: 0.3, minimumBytesPerSecond: 1e6,
                                                         maximumRestarts: 4)
        let reader = Qwen4RemoteSourceReader(remote: remote.pinned(commit: info.resolvedCommit),
                                             files: [shard: info], stagingDirectory: staging,
                                             coalesceGapBytes: 64, pieceBytes: 37, concurrentRequests: 5, stall: stall,
                                             audit: RepackAudit())
        let ranges = [Qwen4SourceRange(shard: shard, offset: 3, length: 500),
                      Qwen4SourceRange(shard: shard, offset: 400, length: 300),
                      Qwen4SourceRange(shard: shard, offset: UInt64(bytes.count) - 90, length: 90)]
        let staged = try await reader.stage(ranges) { _ in }
        for (index, range) in ranges.enumerated() {
            var got = [UInt8](repeating: 0, count: Int(range.length))
            try got.withUnsafeMutableBytes {
                try staged.read(range: index, offset: 0, count: Int(range.length), into: $0.baseAddress!)
            }
            let start = bytes.startIndex + Int(range.offset)
            #expect(got == [UInt8](bytes[start..<(start + Int(range.length))]), "range \(index)")
        }
        // 19 pieces of the merged span, 3 of the tail, and one restart per stall.
        #expect((FakeHFURLProtocol.requestedRanges[shard] ?? []).count == (stalledConnection ? 24 : 22))
        staged.release()
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: staging)
        #expect(leftovers.allSatisfy { !$0.hasPrefix(".qwen4-piece-") && !$0.hasPrefix(".qwen4-stage-") })
    }

    @Test func planRejectsRoutedBitsThatDisagreeWithTheTensors() throws {
        let source = qwen4TempDirectory("source")
        defer { try? FileManager.default.removeItem(atPath: source) }
        var checkpoint = Qwen4SyntheticCheckpoint()
        checkpoint.configDownBits = 4
        try checkpoint.write(to: source)
        let snapshot = try Qwen4SourceSnapshot.loadLocal(directory: source)
        #expect(throws: RepackError.self) {
            _ = try Qwen4InstallPlan.make(snapshot: snapshot, windowBytes: 1 << 20)
        }
    }
}
