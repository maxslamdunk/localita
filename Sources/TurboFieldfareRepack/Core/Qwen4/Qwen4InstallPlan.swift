import Foundation
import TurboFieldfareFormat

/// A byte range of one source shard that a job needs staged.
struct Qwen4SourceRange: Sendable, Hashable {
    let shard: String
    let offset: UInt64
    let length: UInt64
}

/// One step of a job. Steps write the job's destination bytes strictly in
/// order, so every output file is written in a single sequential pass.
enum Qwen4CopyStep: Sendable, Hashable {
    /// `length` bytes of staged range `range`, from `offset` within it.
    case copy(range: Int, offset: UInt64, length: UInt64)
    /// `length` zero bytes (alignment padding).
    case zero(length: UInt64)
    /// `rows` records, each the concatenation of one row of every part.
    case interleave(rows: UInt64, parts: [Qwen4InterleavePart])

    var destinationBytes: UInt64 {
        switch self {
        case let .copy(_, _, length): length
        case let .zero(length): length
        case let .interleave(rows, parts): rows * parts.reduce(0) { $0 + $1.bytesPerRow }
        }
    }
}

struct Qwen4InterleavePart: Sendable, Hashable {
    let range: Int
    let offset: UInt64
    let bytesPerRow: UInt64
}

/// The unit of work and of resume: stage `ranges`, then write
/// `[destinationStart, destinationStart + destinationBytes)` of `file`.
struct Qwen4Job: Sendable, Hashable {
    let id: String
    let file: String
    let destinationStart: UInt64
    let destinationBytes: UInt64
    let ranges: [Qwen4SourceRange]
    let steps: [Qwen4CopyStep]

    var sourceBytes: UInt64 { ranges.reduce(0) { $0 + $1.length } }
}

struct Qwen4OutputFile: Sendable, Hashable {
    let relativePath: String
    let size: UInt64
    let jobs: Range<Int>
}

struct Qwen4ResidentItem: Sendable, Equatable {
    let source: Qwen4SourceTensor
    let entry: Qwen4ResidentTensorV1
}

/// Everything the Qwen4 repack writes, derived from the source headers alone.
struct Qwen4InstallPlan {
    let text: Qwen4TextConfigV1
    let quantization: Qwen4QuantizationV1
    let residentItems: [Qwen4ResidentItem]
    let residentIndex: Qwen4ResidentIndexV1
    let experts: Qwen4ExpertsV1
    let expertParts: [Qwen4ExpertBlobPartV1]
    /// `[layer][part]`, parts in `expertParts` order.
    let expertSources: [[Qwen4SourceTensor]]
    let ngram: Qwen4NgramIndexV1
    /// `[head]` → (weight, scales, biases).
    let ngramSources: [[Qwen4SourceTensor]]
    let outputs: [Qwen4OutputFile]
    let jobs: [Qwen4Job]
    let fingerprint: String

    var totalSourceBytes: UInt64 { jobs.reduce(0) { $0 + $1.sourceBytes } }
    var totalOutputBytes: UInt64 { outputs.reduce(0) { $0 + $1.size } }

    static let routedMarker = ".mlp.switch_mlp."
    static let ngramMarker = ".ple.ple_embedding.ngram_embedding."

    /// `windowBytes` bounds the source bytes one job stages, which on the
    /// phone is the temporary disk a job needs beside the output.
    static func make(snapshot: Qwen4SourceSnapshot, windowBytes: UInt64) throws -> Qwen4InstallPlan {
        guard windowBytes >= 4096 else {
            throw RepackError.configurationInvalid(detail: "qwen4 window must be at least 4096 bytes")
        }
        let text = snapshot.text
        let groupSize = snapshot.metadata.baseGroupSize
        guard snapshot.metadata.baseMode == "affine" else {
            throw RepackError.configurationInvalid(detail: "qwen4 expects affine quantization")
        }
        let quantization = Qwen4QuantizationV1(groupSize: groupSize)

        // Routed experts.
        func routedSpec(_ projection: String) -> Int {
            snapshot.quantization(module: "model.layers.0.mlp.switch_mlp.\(projection)").bits
        }
        let gateUpBits = routedSpec("gate_proj")
        let downBits = routedSpec("down_proj")
        let parts = try Qwen4ExpertBlobV1.parts(
            hiddenSize: text.hiddenSize, intermediateSize: text.moeIntermediateSize,
            gateUpBits: gateUpBits, downBits: downBits, groupSize: groupSize)
        let stride = try Qwen4ExpertBlobV1.stride(parts)
        let experts = Qwen4ExpertsV1(
            numLayers: text.numLayers, expertsPerLayer: text.numExperts, expertStride: stride,
            hiddenSize: text.hiddenSize, intermediateSize: text.moeIntermediateSize,
            gateUpBits: gateUpBits, downBits: downBits, groupSize: groupSize)
        var consumed = Set<String>()
        var expertSources: [[Qwen4SourceTensor]] = []
        for layer in 0..<text.numLayers {
            var row: [Qwen4SourceTensor] = []
            for part in parts {
                let module = "model.layers.\(layer).mlp.switch_mlp.\(part.projection)"
                let name = "\(module).\(part.component)"
                guard let source = snapshot.tensors[name] else { throw RepackError.missingTensor(name: name) }
                let expectedShape = [UInt64(text.numExperts)] + part.shape.map(UInt64.init)
                guard source.dtype == part.dtype, source.shape == expectedShape,
                      source.size == UInt64(text.numExperts) * part.size else {
                    throw RepackError.shapeMismatch(
                        name: name, detail: "expected \(part.dtype) \(expectedShape), got \(source.dtype) \(source.shape)")
                }
                guard snapshot.quantization(module: module).bits == part.bits else {
                    throw RepackError.configurationInvalid(detail: "\(module) bits differ from layer 0")
                }
                consumed.insert(name)
                row.append(source)
            }
            expertSources.append(row)
        }

        // N-gram tables.
        guard let pleLayer = text.pleLayerIndex else {
            throw RepackError.configurationInvalid(detail: "qwen4 config has no PLE layer")
        }
        let headCount = text.ngramHeadCount
        let embeddingDim = text.pleEmbedDim / headCount
        var ngramSources: [[Qwen4SourceTensor]] = []
        var ngramBits: Int?
        var rowsPerHead: [UInt64] = []
        for head in 0..<headCount {
            let module = "model.layers.\(pleLayer).ple.ple_embedding.ngram_embedding.\(head)"
            let bits = snapshot.quantization(module: module).bits
            guard ngramBits == nil || ngramBits == bits else {
                throw RepackError.configurationInvalid(detail: "n-gram heads differ in bits")
            }
            ngramBits = bits
            guard (embeddingDim * bits) % 32 == 0, embeddingDim % groupSize == 0 else {
                throw RepackError.configurationInvalid(detail: "n-gram rows do not pack")
            }
            var row: [Qwen4SourceTensor] = []
            var rows: UInt64?
            for component in Qwen4ExpertBlobV1.components {
                let name = "\(module).\(component)"
                guard let source = snapshot.tensors[name] else { throw RepackError.missingTensor(name: name) }
                let isWeight = component == "weight"
                let columns = UInt64(isWeight ? embeddingDim * bits / 32 : embeddingDim / groupSize)
                guard source.dtype == (isWeight ? "U32" : "BF16"), source.shape.count == 2,
                      source.shape[1] == columns, rows == nil || source.shape[0] == rows else {
                    throw RepackError.shapeMismatch(name: name, detail: "unexpected n-gram table shape \(source.shape)")
                }
                rows = source.shape[0]
                consumed.insert(name)
                row.append(source)
            }
            rowsPerHead.append(rows ?? 0)
            ngramSources.append(row)
        }
        let ngram: Qwen4NgramIndexV1
        do {
            ngram = try Qwen4NgramIndexV1.make(layer: pleLayer, embeddingDim: embeddingDim,
                                               bits: ngramBits ?? 4, groupSize: groupSize,
                                               rowsPerHead: rowsPerHead)
        } catch { throw RepackError.configurationInvalid(detail: "\(error)") }

        // Everything else is resident.
        for name in snapshot.tensors.keys where !consumed.contains(name) {
            if name.contains(routedMarker) || name.contains(ngramMarker) {
                throw RepackError.unknownTensorPrefix(name: name)
            }
            guard name.hasPrefix("model.") || name.hasPrefix("lm_head.") else {
                throw RepackError.unknownTensorPrefix(name: name)
            }
        }
        let shardRank = Dictionary(uniqueKeysWithValues: snapshot.shards.enumerated().map { ($1, $0) })
        let residentSources = snapshot.tensors.values
            .filter { !consumed.contains($0.name) }
            .sorted { lhs, rhs in
                let l = shardRank[lhs.shard] ?? 0, r = shardRank[rhs.shard] ?? 0
                return l != r ? l < r : lhs.offset < rhs.offset
            }
        var residentItems: [Qwen4ResidentItem] = []
        var cursor: UInt64 = 0
        for source in residentSources {
            let quant = try residentQuantization(source, snapshot: snapshot)
            cursor = try Qwen4FormatV1.alignUp(cursor, field: "resident.offset")
            residentItems.append(Qwen4ResidentItem(source: source, entry: Qwen4ResidentTensorV1(
                name: source.name, offset: cursor, size: source.size, dtype: source.dtype,
                shape: source.shape, bits: quant?.bits, groupSize: quant?.groupSize)))
            cursor = try gturboCheckedAdd(cursor, source.size, field: "resident.size")
        }
        let residentSize = try Qwen4FormatV1.alignUp(cursor, field: "resident.size")
        let residentIndex = Qwen4ResidentIndexV1(size: residentSize, tensors: residentItems.map(\.entry))
        do { try Qwen4ResidentIndexCodec.validate(residentIndex) }
        catch { throw RepackError.configurationInvalid(detail: "\(error)") }

        // Jobs, file by file, each file in one sequential pass.
        var jobs: [Qwen4Job] = []
        var outputs: [Qwen4OutputFile] = []
        func addFile(_ path: String, size: UInt64, _ fileJobs: [Qwen4Job]) throws {
            var expected: UInt64 = 0
            for job in fileJobs {
                guard job.destinationStart == expected,
                      job.steps.reduce(0, { $0 + $1.destinationBytes }) == job.destinationBytes else {
                    throw RepackError.configurationInvalid(detail: "qwen4 plan for \(path) is not contiguous")
                }
                expected += job.destinationBytes
            }
            guard expected == size else {
                throw RepackError.configurationInvalid(detail: "qwen4 plan for \(path) writes \(expected) of \(size) bytes")
            }
            outputs.append(Qwen4OutputFile(relativePath: path, size: size,
                                           jobs: jobs.count..<(jobs.count + fileJobs.count)))
            jobs.append(contentsOf: fileJobs)
        }
        try addFile(Qwen4FormatV1.residentWeightsFile, size: residentSize,
                    residentJobs(residentItems, size: residentSize, windowBytes: windowBytes))
        for layer in 0..<text.numLayers {
            try addFile(Qwen4FormatV1.layerFilePath(layer), size: experts.layerFileSize,
                        expertJobs(layer: layer, sources: expertSources[layer], parts: parts,
                                   experts: text.numExperts, stride: stride, windowBytes: windowBytes))
        }
        try addFile(Qwen4FormatV1.ngramFile, size: ngram.fileSize,
                    ngramJobs(ngram: ngram, sources: ngramSources, windowBytes: windowBytes))

        return Qwen4InstallPlan(
            text: text, quantization: quantization,
            residentItems: residentItems, residentIndex: residentIndex,
            experts: experts, expertParts: parts, expertSources: expertSources,
            ngram: ngram, ngramSources: ngramSources,
            outputs: outputs, jobs: jobs, fingerprint: fingerprint(jobs))
    }

    private static func residentQuantization(_ source: Qwen4SourceTensor,
                                             snapshot: Qwen4SourceSnapshot) throws -> (bits: Int, groupSize: Int)? {
        let name = source.name
        let suffixes = [".weight", ".scales", ".biases"]
        guard let suffix = suffixes.first(where: { name.hasSuffix($0) }) else { return nil }
        let module = String(name.dropLast(suffix.count))
        let weight = snapshot.tensors[module + ".weight"]
        let scales = snapshot.tensors[module + ".scales"]
        let biases = snapshot.tensors[module + ".biases"]
        if suffix == ".weight", source.dtype != "U32" {
            guard scales == nil, biases == nil else {
                throw RepackError.dtypeMismatch(name: name, detail: "quantized weight must be U32")
            }
            return nil
        }
        guard let weight else { throw RepackError.missingTensor(name: module + ".weight") }
        guard let scales else { throw RepackError.missingScalesCompanion(name: weight.name) }
        guard let biases else { throw RepackError.missingBiasesCompanion(name: weight.name) }
        let quant = snapshot.quantization(module: module)
        guard weight.dtype == "U32", scales.dtype == "BF16", biases.dtype == "BF16",
              let words = weight.shape.last, weight.shape.count >= 2,
              scales.shape == biases.shape,
              Array(scales.shape.dropLast()) == Array(weight.shape.dropLast()),
              (words * 32) % UInt64(quant.bits) == 0,
              scales.shape.last.map({ $0 * UInt64(quant.groupSize) == words * 32 / UInt64(quant.bits) }) == true else {
            throw RepackError.shapeMismatch(
                name: module, detail: "weight \(weight.shape), scales \(scales.shape) at \(quant.bits) bits")
        }
        return quant
    }

    private static func residentJobs(_ items: [Qwen4ResidentItem], size: UInt64,
                                     windowBytes: UInt64) -> [Qwen4Job] {
        var builder = JobBuilder(file: Qwen4FormatV1.residentWeightsFile)
        for item in items {
            builder.zero(to: item.entry.offset)
            var done: UInt64 = 0
            while done < item.source.size {
                if builder.staged >= windowBytes { builder.flush() }
                let count = min(item.source.size - done, windowBytes - builder.staged)
                builder.copy(Qwen4SourceRange(shard: item.source.shard,
                                              offset: item.source.offset + done, length: count))
                done += count
            }
        }
        builder.zero(to: size)
        builder.flush()
        return builder.jobs
    }

    private static func expertJobs(layer: Int, sources: [Qwen4SourceTensor],
                                   parts: [Qwen4ExpertBlobPartV1], experts: Int,
                                   stride: UInt64, windowBytes: UInt64) -> [Qwen4Job] {
        let perExpert = parts.reduce(UInt64(0)) { $0 + $1.size }
        let batch = max(1, Int(windowBytes / perExpert))
        var builder = JobBuilder(file: Qwen4FormatV1.layerFilePath(layer))
        var first = 0
        while first < experts {
            let last = min(experts, first + batch)
            let count = UInt64(last - first)
            let ranges = zip(sources, parts).map { source, part in
                Qwen4SourceRange(shard: source.shard,
                                 offset: source.offset + UInt64(first) * part.size,
                                 length: count * part.size)
            }
            let base = builder.addRanges(ranges)
            for expert in first..<last {
                let blobStart = UInt64(expert) * stride
                for (index, part) in parts.enumerated() {
                    builder.zero(to: blobStart + part.offset)
                    builder.step(.copy(range: base + index,
                                       offset: UInt64(expert - first) * part.size,
                                       length: part.size))
                }
                builder.zero(to: blobStart + stride)
            }
            builder.flush()
            first = last
        }
        return builder.jobs
    }

    private static func ngramJobs(ngram: Qwen4NgramIndexV1, sources: [[Qwen4SourceTensor]],
                                  windowBytes: UInt64) -> [Qwen4Job] {
        let partBytes = [ngram.weightBytes, ngram.scalesBytes, ngram.biasesBytes]
        let rowsPerJob = max(1, windowBytes / ngram.recordBytes)
        var builder = JobBuilder(file: Qwen4FormatV1.ngramFile)
        for (head, info) in ngram.heads.enumerated() {
            builder.zero(to: info.fileOffset)
            var row: UInt64 = 0
            while row < info.rows {
                let rows = min(rowsPerJob, info.rows - row)
                let ranges = zip(sources[head], partBytes).map { source, bytes in
                    Qwen4SourceRange(shard: source.shard, offset: source.offset + row * bytes,
                                     length: rows * bytes)
                }
                let base = builder.addRanges(ranges)
                builder.step(.interleave(rows: rows, parts: partBytes.enumerated().map {
                    Qwen4InterleavePart(range: base + $0.offset, offset: 0, bytesPerRow: $0.element)
                }))
                row += rows
                if row < info.rows || head + 1 < ngram.heads.count { builder.flush() }
            }
        }
        builder.zero(to: ngram.fileSize)
        builder.flush()
        return builder.jobs
    }

    private static func fingerprint(_ jobs: [Qwen4Job]) -> String {
        var stream = Sha256Stream()
        func add(_ text: String) {
            var line = text + "\n"
            line.withUTF8 { stream.update(UnsafeRawBufferPointer($0)) }
        }
        add("TurboFieldfare.Qwen4InstallPlan.v1")
        for job in jobs {
            add("job \(job.id) \(job.file) \(job.destinationStart) \(job.destinationBytes)")
            for range in job.ranges { add("range \(range.shard) \(range.offset) \(range.length)") }
            for step in job.steps {
                switch step {
                case let .copy(range, offset, length): add("copy \(range) \(offset) \(length)")
                case let .zero(length): add("zero \(length)")
                case let .interleave(rows, parts):
                    add("interleave \(rows) " + parts.map { "\($0.range):\($0.offset):\($0.bytesPerRow)" }
                        .joined(separator: ","))
                }
            }
        }
        return stream.finalizeHexString()
    }
}

/// Accumulates steps for one file and cuts them into jobs.
private struct JobBuilder {
    let file: String
    private(set) var jobs: [Qwen4Job] = []
    private var start: UInt64 = 0
    private(set) var cursor: UInt64 = 0
    private var ranges: [Qwen4SourceRange] = []
    private var steps: [Qwen4CopyStep] = []
    private(set) var staged: UInt64 = 0

    init(file: String) { self.file = file }

    mutating func addRanges(_ newRanges: [Qwen4SourceRange]) -> Int {
        let base = ranges.count
        ranges.append(contentsOf: newRanges)
        staged += newRanges.reduce(0) { $0 + $1.length }
        return base
    }

    mutating func step(_ step: Qwen4CopyStep) {
        steps.append(step)
        cursor += step.destinationBytes
    }

    mutating func copy(_ range: Qwen4SourceRange) {
        let index = addRanges([range])
        step(.copy(range: index, offset: 0, length: range.length))
    }

    mutating func zero(to offset: UInt64) {
        precondition(offset >= cursor, "qwen4 plan moved backwards in \(file)")
        if offset > cursor { step(.zero(length: offset - cursor)) }
    }

    mutating func flush() {
        guard !steps.isEmpty else { return }
        jobs.append(Qwen4Job(id: "\(file)#\(jobs.count)", file: file, destinationStart: start,
                             destinationBytes: cursor - start, ranges: ranges, steps: steps))
        start = cursor
        ranges = []
        steps = []
        staged = 0
    }
}
