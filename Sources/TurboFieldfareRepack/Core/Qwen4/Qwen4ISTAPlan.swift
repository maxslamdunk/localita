import Foundation
import TurboFieldfareFormat

/// What a Qwen4 `.gturbo` 2.0 install writes, derived from the two GGUF
/// headers and the text config alone (the spec in
/// `results/validation-results-2026-12-18-qwen4-ista-install/results.md`):
///
/// - `model_weights.bin`: every tensor of split 1 except the embedding, the
///   routed experts (`*_exps`) and the MTP layer (`blk.<numLayers>` and
///   up, `nextn.*`), in ascending source offset, each at the next 16 KB
///   boundary, zeros between, the file padded to 16 KB. Byte for byte,
///   except the F32 router, shared-expert gate and `ssm_conv1d`, stored as
///   BF16 (the high half of each value; every low half must be zero).
/// - `token_embd.bin`: split 1's `token_embd.weight`, byte for byte.
/// - `ngram.bin`: split 2's one tensor, byte for byte.
struct Qwen4ISTAPlan {
    /// A piece of an output file, at absolute offsets of a split.
    enum Segment: Equatable {
        case copy(split: Int, offset: UInt64, length: UInt64)
        /// `length` source bytes of F32, written as `length / 2` of BF16.
        case narrow(split: Int, offset: UInt64, length: UInt64, tensor: String)
        case zero(UInt64)

        var sourceBytes: UInt64 {
            switch self {
            case .copy(_, _, let length), .narrow(_, _, let length, _): length
            case .zero: 0
            }
        }

        var outputBytes: UInt64 {
            switch self {
            case .copy(_, _, let length): length
            case .narrow(_, _, let length, _): length / 2
            case .zero(let length): length
            }
        }
    }

    struct Output: Equatable {
        let path: String
        let size: UInt64
        let segments: [Segment]
    }

    /// One staged window of source bytes and what is written from it.
    struct Job: Equatable {
        enum Step: Equatable {
            case copy(range: Int, offset: UInt64, length: UInt64)
            case narrow(range: Int, offset: UInt64, length: UInt64, tensor: String)
            case zero(UInt64)
        }

        let ranges: [Qwen4SourceRange]
        let steps: [Step]
        let destinationStart: UInt64
        let destinationBytes: UInt64

        var sourceBytes: UInt64 { ranges.reduce(0) { $0 + $1.length } }
    }

    static let narrowedSuffixes = [".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight", ".ssm_conv1d.weight"]
    /// The n-gram tensor's row count is its tables' total rounded up to a
    /// multiple of this. The tables are packed from row 0; the trailing
    /// rows (498 in the shipped GGUF) are not zero, and no head addresses
    /// them. Measured against unsloth's tables by `ngram-check`.
    static let ngramTensorRowMultiple: UInt64 = 512

    let residentIndex: Qwen4ResidentIndexV2
    let embedding: Qwen4EmbeddingV2
    let ngram: Qwen4NgramIndexV2
    let outputs: [Output]

    static func isResident(_ name: String, numLayers: Int) -> Bool {
        if name == Qwen4FormatV2.embeddingTensor || name.contains("_exps.") || name.hasPrefix("nextn.") {
            return false
        }
        if name.hasPrefix("blk.") {
            let parts = name.split(separator: ".", maxSplits: 2)
            guard parts.count == 3, let layer = Int(parts[1]) else { return false }
            return layer < numLayers
        }
        return true
    }

    static func make(split1: Qwen4GGUFHeader, split2: Qwen4GGUFHeader, text: Qwen4TextConfigV1,
                     source: Qwen4ISTASource) throws -> Qwen4ISTAPlan {
        func fail(_ detail: String) -> RepackError { .configurationInvalid(detail: "ISTA GGUF: \(detail)") }
        guard source.splits.count == 2 else { throw fail("expected two splits") }
        for (index, header) in [split1, split2].enumerated()
            where header.dataOffset != source.splits[index].dataOffset {
            throw fail("split \(index + 1) data starts at \(header.dataOffset), pinned \(source.splits[index].dataOffset)")
        }
        func absolute(_ tensor: Qwen4GGUFHeader.Tensor, split: Int, type: Qwen4GGUFType) throws
            -> (offset: UInt64, bytes: UInt64, shape: [UInt64]) {
            let shape = Array(tensor.dims.reversed())
            let bytes: UInt64
            do { bytes = try type.byteCount(shape: shape, field: tensor.name) }
            catch { throw fail("\(error)") }
            let offset = source.splits[split].dataOffset + tensor.relativeOffset
            guard offset % 32 == 0, offset <= source.splits[split].size,
                  bytes <= source.splits[split].size - offset else {
                throw fail("\(tensor.name) lies outside split \(split + 1)")
            }
            return (offset, bytes, shape)
        }

        // model_weights.bin
        let align = Qwen4FormatV2.alignmentBytes
        var segments: [Segment] = []
        var tensors: [Qwen4ResidentTensorV2] = []
        var cursor: UInt64 = 0
        let resident = split1.tensors.filter { isResident($0.name, numLayers: text.numLayers) }
            .sorted { $0.relativeOffset < $1.relativeOffset }
        guard !resident.isEmpty else { throw fail("no resident tensors") }
        for tensor in resident {
            guard let type = Qwen4GGUFType(ggmlTypeID: tensor.typeID) else {
                throw fail("\(tensor.name) has ggml type \(tensor.typeID), not a resident type")
            }
            let (offset, bytes, shape) = try absolute(tensor, split: 0, type: type)
            let narrowed = type == .f32 && narrowedSuffixes.contains { tensor.name.hasSuffix($0) }
            let start = (cursor + align - 1) / align * align
            if start > cursor { segments.append(.zero(start - cursor)) }
            let size = narrowed ? bytes / 2 : bytes
            segments.append(narrowed ? .narrow(split: 0, offset: offset, length: bytes, tensor: tensor.name)
                                     : .copy(split: 0, offset: offset, length: bytes))
            tensors.append(Qwen4ResidentTensorV2(name: tensor.name, type: narrowed ? .bf16 : type, shape: shape,
                                                 offset: start, size: size, sourceType: narrowed ? .f32 : nil))
            cursor = start + size
        }
        let residentSize = (cursor + align - 1) / align * align
        if residentSize > cursor { segments.append(.zero(residentSize - cursor)) }
        let residentIndex = Qwen4ResidentIndexV2(size: residentSize, tensors: tensors)
        do { try Qwen4ResidentIndexCodecV2.validate(residentIndex) } catch { throw fail("\(error)") }

        // token_embd.bin
        guard let embed = split1.tensor(named: Qwen4FormatV2.embeddingTensor),
              Qwen4GGUFType(ggmlTypeID: embed.typeID) == .bf16, embed.dims.count == 2 else {
            throw fail("token_embd.weight is missing or not a BF16 matrix")
        }
        let (embedOffset, embedBytes, embedShape) = try absolute(embed, split: 0, type: .bf16)
        let embedding = Qwen4EmbeddingV2(rows: embedShape[0], dim: embedShape[1])
        guard embedding.size == embedBytes, embedShape[0] == UInt64(text.vocabSize),
              embedShape[1] == UInt64(text.hiddenSize) else {
            throw fail("token_embd.weight is \(embedShape), the config says [\(text.vocabSize), \(text.hiddenSize)]")
        }

        // ngram.bin
        guard split2.tensors.count == 1, let table = split2.tensor(named: Qwen4FormatV2.ngramTensor),
              Qwen4GGUFType(ggmlTypeID: table.typeID) == .q8_0, table.dims.count == 2,
              split1.tensor(named: Qwen4FormatV2.ngramTensor) == nil else {
            throw fail("split 2 must hold exactly per_layer_token_embd.weight, Q8_0")
        }
        let (tableOffset, tableBytes, tableShape) = try absolute(table, split: 1, type: .q8_0)
        guard let pleLayer = text.pleLayerIndex else { throw fail("the config has no PLE layer") }
        let headCount = text.ngramHeadCount
        let embeddingDim = text.pleEmbedDim / headCount
        guard tableShape[1] == UInt64(embeddingDim) else {
            throw fail("n-gram rows hold \(tableShape[1]) values, the config says \(embeddingDim)")
        }
        let rows = ngramHeadRows(vocabSizeBase: UInt64(text.ngramVocabSizeBase), heads: headCount)
        let tableRows = rows.reduce(UInt64(0), +)
        let rounded = (tableRows + ngramTensorRowMultiple - 1) / ngramTensorRowMultiple * ngramTensorRowMultiple
        guard rounded == tableShape[0] else {
            throw fail("n-gram tensor has \(tableShape[0]) rows; \(headCount) tables of \(tableRows) rows, "
                       + "rounded up to a multiple of \(ngramTensorRowMultiple), make \(rounded)")
        }
        let ngram: Qwen4NgramIndexV2
        do {
            ngram = try Qwen4NgramIndexV2.make(layer: pleLayer, embeddingDim: embeddingDim, rowsPerHead: rows,
                                               totalRows: tableShape[0])
        } catch { throw fail("\(error)") }
        guard ngram.fileSize == tableBytes else { throw fail("n-gram size disagrees with its rows") }

        let outputs = [
            Output(path: Qwen4FormatV2.residentWeightsFile, size: residentSize, segments: segments),
            Output(path: Qwen4FormatV2.embeddingFile, size: embedBytes,
                   segments: [.copy(split: 0, offset: embedOffset, length: embedBytes)]),
            Output(path: Qwen4FormatV2.ngramFile, size: tableBytes,
                   segments: [.copy(split: 1, offset: tableOffset, length: tableBytes)]),
        ]
        guard outputs.map(\.path) == source.outputs.map(\.path) else { throw fail("pinned outputs differ") }
        for (output, pinned) in zip(outputs, source.outputs) {
            guard output.size == pinned.size,
                  output.segments.reduce(0, { $0 + $1.outputBytes }) == output.size else {
                throw fail("\(output.path) would be \(output.size) bytes, pinned \(pinned.size)")
            }
        }
        return Qwen4ISTAPlan(residentIndex: residentIndex, embedding: embedding, ngram: ngram, outputs: outputs)
    }

    /// Rows of each n-gram table: the `h + 1`-th prime after
    /// `vocabSizeBase - 1` (`Qwen4NGramHasher`, the first PLE layer).
    static func ngramHeadRows(vocabSizeBase: UInt64, heads: Int) -> [UInt64] {
        func isPrime(_ value: UInt64) -> Bool {
            if value < 2 { return false }
            if value % 2 == 0 { return value == 2 }
            var divisor: UInt64 = 3
            while divisor * divisor <= value {
                if value % divisor == 0 { return false }
                divisor += 2
            }
            return true
        }
        var out: [UInt64] = []
        var candidate = vocabSizeBase
        while out.count < heads {
            if isPrime(candidate) { out.append(candidate) }
            candidate += 1
        }
        return out
    }

    /// Cuts an output into jobs of at most `windowBytes` source bytes each.
    /// Zero runs cost no source bytes; a narrowed run is cut at whole F32
    /// values.
    static func jobs(for output: Output, splits: [String], windowBytes: UInt64) -> [Job] {
        precondition(windowBytes >= 4096 && windowBytes % 4 == 0)
        var jobs: [Job] = []
        var ranges: [Qwen4SourceRange] = []
        var steps: [Job.Step] = []
        var used: UInt64 = 0
        var start: UInt64 = 0
        var written: UInt64 = 0
        func flush() {
            guard !steps.isEmpty else { return }
            jobs.append(Job(ranges: ranges, steps: steps, destinationStart: start,
                            destinationBytes: written - start))
            ranges = []
            steps = []
            used = 0
            start = written
        }
        for segment in output.segments {
            switch segment {
            case .zero(let length):
                steps.append(.zero(length))
                written += length
            case .copy(let split, var offset, var length):
                while length > 0 {
                    if used == windowBytes { flush() }
                    let n = min(length, windowBytes - used)
                    steps.append(.copy(range: ranges.count, offset: 0, length: n))
                    ranges.append(Qwen4SourceRange(shard: splits[split], offset: offset, length: n))
                    used += n
                    written += n
                    offset += n
                    length -= n
                }
            case .narrow(let split, var offset, var length, let tensor):
                while length > 0 {
                    if windowBytes - used < 4 { flush() }
                    let n = min(length, (windowBytes - used) / 4 * 4)
                    steps.append(.narrow(range: ranges.count, offset: 0, length: n, tensor: tensor))
                    ranges.append(Qwen4SourceRange(shard: splits[split], offset: offset, length: n))
                    used += n
                    written += n / 2
                    offset += n
                    length -= n
                }
            }
        }
        flush()
        return jobs
    }
}
