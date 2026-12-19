import Foundation
import Metal
import TurboFieldfareFormat

/// An installed Qwen4 `.gturbo` directory, opened for the runtime
/// (docs/QWEN4_PORT.md, "On-disk layout").
///
/// - `model_weights.bin` is mmapped read-only into one `MTLBuffer`
///   (`ResidentBuffer`); tensors are found by their source names through
///   `resident_index.json`. The buffer starts after the embedding table's
///   weight bytes, which are read a row at a time (`Qwen4EmbeddingRows`).
/// - Routed experts stream from `packed_experts_iq/layer_XX.bin`, ISTA's
///   i-quant build (`Qwen4IQExpertSet`), through one `PreadExpertStreamer`
///   per layer, opened on first use. The only experts since 2026-12-13.
/// - `ngram.bin` is read with `pread` (`Qwen4NGramTable`).
///
/// Format 2.0 (ISTA's GGUF, docs/QWEN4_ISTA_MIGRATION.md) differs in three
/// places, and `format` says which applies:
///
/// - every resident tensor keeps its GGUF type and name (`blk.N.…`), and the
///   whole of `model_weights.bin` is resident (`ggufMatrix`, `vector`);
/// - the embedding is `token_embd.bin`, BF16 rows read with `pread`
///   (`embeddingRows`, always set);
/// - `ngram.bin` rows are GGUF Q8_0, 136 B, at the manifest's offsets.
///
/// Nothing here copies a tensor into the heap.
final class Qwen4Model: @unchecked Sendable {
    /// A tensor inside the resident buffer.
    struct Tensor {
        let buffer: MTLBuffer
        let offset: Int
        let size: Int
        let shape: [UInt64]
    }

    /// The embedding table. `gpuTable` is nil when its weight bytes are left
    /// out of the resident buffer and read through `embeddingRows`.
    struct Embedding {
        let gpuTable: Tensor?
        let scales: Tensor
        let biases: Tensor
        let bits: Int
        let rows: Int
        let columns: Int
    }

    /// A GGUF-typed matrix of format 2.0, `rows × columns`, row-major, read by
    /// `Qwen4GGUFLinear`. A 1-D tensor is one row.
    struct GGUFMatrix {
        let tensor: Tensor
        let type: Qwen4GGUFTensorType
        let rows: Int
        let columns: Int

        var rowBytes: Int { type.rowBytes(cols: columns) }

        /// Rows `[r0, r1)` as a matrix of its own (a fused tensor's part).
        func rows(_ r0: Int, _ r1: Int) -> GGUFMatrix {
            precondition(0 <= r0 && r0 < r1 && r1 <= rows, "row range \(r0)..<\(r1) of \(rows)")
            let t = Tensor(buffer: tensor.buffer, offset: tensor.offset + r0 * rowBytes,
                           size: (r1 - r0) * rowBytes, shape: [UInt64(r1 - r0), UInt64(columns)])
            return GGUFMatrix(tensor: t, type: type, rows: r1 - r0, columns: columns)
        }
    }

    /// An affine-quantized matrix: `weight` bytes, BF16 `scales` and `biases`.
    struct Quantized {
        let weight: Tensor
        let scales: Tensor
        let biases: Tensor
        let bits: Int
        /// Output rows.
        let rows: Int
        /// Input columns (unpacked values per row).
        let columns: Int
    }

    enum LoadError: Error, CustomStringConvertible {
        case notQwen4(String)
        case missingTensor(String)
        case unexpected(String)

        var description: String {
            switch self {
            case .notQwen4(let detail): return "not a Qwen4 model directory: \(detail)"
            case .missingTensor(let name): return "resident tensor missing: \(name)"
            case .unexpected(let detail): return "unexpected Qwen4 model layout: \(detail)"
            }
        }
    }

    let directory: URL
    /// `.mlx` for format 1.x, `.gguf` for 2.0.
    let format: Qwen4WeightFormat
    /// The manifest's `sourceSnapshotHash`: keys the bundled next-layer guess.
    let sourceSnapshotHash: String?
    let config: Qwen4TextConfigV1
    let resident: ResidentBuffer
    /// Byte offset in `model_weights.bin` where `resident` starts.
    let residentStart: UInt64
    /// Set when the embedding table's weight bytes are outside `resident`;
    /// always set for format 2.0 (`token_embd.bin`, BF16 rows).
    let embeddingRows: Qwen4EmbeddingRows?
    let ngram: Qwen4NGramTable
    let slotCount: Int
    /// The routed experts, in i-quant form.
    let iqExperts: Qwen4IQExpertSet
    private let tensors: [String: Qwen4ResidentTensorV1]
    private let tensorsV2: [String: Qwen4ResidentTensorV2]
    private let device: MTLDevice
    private let streamerLock = NSLock()
    private var streamers: [PreadExpertStreamer?]
    /// Every layer's routed-expert reads, summed.
    let ioCounters = ExpertIOCounters()

    static let embeddingWeightName = "model.embed_tokens.weight"

    /// `embeddingOnGPU` keeps the embedding table in the resident buffer, as
    /// before 2026-12-05; it is there for A/B runs.
    ///
    /// `slotsAsAffineMemory` reads `slotCount` as a memory budget counted in
    /// the affine slots the model used before 2026-12-13, which the app's
    /// slot setting still counts in: the model then takes as many i-quant
    /// slots as fit in that memory (`iqSlots(sameMemoryAs:…)`).
    init(directory: URL, context: MetalContext, slotCount: Int, embeddingOnGPU: Bool = false,
         slotsAsAffineMemory: Bool = false) throws {
        precondition(slotCount >= Qwen4RoutedExperts.maxSlots, "need at least 8 expert slots per layer")
        self.directory = directory
        self.device = context.device

        let manifestURL = directory.appendingPathComponent(Qwen4FormatV1.manifestFile)
        let manifestData = try Self.readSmallFile(manifestURL, maximumBytes: 16 * 1024 * 1024)
        guard try Qwen4FormatDetection.detect(manifestData: manifestData) == .qwen4 else {
            throw LoadError.notQwen4("manifest has no qwen4 format tag")
        }
        let weightsURL = directory.appendingPathComponent(Qwen4FormatV1.residentWeightsFile)
        let indexURL = directory.appendingPathComponent(Qwen4FormatV1.residentIndexFile)
        if try Qwen4FormatDetection.versionMajor(manifestData: manifestData) == Qwen4FormatV2.versionMajor {
            let manifest = try Qwen4ManifestCodecV2.decode(manifestData)
            let indexData = try Self.readSmallFile(indexURL, maximumBytes: Int(Qwen4ResidentIndexCodecV2.maxBytes))
            let index = try Qwen4ResidentIndexCodecV2.decode(indexData)
            try Qwen4ManifestCodecV2.crossValidate(manifest: manifest, residentIndex: index)
            self.format = .gguf
            self.sourceSnapshotHash = manifest.sourceSnapshotHash
            self.config = manifest.text
            self.tensors = [:]
            self.tensorsV2 = index.byName()
            self.residentStart = 0
            self.resident = try ResidentBuffer(fileURL: weightsURL, fileOffset: 0, residentSize: index.size,
                                               device: context.device)
            let embedding = manifest.embedding
            guard embedding.type == .bf16, embedding.dim == UInt64(Qwen4ExpertLayout.hidden) else {
                throw LoadError.unexpected("embedding is \(embedding.type.rawValue) × \(embedding.dim), expected BF16 × 2048")
            }
            self.embeddingRows = try Qwen4EmbeddingRows(
                fileURL: directory.appendingPathComponent(embedding.file), fileOffset: 0,
                rows: Int(embedding.rows), rowBytes: Int(embedding.rowBytes))
            let ngramIndex = manifest.ngram
            guard ngramIndex.type == .q8_0, ngramIndex.rowBytes == UInt64(Qwen4NGramTable.q8_0RecordBytes) else {
                throw LoadError.unexpected("ngram rows are \(ngramIndex.type.rawValue), \(ngramIndex.rowBytes) B")
            }
            let heads = ngramIndex.heads.sorted { $0.head < $1.head }
            // Head h's table starts at the manifest's fileOffset (rowOffset × 136),
            // read as given, never recomputed.
            self.ngram = try Qwen4NGramTable(
                url: directory.appendingPathComponent(ngramIndex.file),
                headSizes: heads.map(\.rows),
                headByteOffsets: heads.map { Int($0.fileOffset) },
                rowBytes: Qwen4NGramTable.q8_0RecordBytes)
        } else {
            let manifest = try Qwen4ManifestCodec.decode(manifestData)
            try Qwen4ManifestCodec.validate(manifest)
            self.format = .mlx
            self.sourceSnapshotHash = manifest.sourceSnapshotHash
            self.config = manifest.text

            let indexData = try Self.readSmallFile(indexURL, maximumBytes: Int(Qwen4ResidentIndexCodec.maxBytes))
            let index = try Qwen4ResidentIndexCodec.decode(indexData)
            let tensors = index.byName()
            self.tensors = tensors
            self.tensorsV2 = [:]
            var start: UInt64 = 0
            if !embeddingOnGPU, let table = tensors[Self.embeddingWeightName] {
                start = Qwen4EmbeddingRows.gpuStart(weightOffset: table.offset, weightSize: table.size,
                                                    residentSize: index.size,
                                                    pageSize: UInt64(getpagesize()))
            }
            self.residentStart = start
            self.resident = try ResidentBuffer(fileURL: weightsURL, fileOffset: start,
                                               residentSize: index.size - start, device: context.device)
            if start > 0, let table = tensors[Self.embeddingWeightName], let rows = table.shape.first, rows > 0 {
                self.embeddingRows = try Qwen4EmbeddingRows(fileURL: weightsURL, fileOffset: table.offset,
                                                            rows: Int(rows), rowBytes: Int(table.size / rows))
            } else {
                self.embeddingRows = nil
            }

            let ngramIndex = manifest.ngram
            let heads = ngramIndex.heads.sorted { $0.head < $1.head }
            self.ngram = try Qwen4NGramTable(
                url: directory.appendingPathComponent(ngramIndex.file),
                headSizes: heads.map(\.rows),
                headByteOffsets: heads.map { Int($0.fileOffset) })
        }

        let iqDirectory = directory.appendingPathComponent(Self.iqExpertsDirectory, isDirectory: true)
        guard FileManager.default.fileExists(
            atPath: iqDirectory.appendingPathComponent(Qwen4IQExpertSet.layoutFile).path) else {
            throw LoadError.unexpected("its experts (\(Self.iqExpertsDirectory)) are not installed")
        }
        let iq = try Qwen4IQExpertSet(
            directory: iqDirectory, numLayers: config.numLayers, expertsPerLayer: config.numExperts,
            hiddenSize: Qwen4ExpertLayout.hidden, intermediateSize: Qwen4ExpertLayout.intermediate)
        self.iqExperts = iq
        if slotsAsAffineMemory {
            self.slotCount = min(Self.iqSlots(sameMemoryAs: slotCount, numLayers: config.numLayers,
                                              affineStride: UInt64(Qwen4ExpertLayout.stride()),
                                              iqStrideSum: iq.strideSum),
                                 config.numExperts)
        } else {
            self.slotCount = slotCount
        }
        self.streamers = Array(repeating: nil, count: config.numLayers)
    }

    /// Reads `model_weights.bin` start to end in 8 MiB chunks, so its pages
    /// sit in the file cache before the first prompt faults them in one page
    /// at a time through the mapping (`POSIX_MADV_RANDOM` turns read-ahead
    /// off). Memory stays bounded: one 8 MiB scratch buffer. Returns the bytes
    /// read; stops early, without error, once `isCancelled` says so.
    func readResidentWeightsThrough(isCancelled: () -> Bool) throws -> Int {
        let url = directory.appendingPathComponent(Qwen4FormatV1.residentWeightsFile)
        let fd = open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { throw ModelError.posixFailed(call: "open(\(url.path))", errno: errno) }
        defer { close(fd) }
        let chunk = 8 << 20
        guard let scratch = malloc(chunk) else { throw LoadError.unexpected("warm-up scratch") }
        defer { free(scratch) }
        let total = Int(resident.residentSize)
        let base = off_t(residentStart)
        var done = 0
        while done < total, !isCancelled() {
            let n = pread(fd, scratch, min(chunk, total - done), base + off_t(done))
            if n < 0 {
                if errno == EINTR { continue }
                throw ModelError.posixFailed(call: "pread(model_weights.bin)", errno: errno)
            }
            if n == 0 { break }
            done += n
        }
        return done
    }

    /// Where the experts are, inside the model directory.
    static let iqExpertsDirectory = "packed_experts_iq"

    /// How many i-quant slots per layer fit in the memory of `affineSlots`
    /// affine slots per layer, never fewer than `affineSlots`. Slot buffers
    /// are page-rounded strides, and both kinds are already page multiples.
    /// On ISTA's IQ3_XXS build: 16 → 25, 24 → 38.
    static func iqSlots(sameMemoryAs affineSlots: Int, numLayers: Int, affineStride: UInt64,
                        iqStrideSum: UInt64) -> Int {
        guard iqStrideSum > 0 else { return affineSlots }
        let fit = UInt64(affineSlots) * UInt64(numLayers) * affineStride / iqStrideSum
        return max(affineSlots, Int(fit))
    }

    /// Reads a small metadata file, refusing anything over `maximumBytes`.
    static func readSmallFile(_ url: URL, maximumBytes: Int) throws -> Data {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let data = try handle.read(upToCount: maximumBytes + 1) ?? Data()
        guard data.count <= maximumBytes else {
            throw LoadError.unexpected("\(url.lastPathComponent) is over \(maximumBytes) bytes")
        }
        return data
    }

    // MARK: Tensors

    func tensor(_ name: String) throws -> Tensor {
        if format == .gguf {
            guard let t = tensorsV2[name] else { throw LoadError.missingTensor(name) }
            return Tensor(buffer: resident.buffer, offset: Int(t.offset), size: Int(t.size), shape: t.shape)
        }
        guard let t = tensors[name] else { throw LoadError.missingTensor(name) }
        guard t.offset >= residentStart else {
            throw LoadError.unexpected("\(name) lies before the resident buffer")
        }
        return Tensor(buffer: resident.buffer, offset: Int(t.offset - residentStart), size: Int(t.size),
                      shape: t.shape)
    }

    func hasTensor(_ name: String) -> Bool { tensors[name] != nil || tensorsV2[name] != nil }

    /// Format 2.0: a GGUF-typed matrix, checked against `expected` (its shape,
    /// [rows, columns]) and, when given, the allowed types.
    func ggufMatrix(_ name: String, shape expected: [Int], types: Set<Qwen4GGUFTensorType>? = nil) throws -> GGUFMatrix {
        guard format == .gguf, let entry = tensorsV2[name] else { throw LoadError.missingTensor(name) }
        guard let type = Qwen4GGUFTensorType(rawValue: entry.type.ggmlTypeID) else {
            throw LoadError.unexpected("\(name) is \(entry.type.rawValue), which no GGUF linear reads")
        }
        let shape = entry.shape.map(Int.init)
        let rows = shape.dropLast().reduce(1, *)
        let columns = shape.last ?? 0
        guard [rows, columns] == expected else {
            throw LoadError.unexpected("\(name) shape \(entry.shape), expected \(expected)")
        }
        if let types, !types.contains(type) {
            throw LoadError.unexpected("\(name) is \(entry.type.rawValue)")
        }
        return GGUFMatrix(tensor: try tensor(name), type: type, rows: rows, columns: columns)
    }

    /// Format 2.0: a small tensor read as is by a fused kernel (norm weights,
    /// `ssm_a`, `dt_bias`, conv weights), checked for type and element count.
    func vector(_ name: String, type expected: Qwen4GGUFType, count: Int) throws -> Tensor {
        guard format == .gguf, let entry = tensorsV2[name] else { throw LoadError.missingTensor(name) }
        guard entry.type == expected, Int(entry.shape.reduce(1, *)) == count else {
            throw LoadError.unexpected("\(name) is \(entry.type.rawValue) \(entry.shape), expected \(expected.rawValue) × \(count)")
        }
        return try tensor(name)
    }

    /// Every format 2.0 tensor name, for load-time coverage checks.
    var residentTensorNamesV2: [String] { Array(tensorsV2.keys) }

    /// `base` is the tensor name without `.weight`.
    func quantized(_ base: String) throws -> Quantized {
        guard let entry = tensors[base + ".weight"], let bits = entry.bits else {
            throw LoadError.missingTensor(base + ".weight (quantized)")
        }
        let w = try tensor(base + ".weight")
        let s = try tensor(base + ".scales")
        let b = try tensor(base + ".biases")
        guard s.shape.count == 2 else { throw LoadError.unexpected("\(base).scales shape \(s.shape)") }
        let rows = Int(s.shape[0])
        let columns = Int(s.shape[1]) * Qwen4Linear.groupSize
        return Quantized(weight: w, scales: s, biases: b, bits: bits, rows: rows, columns: columns)
    }

    func embedding() throws -> Embedding {
        let base = "model.embed_tokens"
        guard let entry = tensors[Self.embeddingWeightName], let bits = entry.bits else {
            throw LoadError.missingTensor(Self.embeddingWeightName + " (quantized)")
        }
        let s = try tensor(base + ".scales")
        let b = try tensor(base + ".biases")
        guard s.shape.count == 2 else { throw LoadError.unexpected("\(base).scales shape \(s.shape)") }
        let table = embeddingRows == nil ? try tensor(Self.embeddingWeightName) : nil
        return Embedding(gpuTable: table, scales: s, biases: b, bits: bits, rows: Int(s.shape[0]),
                         columns: Int(s.shape[1]) * Qwen4Linear.groupSize)
    }

    // MARK: Experts

    func streamer(layer: Int) throws -> PreadExpertStreamer {
        streamerLock.lock()
        defer { streamerLock.unlock() }
        if let s = streamers[layer] { return s }
        let iq = iqExperts.layers[layer]
        let layout = StreamLayout(path: iq.path, streamOffset: 0, streamSize: iq.fileBytes,
                                  expertsPerLayer: config.numExperts, expertStride: iq.blob.stride)
        let s = try PreadExpertStreamer(layout: layout, device: device, slotCount: slotCount,
                                        counters: ioCounters)
        streamers[layer] = s
        return s
    }

    /// The largest expert stride of any layer: what one early-read staging
    /// buffer must hold, since it serves every layer in turn. Layers differ.
    var maxExpertStride: UInt64 { iqExperts.layers.map(\.blob.stride).max() ?? 0 }

    /// The layer's i-quant blob layout.
    func iqBlob(layer: Int) -> Qwen4IQExpertBlob { iqExperts.layers[layer].blob }

    /// Clears every opened layer's cache counts (a new conversation).
    func expertContextDidReset() {
        streamerLock.lock()
        let opened = streamers.compactMap { $0 }
        streamerLock.unlock()
        for s in opened { s.contextDidReset() }
    }
}
