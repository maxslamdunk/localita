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
/// - Routed experts stream from `packed_experts/layer_XX.bin` through one
///   `PreadExpertStreamer` per layer, opened on first use.
/// - `ngram.bin` is read with `pread` (`Qwen4NGramTable`).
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
    let manifest: Qwen4ManifestV1
    let config: Qwen4TextConfigV1
    let resident: ResidentBuffer
    /// Byte offset in `model_weights.bin` where `resident` starts.
    let residentStart: UInt64
    /// Set when the embedding table's weight bytes are outside `resident`.
    let embeddingRows: Qwen4EmbeddingRows?
    let ngram: Qwen4NGramTable
    let slotCount: Int
    /// Routed experts in i-quant form, read instead of `packed_experts/` when set.
    let iqExperts: Qwen4IQExpertSet?
    private let tensors: [String: Qwen4ResidentTensorV1]
    private let device: MTLDevice
    private let streamerLock = NSLock()
    private var streamers: [PreadExpertStreamer?]
    /// Every layer's routed-expert reads, summed.
    let ioCounters = ExpertIOCounters()

    static let embeddingWeightName = "model.embed_tokens.weight"

    /// `embeddingOnGPU` keeps the embedding table in the resident buffer, as
    /// before 2026-12-05; it is there for A/B runs.
    ///
    /// `iqExpertsDirectory` names a directory inside `directory` holding the
    /// routed experts in i-quant form (`Qwen4IQExpertSet`); the affine
    /// `packed_experts/` are then not read.
    ///
    /// `slotsAsAffineMemory` reads `slotCount` as a memory budget counted in
    /// affine slots: on the i-quant experts the model then takes as many slots
    /// as fit in that memory (`iqSlots(sameMemoryAs:…)`). It changes nothing
    /// on the affine experts.
    init(directory: URL, context: MetalContext, slotCount: Int, embeddingOnGPU: Bool = false,
         iqExpertsDirectory: String? = nil, slotsAsAffineMemory: Bool = false) throws {
        precondition(slotCount >= Qwen4RoutedExperts.maxSlots, "need at least 8 expert slots per layer")
        self.directory = directory
        self.device = context.device

        let manifestURL = directory.appendingPathComponent(Qwen4FormatV1.manifestFile)
        let manifestData = try Self.readSmallFile(manifestURL, maximumBytes: 16 * 1024 * 1024)
        guard try Qwen4FormatDetection.detect(manifestData: manifestData) == .qwen4 else {
            throw LoadError.notQwen4("manifest has no qwen4 format tag")
        }
        let manifest = try Qwen4ManifestCodec.decode(manifestData)
        try Qwen4ManifestCodec.validate(manifest)
        self.manifest = manifest
        self.config = manifest.text

        let indexURL = directory.appendingPathComponent(Qwen4FormatV1.residentIndexFile)
        let indexData = try Self.readSmallFile(indexURL, maximumBytes: Int(Qwen4ResidentIndexCodec.maxBytes))
        let index = try Qwen4ResidentIndexCodec.decode(indexData)
        let tensors = index.byName()
        self.tensors = tensors
        let weightsURL = directory.appendingPathComponent(Qwen4FormatV1.residentWeightsFile)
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

        guard manifest.experts.expertStride == UInt64(Qwen4ExpertLayout.stride()) else {
            throw LoadError.unexpected("expert stride \(manifest.experts.expertStride), runtime expects \(Qwen4ExpertLayout.stride())")
        }
        if let name = iqExpertsDirectory {
            guard !name.isEmpty, !name.contains("/"), !name.hasPrefix(".") else {
                throw LoadError.unexpected("IQ experts directory \(name)")
            }
            self.iqExperts = try Qwen4IQExpertSet(
                directory: directory.appendingPathComponent(name, isDirectory: true),
                numLayers: manifest.experts.numLayers, expertsPerLayer: manifest.experts.expertsPerLayer,
                hiddenSize: Qwen4ExpertLayout.hidden, intermediateSize: Qwen4ExpertLayout.intermediate)
        } else {
            self.iqExperts = nil
        }
        if slotsAsAffineMemory, let iq = iqExperts {
            self.slotCount = min(Self.iqSlots(sameMemoryAs: slotCount, numLayers: manifest.experts.numLayers,
                                              affineStride: manifest.experts.expertStride,
                                              iqStrideSum: iq.strideSum),
                                 manifest.experts.expertsPerLayer)
        } else {
            self.slotCount = slotCount
        }
        self.streamers = Array(repeating: nil, count: manifest.experts.numLayers)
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
        guard let t = tensors[name] else { throw LoadError.missingTensor(name) }
        guard t.offset >= residentStart else {
            throw LoadError.unexpected("\(name) lies before the resident buffer")
        }
        return Tensor(buffer: resident.buffer, offset: Int(t.offset - residentStart), size: Int(t.size),
                      shape: t.shape)
    }

    func hasTensor(_ name: String) -> Bool { tensors[name] != nil }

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
        let experts = manifest.experts
        let layout: StreamLayout
        if let iq = iqExperts?.layers[layer] {
            layout = StreamLayout(path: iq.path, streamOffset: 0, streamSize: iq.fileBytes,
                                  expertsPerLayer: experts.expertsPerLayer, expertStride: iq.blob.stride)
        } else {
            let path = directory.appendingPathComponent(Qwen4FormatV1.layerFilePath(layer)).path
            layout = StreamLayout(path: path, streamOffset: 0,
                                  streamSize: experts.layerFileSize,
                                  expertsPerLayer: experts.expertsPerLayer,
                                  expertStride: experts.expertStride)
        }
        let s = try PreadExpertStreamer(layout: layout, device: device, slotCount: slotCount,
                                        counters: ioCounters)
        streamers[layer] = s
        return s
    }

    /// The largest expert stride of any layer: what one early-read staging
    /// buffer must hold, since it serves every layer in turn. One stride on
    /// the affine experts; on the i-quant experts layers differ.
    var maxExpertStride: UInt64 {
        iqExperts.map { $0.layers.map(\.blob.stride).max() ?? 0 } ?? manifest.experts.expertStride
    }

    /// The layer's i-quant blob layout, or nil on the affine experts.
    func iqBlob(layer: Int) -> Qwen4IQExpertBlob? { iqExperts?.layers[layer].blob }

    /// Clears every opened layer's cache counts (a new conversation).
    func expertContextDidReset() {
        streamerLock.lock()
        let opened = streamers.compactMap { $0 }
        streamerLock.unlock()
        for s in opened { s.contextDidReset() }
    }
}
