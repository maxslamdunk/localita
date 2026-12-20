import Foundation
import Metal
import TurboFieldfareFormat

/// An installed Qwen4 `.gturbo` directory of format 2.0 (ISTA's GGUF,
/// docs/QWEN4_ISTA_MIGRATION.md), opened for the runtime
/// (docs/QWEN4_PORT.md, "On-disk layout").
///
/// - `model_weights.bin` is mmapped read-only, whole, into one `MTLBuffer`
///   (`ResidentBuffer`). Every resident tensor keeps its GGUF type and name
///   (`blk.N.…`), found through `resident_index.json` (`ggufMatrix`,
///   `vector`).
/// - The embedding is `token_embd.bin`, BF16 rows read with `pread`
///   (`embeddingRows`).
/// - Routed experts stream from `packed_experts_iq/layer_XX.bin`, ISTA's
///   i-quant build (`Qwen4IQExpertSet`), through one `PreadExpertStreamer`
///   per layer, opened on first use.
/// - `ngram.bin` rows are GGUF Q8_0, 136 B, at the manifest's offsets, read
///   with `pread` (`Qwen4NGramTable`).
///
/// A format 1.x folder (unsloth's MLX build, the install before 2.0) is refused
/// with `LoadError.formatVersion1`: the app updates it in place
/// (`Qwen4ISTAInstall`). Nothing here copies a tensor into the heap.
final class Qwen4Model: @unchecked Sendable {
    /// A tensor inside the resident buffer.
    struct Tensor {
        let buffer: MTLBuffer
        let offset: Int
        let size: Int
        let shape: [UInt64]
    }

    /// A GGUF-typed matrix, `rows × columns`, row-major, read by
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

    enum LoadError: Error, CustomStringConvertible {
        case notQwen4(String)
        /// A format 1.x install: the runtime no longer reads it.
        case formatVersion1
        case missingTensor(String)
        case unexpected(String)

        var description: String {
            switch self {
            case .notQwen4(let detail): return "not a Qwen4 model directory: \(detail)"
            case .formatVersion1: return "Qwen4 format 1.x: update the model"
            case .missingTensor(let name): return "resident tensor missing: \(name)"
            case .unexpected(let detail): return "unexpected Qwen4 model layout: \(detail)"
            }
        }
    }

    let directory: URL
    /// The manifest's `sourceSnapshotHash`: keys the bundled next-layer guess.
    let sourceSnapshotHash: String?
    let config: Qwen4TextConfigV1
    let resident: ResidentBuffer
    /// `token_embd.bin`, BF16 rows.
    let embeddingRows: Qwen4EmbeddingRows
    let ngram: Qwen4NGramTable
    let slotCount: Int
    /// The routed experts, in i-quant form.
    let iqExperts: Qwen4IQExpertSet
    private let tensors: [String: Qwen4ResidentTensorV2]
    private let device: MTLDevice
    private let streamerLock = NSLock()
    private var streamers: [PreadExpertStreamer?]
    /// Every layer's routed-expert reads, summed.
    let ioCounters = ExpertIOCounters()

    /// `slotsAsSettingMemory` reads `slotCount` as the app's slot setting,
    /// a memory budget in units of `settingSlotBytes`: the model then takes
    /// as many i-quant slots as fit in that memory (`iqSlots(settingSlots:…)`).
    init(directory: URL, context: MetalContext, slotCount: Int, slotsAsSettingMemory: Bool = false) throws {
        precondition(slotCount >= Qwen4RoutedExpertsIQ.maxSlots, "need at least 8 expert slots per layer")
        self.directory = directory
        self.device = context.device

        let manifestURL = directory.appendingPathComponent(Qwen4FormatV1.manifestFile)
        let manifestData = try Self.readSmallFile(manifestURL, maximumBytes: 16 * 1024 * 1024)
        guard try Qwen4FormatDetection.detect(manifestData: manifestData) == .qwen4 else {
            throw LoadError.notQwen4("manifest has no qwen4 format tag")
        }
        let weightsURL = directory.appendingPathComponent(Qwen4FormatV1.residentWeightsFile)
        let indexURL = directory.appendingPathComponent(Qwen4FormatV1.residentIndexFile)
        switch try Qwen4FormatDetection.versionMajor(manifestData: manifestData) {
        case Qwen4FormatV2.versionMajor: break
        case Qwen4FormatV1.versionMajor: throw LoadError.formatVersion1
        case let major: throw LoadError.unexpected("format \(major).x, which this build does not read")
        }
        let manifest = try Qwen4ManifestCodecV2.decode(manifestData)
        let indexData = try Self.readSmallFile(indexURL, maximumBytes: Int(Qwen4ResidentIndexCodecV2.maxBytes))
        let index = try Qwen4ResidentIndexCodecV2.decode(indexData)
        try Qwen4ManifestCodecV2.crossValidate(manifest: manifest, residentIndex: index)
        self.sourceSnapshotHash = manifest.sourceSnapshotHash
        self.config = manifest.text
        self.tensors = index.byName()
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
        guard ngramIndex.type == .q8_0, ngramIndex.rowBytes == UInt64(Qwen4NGramTable.rowBytes) else {
            throw LoadError.unexpected("ngram rows are \(ngramIndex.type.rawValue), \(ngramIndex.rowBytes) B")
        }
        let heads = ngramIndex.heads.sorted { $0.head < $1.head }
        // Head h's table starts at the manifest's fileOffset (rowOffset × 136),
        // read as given, never recomputed.
        self.ngram = try Qwen4NGramTable(
            url: directory.appendingPathComponent(ngramIndex.file),
            headSizes: heads.map(\.rows),
            headByteOffsets: heads.map { Int($0.fileOffset) })

        let iqDirectory = directory.appendingPathComponent(Self.iqExpertsDirectory, isDirectory: true)
        guard FileManager.default.fileExists(
            atPath: iqDirectory.appendingPathComponent(Qwen4IQExpertSet.layoutFile).path) else {
            throw LoadError.unexpected("its experts (\(Self.iqExpertsDirectory)) are not installed")
        }
        let iq = try Qwen4IQExpertSet(
            directory: iqDirectory, numLayers: config.numLayers, expertsPerLayer: config.numExperts,
            hiddenSize: Qwen4ExpertLayout.hidden, intermediateSize: Qwen4ExpertLayout.intermediate)
        self.iqExperts = iq
        if slotsAsSettingMemory {
            self.slotCount = min(Self.iqSlots(settingSlots: slotCount, numLayers: config.numLayers,
                                              settingSlotBytes: Self.settingSlotBytes,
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
        var done = 0
        while done < total, !isCancelled() {
            let n = pread(fd, scratch, min(chunk, total - done), off_t(done))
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

    /// The memory one unit of the app's slot setting stands for, per layer:
    /// one expert as the MLX affine build stored it (4-bit gate/up, 5-bit
    /// down, 1,900,544 B). That build is gone, but the setting kept its
    /// unit, so each setting value keeps the memory it always had.
    static let settingSlotBytes: UInt64 = 1_900_544

    /// How many i-quant slots per layer fit in the memory of `settingSlots`
    /// setting units per layer, never fewer than `settingSlots`. Slot buffers
    /// are page-rounded strides, and both kinds are already page multiples.
    /// On ISTA's IQ3_XXS build: 16 → 25, 24 → 38.
    static func iqSlots(settingSlots: Int, numLayers: Int, settingSlotBytes: UInt64,
                        iqStrideSum: UInt64) -> Int {
        guard iqStrideSum > 0 else { return settingSlots }
        let fit = UInt64(settingSlots) * UInt64(numLayers) * settingSlotBytes / iqStrideSum
        return max(settingSlots, Int(fit))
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
        return Tensor(buffer: resident.buffer, offset: Int(t.offset), size: Int(t.size), shape: t.shape)
    }

    func hasTensor(_ name: String) -> Bool { tensors[name] != nil }

    /// A GGUF-typed matrix, checked against `expected` (its shape,
    /// [rows, columns]) and, when given, the allowed types.
    func ggufMatrix(_ name: String, shape expected: [Int], types: Set<Qwen4GGUFTensorType>? = nil) throws -> GGUFMatrix {
        guard let entry = tensors[name] else { throw LoadError.missingTensor(name) }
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

    /// A small tensor read as is by a fused kernel (norm weights,
    /// `ssm_a`, `dt_bias`, conv weights), checked for type and element count.
    func vector(_ name: String, type expected: Qwen4GGUFType, count: Int) throws -> Tensor {
        guard let entry = tensors[name] else { throw LoadError.missingTensor(name) }
        guard entry.type == expected, Int(entry.shape.reduce(1, *)) == count else {
            throw LoadError.unexpected("\(name) is \(entry.type.rawValue) \(entry.shape), expected \(expected.rawValue) × \(count)")
        }
        return try tensor(name)
    }

    /// Every resident tensor name, for load-time coverage checks.
    var residentTensorNames: [String] { Array(tensors.keys) }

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
