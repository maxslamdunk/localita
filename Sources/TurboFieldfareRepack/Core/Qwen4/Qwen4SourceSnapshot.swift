import Foundation
import TurboFieldfareFormat

/// One tensor of a Qwen4 MLX safetensors checkpoint. `offset` is absolute in
/// the shard file named `shard` (the name the index uses), so it serves a
/// local `pread` and a remote byte range alike.
struct Qwen4SourceTensor: Sendable, Hashable {
    let name: String
    let shard: String
    let dtype: String
    let shape: [UInt64]
    let offset: UInt64
    let size: UInt64
}

/// What the Qwen4 repack reads before it copies anything: the index, the
/// config and the text shards' headers. Vision and MTP tensors are dropped
/// here and never planned.
struct Qwen4SourceSnapshot {
    let metadata: IndexLoader.SourceMetadata
    let configData: Data
    let text: Qwen4TextConfigV1
    /// Every text tensor, by name.
    let tensors: [String: Qwen4SourceTensor]
    /// The shards that hold at least one text tensor, sorted by name.
    let shards: [String]
    let excludedTensorNames: [String]

    static let excludedPrefixes = [
        "mtp.", "model.mtp.", "language_model.mtp.",
        "vision_tower.", "model.vision_tower.", "model.visual.", "visual.",
    ]

    static func isExcluded(_ name: String) -> Bool {
        excludedPrefixes.contains { name.hasPrefix($0) }
    }

    /// The shards a repack needs: those listed for at least one tensor that
    /// is not excluded. A vision-only shard is never opened or fetched.
    static func textShards(metadata: IndexLoader.SourceMetadata) -> [String] {
        Set(metadata.weightMap.filter { !isExcluded($0.key) }.values).sorted()
    }

    /// Reads a checkpoint directory on this machine: `config.json`,
    /// `model.safetensors.index.json` and the text shards beside them.
    static func loadLocal(directory: String) throws -> Qwen4SourceSnapshot {
        let metadata = try IndexLoader.load(snapshotDir: directory)
        let headers = try textShards(metadata: metadata).map { shard in
            let path = (directory as NSString).appendingPathComponent(shard)
            let header = try Safetensors.parseHeader(path: path)
            return (shard, header)
        }
        return try make(metadata: metadata, shardHeaders: headers)
    }

    /// `shardHeaders` pairs each shard's index name with its parsed header.
    static func make(metadata: IndexLoader.SourceMetadata,
                     shardHeaders: [(shard: String, header: Safetensors.Header)]) throws -> Qwen4SourceSnapshot {
        let configData = try Posix.readBoundedData(metadata.configPath, maximumBytes: 4 * 1024 * 1024,
                                                   followCallerSymlink: true)
        let text: Qwen4TextConfigV1
        do { text = try Qwen4TextConfigV1(huggingFaceConfig: configData) }
        catch { throw RepackError.configJsonInvalid(path: metadata.configPath, detail: "\(error)") }

        var tensors: [String: Qwen4SourceTensor] = [:]
        var excluded: [String] = []
        let wanted = Set(textShards(metadata: metadata))
        for (shard, header) in shardHeaders {
            guard wanted.contains(shard) else { continue }
            for tensor in header.tensors {
                if isExcluded(tensor.name) {
                    excluded.append(tensor.name)
                    continue
                }
                guard metadata.weightMap[tensor.name] == shard else {
                    throw RepackError.indexJsonInvalid(
                        path: metadata.indexPath,
                        detail: "\(tensor.name) is in \(shard) but the index does not say so")
                }
                tensors[tensor.name] = Qwen4SourceTensor(
                    name: tensor.name, shard: shard, dtype: dtypeName(tensor.dtype),
                    shape: tensor.shape, offset: tensor.absoluteOffset, size: tensor.sizeBytes)
            }
        }
        for name in metadata.weightMap.keys.sorted() where !isExcluded(name) && tensors[name] == nil {
            throw RepackError.missingTensor(name: name)
        }
        let excludedNames = Set(excluded).union(metadata.weightMap.keys.filter(isExcluded))
        return Qwen4SourceSnapshot(metadata: metadata, configData: configData, text: text,
                                   tensors: tensors, shards: wanted.sorted(),
                                   excludedTensorNames: excludedNames.sorted())
    }

    static func dtypeName(_ dtype: SourceTensor.Dtype) -> String {
        switch dtype {
        case .u32: "U32"
        case .bf16: "BF16"
        case .fp16: "F16"
        case .fp32: "F32"
        }
    }

    /// Bits and group size for a quantized module (`X` of `X.weight`).
    func quantization(module: String) -> (bits: Int, groupSize: Int) {
        (IndexLoader.quantSpec(forTensor: module, meta: metadata).bits, metadata.baseGroupSize)
    }
}
