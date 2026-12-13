import Foundation

/// One n-gram table in `ngram.bin`: `rows` records of `recordBytes` each,
/// starting at `fileOffset` (16 KB aligned). Row `r` is at
/// `fileOffset + r * recordBytes`.
package struct Qwen4NgramHeadV1: Codable, Equatable, Sendable {
    package let head: Int
    package let rows: UInt64
    package let fileOffset: UInt64
    package let size: UInt64

    package init(head: Int, rows: UInt64, fileOffset: UInt64, size: UInt64) {
        self.head = head
        self.rows = rows
        self.fileOffset = fileOffset
        self.size = size
    }
}

/// The index of `ngram.bin`. Each record is one source row relaid byte for
/// byte: `weightBytes` of packed `U32` words, then the row's `BF16` scales,
/// then its `BF16` biases (72 B at the shipped 128-wide, 4-bit, group-64
/// rows: 64 | 4 | 4).
package struct Qwen4NgramIndexV1: Codable, Equatable, Sendable {
    package let file: String
    /// The layer whose PLE block owns the tables (layer index, 0-based).
    package let layer: Int
    package let embeddingDim: Int
    package let bits: Int
    package let groupSize: Int
    package let scaleDType: String
    package let recordBytes: UInt64
    package let weightOffset: UInt64
    package let weightBytes: UInt64
    package let scalesOffset: UInt64
    package let scalesBytes: UInt64
    package let biasesOffset: UInt64
    package let biasesBytes: UInt64
    package let fileSize: UInt64
    package let heads: [Qwen4NgramHeadV1]

    package static func make(layer: Int, embeddingDim: Int, bits: Int, groupSize: Int,
                             rowsPerHead: [UInt64]) throws -> Qwen4NgramIndexV1 {
        guard embeddingDim > 0, groupSize > 0, embeddingDim % groupSize == 0,
              (1...8).contains(bits), (embeddingDim * bits) % 32 == 0 else {
            throw GTurboFormatError.invalid(field: "ngram", reason: "row does not pack into words and groups")
        }
        let weightBytes = UInt64(embeddingDim * bits / 8)
        let groupBytes = UInt64(embeddingDim / groupSize * 2)
        let recordBytes = weightBytes + 2 * groupBytes
        var heads: [Qwen4NgramHeadV1] = []
        var cursor: UInt64 = 0
        for (head, rows) in rowsPerHead.enumerated() {
            let size = try gturboCheckedMultiply(rows, recordBytes, field: "ngram.heads[\(head)]")
            heads.append(Qwen4NgramHeadV1(head: head, rows: rows, fileOffset: cursor, size: size))
            cursor = try Qwen4FormatV1.alignUp(
                gturboCheckedAdd(cursor, size, field: "ngram.heads[\(head)]"), field: "ngram.fileSize")
        }
        let index = Qwen4NgramIndexV1(
            file: Qwen4FormatV1.ngramFile, layer: layer, embeddingDim: embeddingDim,
            bits: bits, groupSize: groupSize, scaleDType: "BF16",
            recordBytes: recordBytes,
            weightOffset: 0, weightBytes: weightBytes,
            scalesOffset: weightBytes, scalesBytes: groupBytes,
            biasesOffset: weightBytes + groupBytes, biasesBytes: groupBytes,
            fileSize: cursor, heads: heads)
        try index.validate()
        return index
    }

    package func recordOffset(head: Int, row: UInt64) -> UInt64? {
        guard heads.indices.contains(head), row < heads[head].rows else { return nil }
        return heads[head].fileOffset + row * recordBytes
    }

    package func validate() throws {
        func fail(_ reason: String) -> GTurboFormatError { .invalid(field: "manifest.ngram", reason: reason) }
        guard file == Qwen4FormatV1.ngramFile, layer >= 0, embeddingDim > 0,
              groupSize > 0, embeddingDim % groupSize == 0,
              (1...8).contains(bits), scaleDType == "BF16" else {
            throw fail("invalid table parameters")
        }
        let groupBytes = UInt64(embeddingDim / groupSize * 2)
        guard weightOffset == 0, weightBytes == UInt64(embeddingDim * bits / 8),
              (embeddingDim * bits) % 32 == 0,
              scalesOffset == weightBytes, scalesBytes == groupBytes,
              biasesOffset == scalesOffset + scalesBytes, biasesBytes == groupBytes,
              recordBytes == biasesOffset + biasesBytes, recordBytes % 4 == 0 else {
            throw fail("record layout must be weights | scales | biases, word aligned")
        }
        guard !heads.isEmpty, fileSize % Qwen4FormatV1.alignmentBytes == 0 else {
            throw fail("no heads or unaligned file size")
        }
        var previousEnd: UInt64 = 0
        for (position, head) in heads.enumerated() {
            guard head.head == position, head.rows > 0,
                  head.fileOffset % Qwen4FormatV1.alignmentBytes == 0,
                  head.fileOffset >= previousEnd,
                  try gturboCheckedMultiply(head.rows, recordBytes, field: "ngram.heads") == head.size else {
                throw fail("head \(position) is out of order, unaligned or mis-sized")
            }
            previousEnd = try gturboCheckedAdd(head.fileOffset, head.size, field: "ngram.heads")
            guard previousEnd <= fileSize else { throw fail("head \(position) past the end of the file") }
        }
    }
}

/// Quantization shared by every quantized tensor: affine, BF16 scales and
/// biases. Per-tensor bits are in `resident_index.json`, `layout.json` and
/// `ngram`.
package struct Qwen4QuantizationV1: Codable, Equatable, Sendable {
    package let mode: String
    package let groupSize: Int
    package let scaleDType: String
    package let biasDType: String

    package init(mode: String = "affine", groupSize: Int,
                 scaleDType: String = "BF16", biasDType: String = "BF16") {
        self.mode = mode
        self.groupSize = groupSize
        self.scaleDType = scaleDType
        self.biasDType = biasDType
    }
}

/// The affine routed-expert files of a version 1.0 install, duplicated from
/// `layout.json` so the manifest alone sizes them. Since 1.1 the repack no
/// longer writes them: the runtime reads the i-quant experts in
/// `packed_experts_iq/`, which carry their own layout file and hashes.
package struct Qwen4ExpertsV1: Codable, Equatable, Sendable {
    package let numLayers: Int
    package let expertsPerLayer: Int
    package let expertStride: UInt64
    package let hiddenSize: Int
    package let intermediateSize: Int
    package let gateUpBits: Int
    package let downBits: Int
    package let groupSize: Int

    package init(numLayers: Int, expertsPerLayer: Int, expertStride: UInt64,
                 hiddenSize: Int, intermediateSize: Int,
                 gateUpBits: Int, downBits: Int, groupSize: Int) {
        self.numLayers = numLayers
        self.expertsPerLayer = expertsPerLayer
        self.expertStride = expertStride
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.gateUpBits = gateUpBits
        self.downBits = downBits
        self.groupSize = groupSize
    }

    package func parts() throws -> [Qwen4ExpertBlobPartV1] {
        try Qwen4ExpertBlobV1.parts(hiddenSize: hiddenSize, intermediateSize: intermediateSize,
                                    gateUpBits: gateUpBits, downBits: downBits,
                                    groupSize: groupSize)
    }

    package var layerFileSize: UInt64 { UInt64(expertsPerLayer) * expertStride }
}

/// `manifest.json` of a `qwen4` `.gturbo`.
package struct Qwen4ManifestV1: Codable, Equatable, Sendable {
    package let magic: String
    package let format: String
    package let versionMajor: Int
    package let versionMinor: Int
    package let modelID: String
    package let sourceRevision: String?
    /// `sha256:<hex>` of the source's `model.safetensors.index.json`.
    package let sourceSnapshotHash: String?
    package let text: Qwen4TextConfigV1
    package let quantization: Qwen4QuantizationV1
    /// Nil since version 1.1 (see `Qwen4ExpertsV1`).
    package let experts: Qwen4ExpertsV1?
    package let ngram: Qwen4NgramIndexV1
    /// Every file of the directory except `manifest.json` and
    /// `verified-install.json`, with its size and lowercase SHA-256.
    package let files: [String: GTurboManifestFileV1]

    package init(modelID: String, sourceRevision: String?, sourceSnapshotHash: String?,
                 text: Qwen4TextConfigV1, quantization: Qwen4QuantizationV1,
                 experts: Qwen4ExpertsV1?, ngram: Qwen4NgramIndexV1,
                 files: [String: GTurboManifestFileV1]) {
        self.magic = Qwen4FormatV1.magic
        self.format = Qwen4FormatV1.formatTag
        self.versionMajor = Qwen4FormatV1.versionMajor
        self.versionMinor = experts == nil ? Qwen4FormatV1.versionMinor : 0
        self.modelID = modelID
        self.sourceRevision = sourceRevision
        self.sourceSnapshotHash = sourceSnapshotHash
        self.text = text
        self.quantization = quantization
        self.experts = experts
        self.ngram = ngram
        self.files = files
    }

    /// Paths that must be listed in `files`.
    package var requiredFiles: [String] {
        [Qwen4FormatV1.residentWeightsFile, Qwen4FormatV1.residentIndexFile, Qwen4FormatV1.ngramFile]
            + Self.affineExpertFiles(experts)
            + Qwen4FormatV1.requiredTokenizerFiles.map { "\(Qwen4FormatV1.tokenizerDirectory)/\($0)" }
    }

    /// The affine expert files `experts` describes: none when nil.
    package static func affineExpertFiles(_ experts: Qwen4ExpertsV1?) -> [String] {
        guard let experts else { return [] }
        return [Qwen4FormatV1.layoutFile] + (0..<experts.numLayers).map(Qwen4FormatV1.layerFilePath)
    }

    /// This manifest without the affine experts: what a 1.0 install becomes
    /// once they are removed.
    package func removingAffineExperts() -> Qwen4ManifestV1 {
        Qwen4ManifestV1(modelID: modelID, sourceRevision: sourceRevision,
                        sourceSnapshotHash: sourceSnapshotHash, text: text, quantization: quantization,
                        experts: nil, ngram: ngram,
                        files: files.filter { !$0.key.hasPrefix(Qwen4FormatV1.packedExpertsDirectory + "/") })
    }
}

package enum Qwen4ManifestCodec {
    package static func decode(_ data: Data) throws -> Qwen4ManifestV1 {
        let manifest: Qwen4ManifestV1
        do { manifest = try JSONDecoder().decode(Qwen4ManifestV1.self, from: data) }
        catch { throw GTurboFormatError.invalid(field: Qwen4FormatV1.manifestFile, reason: "\(error)") }
        try validate(manifest)
        return manifest
    }

    package static func encode(_ manifest: Qwen4ManifestV1) throws -> Data {
        try validate(manifest)
        return try qwen4EncodeCanonicalJSON(manifest, field: Qwen4FormatV1.manifestFile)
    }

    package static func validate(_ manifest: Qwen4ManifestV1) throws {
        guard manifest.magic == Qwen4FormatV1.magic else {
            throw GTurboFormatError.invalid(field: "manifest.magic", reason: "expected GTURBO")
        }
        guard manifest.format == Qwen4FormatV1.formatTag else {
            throw GTurboFormatError.invalid(field: "manifest.format", reason: "expected qwen4")
        }
        guard manifest.versionMajor == Qwen4FormatV1.versionMajor, manifest.versionMinor >= 0 else {
            throw GTurboFormatError.invalid(field: "manifest.version", reason: "unsupported version")
        }
        guard !manifest.modelID.isEmpty else {
            throw GTurboFormatError.invalid(field: "manifest.modelID", reason: "empty")
        }
        let text = manifest.text
        try text.validate()
        let quant = manifest.quantization
        guard quant.mode == "affine", quant.groupSize > 0,
              quant.scaleDType == "BF16", quant.biasDType == "BF16" else {
            throw GTurboFormatError.invalid(field: "manifest.quantization", reason: "expected affine BF16")
        }
        if let experts = manifest.experts {
            guard experts.numLayers == text.numLayers,
                  experts.expertsPerLayer == text.numExperts,
                  experts.hiddenSize == text.hiddenSize,
                  experts.intermediateSize == text.moeIntermediateSize,
                  experts.groupSize == quant.groupSize,
                  experts.expertStride == (try Qwen4ExpertBlobV1.stride(experts.parts())) else {
                throw GTurboFormatError.invalid(field: "manifest.experts",
                                                reason: "disagrees with the text config or the blob layout")
            }
        }
        let ngram = manifest.ngram
        try ngram.validate()
        guard ngram.heads.count == text.ngramHeadCount,
              ngram.embeddingDim * ngram.heads.count == text.pleEmbedDim,
              ngram.layer == text.pleLayerIndex,
              ngram.groupSize == quant.groupSize else {
            throw GTurboFormatError.invalid(field: "manifest.ngram", reason: "disagrees with the text config")
        }
        for (path, entry) in manifest.files {
            try GTurboPathValidator.validateRelativePath(path, field: "manifest.files.\(path)")
            let key = GTurboPathValidator.appleFilesystemKey(path)
            guard key != Qwen4FormatV1.manifestFile, key != "verified-install.json" else {
                throw GTurboFormatError.invalid(field: "manifest.files.\(path)", reason: "reserved filename")
            }
            guard Qwen4FormatV1.isLowercaseHexSHA256(entry.sha256) else {
                throw GTurboFormatError.invalid(field: "manifest.files.\(path).sha256",
                                                reason: "expected 64 lowercase hexadecimal characters")
            }
        }
        let keys = manifest.files.keys.map(GTurboPathValidator.appleFilesystemKey)
        guard Set(keys).count == keys.count else {
            throw GTurboFormatError.invalid(field: "manifest.files", reason: "filesystem-equivalent duplicate path")
        }
        for path in manifest.requiredFiles where manifest.files[path] == nil {
            throw GTurboFormatError.invalid(field: "manifest.files.\(path)", reason: "missing")
        }
        if let experts = manifest.experts {
            for layer in 0..<experts.numLayers
                where manifest.files[Qwen4FormatV1.layerFilePath(layer)]?.size != experts.layerFileSize {
                throw GTurboFormatError.invalid(field: "manifest.files.\(Qwen4FormatV1.layerFilePath(layer))",
                                                reason: "size is not expertsPerLayer * expertStride")
            }
        } else if manifest.versionMinor < 1
                    || manifest.files.keys.contains(where: { $0.hasPrefix(Qwen4FormatV1.packedExpertsDirectory + "/") }) {
            throw GTurboFormatError.invalid(field: "manifest.experts",
                                            reason: "missing in a 1.0 manifest, or packed_experts listed without it")
        }
        guard manifest.files[Qwen4FormatV1.ngramFile]?.size == ngram.fileSize else {
            throw GTurboFormatError.invalid(field: "manifest.files.\(Qwen4FormatV1.ngramFile)",
                                            reason: "size disagrees with the n-gram index")
        }
    }

    /// Checks `resident_index.json` against the manifest.
    package static func crossValidate(manifest: Qwen4ManifestV1,
                                      residentIndex: Qwen4ResidentIndexV1) throws {
        guard manifest.files[Qwen4FormatV1.residentWeightsFile]?.size == residentIndex.size else {
            throw GTurboFormatError.invalid(field: "manifest.files.\(Qwen4FormatV1.residentWeightsFile)",
                                            reason: "size disagrees with resident_index.json")
        }
    }
}
