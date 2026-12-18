import Foundation

/// A GGUF file the 2.0 weights came from, at the manifest's revision.
package struct Qwen4SourceFileV2: Codable, Equatable, Sendable {
    package let file: String
    package let size: UInt64
    /// Where its tensor data starts (GGUF offsets are relative to this).
    package let dataOffset: UInt64

    package init(file: String, size: UInt64, dataOffset: UInt64) {
        self.file = file
        self.size = size
        self.dataOffset = dataOffset
    }
}

/// Where the small files in `tokenizer/` came from: not weights, so not
/// ISTA's GGUF (`docs/QWEN4_ISTA_MIGRATION.md`, 1d).
package struct Qwen4SmallFileSourceV2: Codable, Equatable, Sendable {
    package let repoID: String
    package let revision: String

    package init(repoID: String, revision: String) {
        self.repoID = repoID
        self.revision = revision
    }
}

/// `token_embd.bin`: the GGUF's `token_embd.weight`, BF16, `rows` rows of
/// `dim` values, row-major, byte for byte, no header and no padding. Read
/// with `pread`, one `rowBytes` row per token; never wrapped for the GPU.
package struct Qwen4EmbeddingV2: Codable, Equatable, Sendable {
    package let file: String
    package let type: Qwen4GGUFType
    package let rows: UInt64
    package let dim: UInt64
    package let rowBytes: UInt64
    package let size: UInt64

    package init(rows: UInt64, dim: UInt64) {
        self.file = Qwen4FormatV2.embeddingFile
        self.type = .bf16
        self.rows = rows
        self.dim = dim
        self.rowBytes = dim &* 2
        self.size = rows &* dim &* 2
    }

    package func validate() throws {
        guard file == Qwen4FormatV2.embeddingFile, type == .bf16, rows > 0, dim > 0,
              type.rowBytes(values: dim) == rowBytes,
              try gturboCheckedMultiply(rows, rowBytes, field: "manifest.embedding") == size else {
            throw GTurboFormatError.invalid(field: "manifest.embedding", reason: "expected BF16 rows × dim")
        }
    }
}

/// One n-gram table inside `ngram.bin`: `rows` rows from row `rowOffset`.
/// The GGUF pads each table to a multiple of 64 rows; the padding rows are
/// in the file and never addressed.
package struct Qwen4NgramHeadV2: Codable, Equatable, Sendable {
    package let head: Int
    package let rows: UInt64
    package let rowOffset: UInt64
    package let fileOffset: UInt64
    package let size: UInt64

    package init(head: Int, rows: UInt64, rowOffset: UInt64, rowBytes: UInt64) {
        self.head = head
        self.rows = rows
        self.rowOffset = rowOffset
        self.fileOffset = rowOffset &* rowBytes
        self.size = rows &* rowBytes
    }
}

/// `ngram.bin` in 2.0: the second GGUF split's one tensor,
/// `per_layer_token_embd.weight`, Q8_0, `totalRows` rows of `embeddingDim`
/// values, byte for byte (136 B a row at 128 values), no header and no
/// padding beyond the GGUF's own. Its SHA-256 is that of the tensor's byte
/// range in the GGUF.
package struct Qwen4NgramIndexV2: Codable, Equatable, Sendable {
    package let file: String
    package let type: Qwen4GGUFType
    /// The layer whose PLE block owns the tables (0-based).
    package let layer: Int
    package let embeddingDim: Int
    package let rowBytes: UInt64
    package let totalRows: UInt64
    package let fileSize: UInt64
    package let heads: [Qwen4NgramHeadV2]

    /// `rowsPerHead[h]` rows each, every table starting on a multiple of
    /// `headRowAlignment` rows, as the GGUF lays them out.
    package static func make(layer: Int, embeddingDim: Int, rowsPerHead: [UInt64],
                             headRowAlignment: UInt64 = 64, totalRows: UInt64) throws -> Qwen4NgramIndexV2 {
        let type = Qwen4GGUFType.q8_0
        guard let rowBytes = type.rowBytes(values: UInt64(max(embeddingDim, 0))), headRowAlignment > 0 else {
            throw GTurboFormatError.invalid(field: "ngram", reason: "rows do not fill Q8_0 blocks")
        }
        var heads: [Qwen4NgramHeadV2] = []
        var row: UInt64 = 0
        for (head, rows) in rowsPerHead.enumerated() {
            heads.append(Qwen4NgramHeadV2(head: head, rows: rows, rowOffset: row, rowBytes: rowBytes))
            row = try gturboCheckedAdd(row, rows, field: "ngram.heads[\(head)]")
            row = (row + headRowAlignment - 1) / headRowAlignment * headRowAlignment
        }
        let index = Qwen4NgramIndexV2(
            file: Qwen4FormatV2.ngramFile, type: type, layer: layer, embeddingDim: embeddingDim,
            rowBytes: rowBytes, totalRows: totalRows,
            fileSize: try gturboCheckedMultiply(totalRows, rowBytes, field: "ngram.fileSize"), heads: heads)
        try index.validate()
        return index
    }

    package func rowOffset(head: Int, row: UInt64) -> UInt64? {
        guard heads.indices.contains(head), row < heads[head].rows else { return nil }
        return heads[head].fileOffset + row * rowBytes
    }

    package func validate() throws {
        func fail(_ reason: String) -> GTurboFormatError { .invalid(field: "manifest.ngram", reason: reason) }
        guard file == Qwen4FormatV2.ngramFile, type == .q8_0, layer >= 0, embeddingDim > 0,
              type.rowBytes(values: UInt64(embeddingDim)) == rowBytes,
              try gturboCheckedMultiply(totalRows, rowBytes, field: "manifest.ngram") == fileSize else {
            throw fail("expected Q8_0 rows of embeddingDim values, totalRows × rowBytes")
        }
        guard !heads.isEmpty else { throw fail("no heads") }
        var previousEnd: UInt64 = 0
        for (position, head) in heads.enumerated() {
            guard head.head == position, head.rows > 0, head.rowOffset >= previousEnd,
                  try gturboCheckedMultiply(head.rowOffset, rowBytes, field: "manifest.ngram") == head.fileOffset,
                  try gturboCheckedMultiply(head.rows, rowBytes, field: "manifest.ngram") == head.size else {
                throw fail("head \(position) is out of order, overlapping or mis-sized")
            }
            previousEnd = try gturboCheckedAdd(head.rowOffset, head.rows, field: "manifest.ngram")
            guard previousEnd <= totalRows else { throw fail("head \(position) past the end of the tensor") }
        }
    }
}

/// `manifest.json` of a `qwen4` `.gturbo`, version 2.0.
package struct Qwen4ManifestV2: Codable, Equatable, Sendable {
    package let magic: String
    package let format: String
    package let versionMajor: Int
    package let versionMinor: Int
    /// The repository the weights came from (ISTA's GGUF repo).
    package let modelID: String
    package let sourceRevision: String
    /// `sha256:<hex>` of the first split's header, bytes 0 up to its data
    /// offset: every tensor's name, type, shape and offset, so it names the
    /// source layout exactly.
    package let sourceSnapshotHash: String
    /// The GGUF splits, in split order.
    package let sources: [Qwen4SourceFileV2]
    package let smallFileSource: Qwen4SmallFileSourceV2
    package let text: Qwen4TextConfigV1
    package let embedding: Qwen4EmbeddingV2
    package let ngram: Qwen4NgramIndexV2
    /// Every file of the directory except `manifest.json`,
    /// `verified-install.json` and `packed_experts_iq/`, with its size and
    /// lowercase SHA-256.
    package let files: [String: GTurboManifestFileV1]

    package init(modelID: String, sourceRevision: String, sourceSnapshotHash: String,
                 sources: [Qwen4SourceFileV2], smallFileSource: Qwen4SmallFileSourceV2,
                 text: Qwen4TextConfigV1, embedding: Qwen4EmbeddingV2, ngram: Qwen4NgramIndexV2,
                 files: [String: GTurboManifestFileV1]) {
        self.magic = Qwen4FormatV2.magic
        self.format = Qwen4FormatV2.formatTag
        self.versionMajor = Qwen4FormatV2.versionMajor
        self.versionMinor = Qwen4FormatV2.versionMinor
        self.modelID = modelID
        self.sourceRevision = sourceRevision
        self.sourceSnapshotHash = sourceSnapshotHash
        self.sources = sources
        self.smallFileSource = smallFileSource
        self.text = text
        self.embedding = embedding
        self.ngram = ngram
        self.files = files
    }

    /// Paths that must be listed in `files`.
    package static var requiredFiles: [String] {
        [Qwen4FormatV2.residentWeightsFile, Qwen4FormatV2.residentIndexFile,
         Qwen4FormatV2.embeddingFile, Qwen4FormatV2.ngramFile]
            + Qwen4FormatV2.tokenizerFiles.map { "\(Qwen4FormatV2.tokenizerDirectory)/\($0)" }
    }
}

package enum Qwen4ManifestCodecV2 {
    package static func decode(_ data: Data) throws -> Qwen4ManifestV2 {
        let manifest: Qwen4ManifestV2
        do { manifest = try JSONDecoder().decode(Qwen4ManifestV2.self, from: data) }
        catch { throw GTurboFormatError.invalid(field: Qwen4FormatV2.manifestFile, reason: "\(error)") }
        try validate(manifest)
        return manifest
    }

    package static func encode(_ manifest: Qwen4ManifestV2) throws -> Data {
        try validate(manifest)
        return try qwen4EncodeCanonicalJSON(manifest, field: Qwen4FormatV2.manifestFile)
    }

    package static func validate(_ manifest: Qwen4ManifestV2) throws {
        guard manifest.magic == Qwen4FormatV2.magic else {
            throw GTurboFormatError.invalid(field: "manifest.magic", reason: "expected GTURBO")
        }
        guard manifest.format == Qwen4FormatV2.formatTag else {
            throw GTurboFormatError.invalid(field: "manifest.format", reason: "expected qwen4")
        }
        guard manifest.versionMajor == Qwen4FormatV2.versionMajor, manifest.versionMinor >= 0 else {
            throw GTurboFormatError.invalid(field: "manifest.version", reason: "unsupported version")
        }
        guard !manifest.modelID.isEmpty, !manifest.sourceRevision.isEmpty,
              manifest.sourceSnapshotHash.hasPrefix("sha256:"),
              Qwen4FormatV1.isLowercaseHexSHA256(String(manifest.sourceSnapshotHash.dropFirst(7))) else {
            throw GTurboFormatError.invalid(field: "manifest.source", reason: "empty ID or revision, or bad snapshot hash")
        }
        guard !manifest.sources.isEmpty,
              manifest.sources.allSatisfy({ !$0.file.isEmpty && $0.dataOffset < $0.size }),
              !manifest.smallFileSource.repoID.isEmpty, !manifest.smallFileSource.revision.isEmpty else {
            throw GTurboFormatError.invalid(field: "manifest.sources", reason: "missing or inconsistent")
        }
        let text = manifest.text
        try text.validate()
        let embedding = manifest.embedding
        try embedding.validate()
        guard embedding.rows == UInt64(text.vocabSize), embedding.dim == UInt64(text.hiddenSize) else {
            throw GTurboFormatError.invalid(field: "manifest.embedding", reason: "disagrees with the text config")
        }
        let ngram = manifest.ngram
        try ngram.validate()
        guard ngram.heads.count == text.ngramHeadCount,
              ngram.embeddingDim * ngram.heads.count == text.pleEmbedDim,
              ngram.layer == text.pleLayerIndex else {
            throw GTurboFormatError.invalid(field: "manifest.ngram", reason: "disagrees with the text config")
        }
        for (path, entry) in manifest.files {
            try GTurboPathValidator.validateRelativePath(path, field: "manifest.files.\(path)")
            let key = GTurboPathValidator.appleFilesystemKey(path)
            guard key != Qwen4FormatV2.manifestFile, key != Qwen4FormatV2.receiptFile,
                  !key.hasPrefix(Qwen4FormatV2.iqExpertsDirectory + "/"),
                  !key.hasPrefix(Qwen4FormatV1.packedExpertsDirectory + "/") else {
                throw GTurboFormatError.invalid(field: "manifest.files.\(path)", reason: "reserved or unlisted path")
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
        for path in Qwen4ManifestV2.requiredFiles where manifest.files[path] == nil {
            throw GTurboFormatError.invalid(field: "manifest.files.\(path)", reason: "missing")
        }
        guard manifest.files[Qwen4FormatV2.embeddingFile]?.size == embedding.size else {
            throw GTurboFormatError.invalid(field: "manifest.files.\(Qwen4FormatV2.embeddingFile)",
                                            reason: "size disagrees with the embedding")
        }
        guard manifest.files[Qwen4FormatV2.ngramFile]?.size == ngram.fileSize else {
            throw GTurboFormatError.invalid(field: "manifest.files.\(Qwen4FormatV2.ngramFile)",
                                            reason: "size disagrees with the n-gram index")
        }
    }

    /// Checks `resident_index.json` against the manifest.
    package static func crossValidate(manifest: Qwen4ManifestV2, residentIndex: Qwen4ResidentIndexV2) throws {
        guard manifest.files[Qwen4FormatV2.residentWeightsFile]?.size == residentIndex.size else {
            throw GTurboFormatError.invalid(field: "manifest.files.\(Qwen4FormatV2.residentWeightsFile)",
                                            reason: "size disagrees with resident_index.json")
        }
    }
}
