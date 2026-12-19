import Foundation
import Testing
@testable import TurboFieldfareFormat

/// The `qwen4` `.gturbo` 2.0 wire contract: GGUF block sizes, the resident
/// index, the n-gram index and the manifest, against the shipped model's
/// numbers where they are known.
@Suite struct Qwen4FormatV2Tests {
    static let sha = String(repeating: "cd", count: 32)
    static let totalNgramRows: UInt64 = 160_003_584

    static func ngram() throws -> Qwen4NgramIndexV2 {
        try Qwen4NgramIndexV2.make(layer: 1, embeddingDim: 128, rowsPerHead: Qwen4FormatFixture.shippedRows(),
                                   totalRows: totalNgramRows)
    }

    static func index() -> Qwen4ResidentIndexV2 {
        Qwen4ResidentIndexV2(size: 49_152, tensors: [
            Qwen4ResidentTensorV2(name: "blk.0.attn_norm.weight", type: .f32, shape: [2048], offset: 0, size: 8192),
            Qwen4ResidentTensorV2(name: "blk.0.attn_qkv_gate.weight", type: .q8_0, shape: [96, 256],
                                  offset: 16_384, size: 26_112),
        ])
    }

    static func manifest(mutate: (inout [String: GTurboManifestFileV1]) -> Void = { _ in },
                         ngram: Qwen4NgramIndexV2? = nil,
                         embeddingRows: UInt64 = 248_320) throws -> Qwen4ManifestV2 {
        let text = try Qwen4TextConfigV1(huggingFaceConfig: Qwen4FormatFixture.shippedConfig())
        let ngram = try ngram ?? Self.ngram()
        let embedding = Qwen4EmbeddingV2(rows: embeddingRows, dim: 2048)
        var files: [String: GTurboManifestFileV1] = [
            "model_weights.bin": .init(size: 49_152, sha256: sha),
            "resident_index.json": .init(size: 2_000, sha256: sha),
            "token_embd.bin": .init(size: embedding.size, sha256: sha),
            "ngram.bin": .init(size: ngram.fileSize, sha256: sha),
        ]
        for name in Qwen4FormatV2.tokenizerFiles { files["tokenizer/\(name)"] = .init(size: 10, sha256: sha) }
        mutate(&files)
        return Qwen4ManifestV2(
            modelID: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
            sourceRevision: "44ffdcf79f095f919c39039aec829d7591813fe9", sourceSnapshotHash: "sha256:" + sha,
            sources: [Qwen4SourceFileV2(file: "a.gguf", size: 15_537_914_144, dataOffset: 11_006_752),
                      Qwen4SourceFileV2(file: "ngram/b.gguf", size: 21_760_487_616, dataOffset: 192)],
            smallFileSource: Qwen4SmallFileSourceV2(repoID: "unsloth/Qwen4-35B-A3B-MLX-4bit",
                                                    revision: "f8a506500fc92edbc677b9155bf561745b85d942"),
            text: text, embedding: embedding, ngram: ngram, files: files)
    }

    @Test func blockSizesAreGGMLs() throws {
        #expect(Qwen4GGUFType.q8_0.rowBytes(values: 128) == 136)
        #expect(Qwen4GGUFType.q4_K.rowBytes(values: 256) == 144)
        #expect(Qwen4GGUFType.q5_K.rowBytes(values: 256) == 176)
        #expect(Qwen4GGUFType.q6_K.rowBytes(values: 256) == 210)
        #expect(Qwen4GGUFType.iq4_XS.rowBytes(values: 512) == 272)
        #expect(Qwen4GGUFType.bf16.rowBytes(values: 2048) == 4096)
        #expect(Qwen4GGUFType.q8_0.rowBytes(values: 100) == nil)
        #expect(Qwen4GGUFType.q4_K.rowBytes(values: 128) == nil)
        // The shipped embedding, BF16 [248320, 2048].
        #expect(try Qwen4GGUFType.bf16.byteCount(shape: [248_320, 2048], field: "t") == 1_017_118_720)
        #expect(throws: GTurboFormatError.self) { try Qwen4GGUFType.q8_0.byteCount(shape: [4, 0], field: "t") }
        for type in Qwen4GGUFType.allCases { #expect(Qwen4GGUFType(ggmlTypeID: type.ggmlTypeID) == type) }
        #expect(Qwen4GGUFType(ggmlTypeID: 18) == nil)  // IQ3_XXS: experts only
        #expect([Qwen4GGUFType.f32, .q8_0, .q4_K, .q5_K, .q6_K, .iq4_XS, .bf16].map(\.ggmlTypeID)
                == [0, 8, 12, 13, 14, 23, 30])
    }

    @Test func ngramHeadsArePackedFromRowZero() throws {
        let ngram = try Self.ngram()
        #expect(ngram.rowBytes == 136)
        #expect(ngram.fileSize == 21_760_487_424)
        #expect(ngram.heads.count == 16)
        #expect(ngram.heads[0].rowOffset == 0)
        // Checked against unsloth's tables (ngram-check.log).
        #expect(ngram.heads[1].rowOffset == 10_000_019)
        #expect(ngram.heads[1].fileOffset == 10_000_019 * 136)
        #expect(ngram.heads[15].rowOffset == 150_002_747)
        let last = ngram.heads[15]
        #expect(last.rowOffset + last.rows == 160_003_086)
        #expect(ngram.rowOffset(head: 1, row: 2) == (10_000_019 + 2) * 136)
        #expect(ngram.rowOffset(head: 0, row: 10_000_019) == nil)
        #expect(ngram.rowOffset(head: 16, row: 0) == nil)
        #expect(throws: GTurboFormatError.self) {
            _ = try Qwen4NgramIndexV2.make(layer: 1, embeddingDim: 128,
                                           rowsPerHead: Qwen4FormatFixture.shippedRows(),
                                           totalRows: 160_003_085)
        }
        #expect(throws: GTurboFormatError.self) {
            _ = try Qwen4NgramIndexV2.make(layer: 1, embeddingDim: 100, rowsPerHead: [10], totalRows: 64)
        }
    }

    @Test func residentIndexRoundTripsAndRejectsBadRanges() throws {
        let index = Self.index()
        let decoded = try Qwen4ResidentIndexCodecV2.decode(try Qwen4ResidentIndexCodecV2.encode(index))
        #expect(decoded == index)
        #expect(decoded.tensor(named: "blk.0.attn_qkv_gate.weight")?.rows == 96)
        #expect(decoded.tensor(named: "blk.0.attn_qkv_gate.weight")?.rowBytes == 272)

        func rejects(_ tensors: [Qwen4ResidentTensorV2], size: UInt64 = 49_152) {
            #expect(throws: GTurboFormatError.self) {
                try Qwen4ResidentIndexCodecV2.validate(Qwen4ResidentIndexV2(size: size, tensors: tensors))
            }
        }
        let a = index.tensors[0], b = index.tensors[1]
        rejects([a, b], size: 65_536)                                           // size past the last end
        rejects([b, a])                                                         // unsorted
        rejects([a, Qwen4ResidentTensorV2(name: b.name, type: b.type, shape: b.shape, offset: 100, size: b.size)])
        rejects([a, Qwen4ResidentTensorV2(name: b.name, type: b.type, shape: b.shape, offset: 0, size: b.size)])
        rejects([a, Qwen4ResidentTensorV2(name: b.name, type: b.type, shape: b.shape, offset: b.offset,
                                          size: b.size + 1)])
        rejects([a, Qwen4ResidentTensorV2(name: a.name, type: b.type, shape: b.shape, offset: b.offset,
                                          size: b.size)])                       // duplicate
        rejects([a, Qwen4ResidentTensorV2(name: "token_embd.weight", type: b.type, shape: b.shape,
                                          offset: b.offset, size: b.size)])     // the embedding
        rejects([a, Qwen4ResidentTensorV2(name: b.name, type: b.type, shape: b.shape, offset: b.offset,
                                          size: b.size, sourceType: .f32)])     // Q8_0 is never narrowed
        // A narrowed F32 is BF16-sized.
        try Qwen4ResidentIndexCodecV2.validate(Qwen4ResidentIndexV2(size: 16_384, tensors: [
            Qwen4ResidentTensorV2(name: "blk.0.ssm_conv1d.weight", type: .bf16, shape: [1024, 4], offset: 0,
                                  size: 8192, sourceType: .f32),
        ]))
    }

    @Test func manifestRoundTripsAndVersion1Refuses() throws {
        let manifest = try Self.manifest()
        let data = try Qwen4ManifestCodecV2.encode(manifest)
        #expect(try Qwen4ManifestCodecV2.decode(data) == manifest)
        #expect(try Qwen4FormatDetection.versionMajor(manifestData: data) == 2)
        #expect(try Qwen4FormatDetection.detect(manifestData: data) == .qwen4)
        // The version 1 codec, which the shipped runtime reads with, refuses it.
        #expect(throws: GTurboFormatError.self) { _ = try Qwen4ManifestCodec.decode(data) }
        // And the version 2 codec refuses a version 1 manifest.
        let v1 = try Qwen4ManifestCodec.encode(try Qwen4FormatFixture.manifest())
        #expect(try Qwen4FormatDetection.versionMajor(manifestData: v1) == 1)
        #expect(throws: GTurboFormatError.self) { _ = try Qwen4ManifestCodecV2.decode(v1) }

        let index = Qwen4ResidentIndexV2(size: 49_152, tensors: Self.index().tensors)
        try Qwen4ManifestCodecV2.crossValidate(manifest: manifest, residentIndex: index)
        #expect(throws: GTurboFormatError.self) {
            try Qwen4ManifestCodecV2.crossValidate(
                manifest: try Self.manifest { $0["model_weights.bin"] = .init(size: 16_384, sha256: Self.sha) },
                residentIndex: index)
        }
    }

    @Test func manifestRejectsInconsistentFiles() throws {
        func rejects(_ build: () throws -> Qwen4ManifestV2) {
            #expect(throws: GTurboFormatError.self) { try Qwen4ManifestCodecV2.validate(try build()) }
        }
        rejects { try Self.manifest { $0["tokenizer/generation_config.json"] = nil } }
        rejects { try Self.manifest { $0["token_embd.bin"] = .init(size: 1, sha256: Self.sha) } }
        rejects { try Self.manifest { $0["ngram.bin"] = .init(size: 1, sha256: Self.sha) } }
        rejects { try Self.manifest { $0["packed_experts_iq/layer_00.bin"] = .init(size: 1, sha256: Self.sha) } }
        rejects { try Self.manifest { $0["verified-install.json"] = .init(size: 1, sha256: Self.sha) } }
        rejects { try Self.manifest { $0["../x"] = .init(size: 1, sha256: Self.sha) } }
        rejects { try Self.manifest { $0["model_weights.bin"] = .init(size: 49_152, sha256: "AB") } }
        rejects { try Self.manifest(embeddingRows: 1000) }
        rejects {
            try Self.manifest(ngram: try Qwen4NgramIndexV2.make(
                layer: 0, embeddingDim: 128, rowsPerHead: Qwen4FormatFixture.shippedRows(),
                totalRows: Self.totalNgramRows))
        }
    }
}
