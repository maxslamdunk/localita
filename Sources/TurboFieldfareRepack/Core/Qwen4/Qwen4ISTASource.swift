import Foundation

/// Where a Qwen4 `.gturbo` 2.0 comes from, and what each file built from it
/// must hash to: ISTA's GGUF on Hugging Face at a pinned commit (both
/// splits), plus the small tokenizer and config files from the pinned
/// unsloth revision they have always come from.
///
/// The output hashes were computed by an independent Python relayout of
/// the same spec, streaming the source ranges through SHA-256
/// (`results/validation-results-2026-12-18-qwen4-ista-install/`).
public struct Qwen4ISTASource: Sendable {
    public struct Split: Sendable, Equatable {
        public let file: String
        public let size: UInt64
        public let dataOffset: UInt64

        public init(file: String, size: UInt64, dataOffset: UInt64) {
            self.file = file
            self.size = size
            self.dataOffset = dataOffset
        }
    }

    public struct PinnedFile: Sendable, Equatable {
        public let path: String
        public let size: UInt64
        public let sha256: String

        public init(path: String, size: UInt64, sha256: String) {
            self.path = path
            self.size = size
            self.sha256 = sha256
        }
    }

    public let repoID: String
    public let revision: String
    /// Split 1 (every tensor but the n-gram tables), then split 2 (the
    /// n-gram tensor).
    public let splits: [Split]
    /// SHA-256 of split 1's bytes `0..<dataOffset`: its whole header.
    public let headerSHA256: String
    public let smallFileRepoID: String
    public let smallFileRevision: String
    /// The files of `tokenizer/`, by name.
    public let smallFiles: [PinnedFile]
    /// `model_weights.bin`, `token_embd.bin`, `ngram.bin`, in write order.
    public let outputs: [PinnedFile]

    public init(repoID: String, revision: String, splits: [Split], headerSHA256: String,
                smallFileRepoID: String, smallFileRevision: String, smallFiles: [PinnedFile],
                outputs: [PinnedFile]) {
        self.repoID = repoID
        self.revision = revision
        self.splits = splits
        self.headerSHA256 = headerSHA256
        self.smallFileRepoID = smallFileRepoID
        self.smallFileRevision = smallFileRevision
        self.smallFiles = smallFiles
        self.outputs = outputs
    }

    /// ISTA's GSQ-RCO IQ3_XXS Qwen4 at the revision the expert install
    /// already pins (`Qwen4IQExpertTable`).
    public static let pinned = Qwen4ISTASource(
        repoID: Qwen4IQExpertTable.repoID,
        revision: Qwen4IQExpertTable.revision,
        splits: [
            Split(file: Qwen4IQExpertTable.file, size: Qwen4IQExpertTable.ggufBytes, dataOffset: 11_006_752),
            Split(file: "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", size: 21_760_487_616, dataOffset: 192),
        ],
        headerSHA256: "c6cae00e0cb7e9beeebf26ef4a2594c0a865d6f9049b4c458a2c7b61900a0645",
        smallFileRepoID: Qwen4SupportedSource.unslothRepoID,
        smallFileRevision: Qwen4SupportedSource.unslothRevision,
        smallFiles: [
            PinnedFile(path: "tokenizer.json", size: 19_989_317,
                       sha256: "56ca6598031f546fdcc96fe408ca07831404490b236b4b4c82c7e3e0f8bd8308"),
            PinnedFile(path: "tokenizer_config.json", size: 2_679,
                       sha256: "735c2ffaa43a7a16faa800778ed933b21f5166a046e3739910ad53dd116102fb"),
            PinnedFile(path: "chat_template.jinja", size: 11_373,
                       sha256: "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"),
            PinnedFile(path: "config.json", size: 151_076,
                       sha256: "e4a5ebceb7b280fb0764719db5306e6fcd6ef6f77da5a93f02de6dc91b781322"),
            PinnedFile(path: "generation_config.json", size: 201,
                       sha256: "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
        ],
        outputs: [
            PinnedFile(path: "model_weights.bin", size: 1_873_690_624,
                       sha256: "e78bd805cd7e196daeff3552440d4cc86c66f643fb4bcbe9942148c100f2b6d2"),
            PinnedFile(path: "token_embd.bin", size: 1_017_118_720,
                       sha256: "41b6777e2a8fa54ce5ba8b9884b61841a76184cc5d9e5c68cbc62f4036f53bb2"),
            PinnedFile(path: "ngram.bin", size: 21_760_487_424,
                       sha256: "3d2a20b504be4f7fe9369e7b22da6a1634496acac504553609aeea327a0d9fa7"),
        ])

    /// The three weight files, summed.
    public var outputBytes: UInt64 { outputs.reduce(0) { $0 + $1.size } }
    public var smallFileBytes: UInt64 { smallFiles.reduce(0) { $0 + $1.size } }

    public func output(_ path: String) -> PinnedFile? { outputs.first { $0.path == path } }
}
