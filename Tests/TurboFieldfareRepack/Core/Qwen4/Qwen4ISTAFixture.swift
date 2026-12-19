import CryptoKit
import Foundation
@testable import TurboFieldfareRepackCore

/// A tiny two-split "ISTA GGUF" for the 2.0 installer: real GGUF v3 headers
/// (with key-value metadata to skip), tensors of every resident type, the
/// three F32 families that are narrowed, tensors the install leaves out
/// (routed experts, the MTP layer, `nextn.*`), and the n-gram tensor alone in
/// split 2. The expected output files are built here independently of the
/// installer's plan.
struct Qwen4ISTAFixture {
    struct Tensor {
        let name: String
        let dims: [UInt64]
        let type: UInt32
        let data: Data
    }

    static let split1 = "ista-00001-of-00002.gguf"
    static let split2 = "ngram/ista-ngram.gguf"
    static let alignment = 32

    var lowBitsInRouter = false

    static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func bytes(_ seed: String, _ count: Int) -> Data {
        Qwen4SyntheticCheckpoint.bytes(seed: seed, count: count)
    }

    /// F32 values whose low halves are zero: BF16 values widened.
    static func widenedBF16(_ seed: String, values: Int, dirtyAt: Int? = nil) -> Data {
        let high = bytes(seed, values * 2)
        var out = Data(capacity: values * 4)
        for index in 0..<values {
            out.append(contentsOf: [index == dirtyAt ? 1 : 0, 0, high[index * 2], high[index * 2 + 1]])
        }
        return out
    }

    /// Split 1 in header order; data is written in the reverse order, so
    /// source order differs from header order.
    func split1Tensors() -> [Tensor] {
        [
            Tensor(name: "token_embd.weight", dims: [64, 16], type: 30, data: Self.bytes("embd", 2048)),
            Tensor(name: "blk.0.attn_norm.weight", dims: [64], type: 0, data: Self.bytes("norm0", 256)),
            Tensor(name: "blk.0.ffn_gate_inp.weight", dims: [64, 4], type: 0,
                   data: Self.widenedBF16("router", values: 256, dirtyAt: lowBitsInRouter ? 77 : nil)),
            Tensor(name: "blk.0.ffn_gate_inp_shexp.weight", dims: [64], type: 0,
                   data: Self.widenedBF16("shexp-gate", values: 64)),
            Tensor(name: "blk.0.ssm_conv1d.weight", dims: [4, 32], type: 0,
                   data: Self.widenedBF16("conv", values: 128)),
            Tensor(name: "blk.0.ssm_a", dims: [8], type: 0, data: Self.bytes("ssm-a", 32)),
            Tensor(name: "blk.0.ffn_gate_exps.weight", dims: [256, 4, 2], type: 18, data: Self.bytes("exps", 784)),
            Tensor(name: "blk.1.attn_q.weight", dims: [64, 8], type: 8, data: Self.bytes("q", 544)),
            Tensor(name: "blk.1.ffn_down_shexp.weight", dims: [256, 4], type: 12, data: Self.bytes("down", 576)),
            Tensor(name: "blk.1.attn_k.weight", dims: [256, 2], type: 13, data: Self.bytes("k", 352)),
            Tensor(name: "blk.1.attn_v.weight", dims: [256, 2], type: 23, data: Self.bytes("v", 272)),
            Tensor(name: "blk.2.attn_norm.weight", dims: [64], type: 0, data: Self.bytes("mtp", 256)),
            Tensor(name: "nextn.eh_proj.weight", dims: [64], type: 0, data: Self.bytes("nextn", 256)),
            Tensor(name: "output.weight", dims: [256, 16], type: 14, data: Self.bytes("output", 3360)),
            Tensor(name: "output_norm.weight", dims: [64], type: 0, data: Self.bytes("onorm", 256)),
        ]
    }

    /// Two n-gram tables of 101 and 103 rows (the primes from 100), packed,
    /// then non-zero rows up to a multiple of 512, as the shipped GGUF has:
    /// 512 rows of 32 Q8_0 values.
    func split2Tensors() -> [Tensor] {
        var data = Data()
        data.append(Self.bytes("ngram-0", 101 * 34)); data.append(Self.bytes("ngram-1", 103 * 34))
        data.append(Self.bytes("ngram-tail", 308 * 34))
        return [Tensor(name: "per_layer_token_embd.weight", dims: [32, 512], type: 8, data: data)]
    }

    /// A GGUF v3 file, its data offset, and each tensor's absolute offset.
    static func gguf(_ tensors: [Tensor]) -> (file: Data, dataOffset: Int, offsets: [String: Int]) {
        var header = Data("GGUF".utf8)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { header.append(contentsOf: $0) } }
        func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { header.append(contentsOf: $0) } }
        func string(_ s: String) { u64(UInt64(s.utf8.count)); header.append(contentsOf: Array(s.utf8)) }
        u32(3); u64(UInt64(tensors.count)); u64(4)
        string("general.architecture"); u32(8); string("qwen4moe")
        string("tokenizer.ggml.tokens"); u32(9); u32(8); u64(3); string("a"); string("bc"); string("<|x|>")
        string("qwen4moe.rope.freq_base"); u32(6); u32(Float(1e7).bitPattern)
        string("general.alignment"); u32(4); u32(UInt32(alignment))
        // Data in reverse header order, each tensor 32-aligned.
        var relative: [String: Int] = [:]
        var cursor = 0
        for tensor in tensors.reversed() {
            relative[tensor.name] = cursor
            cursor = (cursor + tensor.data.count + alignment - 1) / alignment * alignment
        }
        for tensor in tensors {
            string(tensor.name); u32(UInt32(tensor.dims.count))
            for dim in tensor.dims { u64(dim) }
            u32(tensor.type); u64(UInt64(relative[tensor.name]!))
        }
        let dataOffset = (header.count + alignment - 1) / alignment * alignment
        var file = header + Data(count: dataOffset - header.count)
        for tensor in tensors.reversed() {
            file.append(tensor.data)
            file.append(Data(count: (alignment - file.count % alignment) % alignment))
        }
        return (file, dataOffset, relative.mapValues { $0 + dataOffset })
    }

    static let residentTypes: Set<UInt32> = [0, 8, 12, 13, 14, 23, 30]

    /// `model_weights.bin` as the spec says, built without the plan.
    func expectedWeights() -> Data {
        let (_, _, offsets) = Self.gguf(split1Tensors())
        let resident = split1Tensors().filter {
            $0.name != "token_embd.weight" && !$0.name.contains("_exps.") && !$0.name.hasPrefix("nextn.")
                && !$0.name.hasPrefix("blk.2.")
        }.sorted { offsets[$0.name]! < offsets[$1.name]! }
        var out = Data()
        for tensor in resident {
            out.append(Data(count: (16_384 - out.count % 16_384) % 16_384))
            let narrow = tensor.type == 0 && [".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight",
                                              ".ssm_conv1d.weight"].contains { tensor.name.hasSuffix($0) }
            if narrow {
                let src = [UInt8](tensor.data)
                out.append(contentsOf: stride(from: 0, to: src.count, by: 4).flatMap { [src[$0 + 2], src[$0 + 3]] })
            } else {
                out.append(tensor.data)
            }
        }
        out.append(Data(count: (16_384 - out.count % 16_384) % 16_384))
        return out
    }

    func expectedOutputs() -> [String: Data] {
        ["model_weights.bin": expectedWeights(),
         "token_embd.bin": split1Tensors()[0].data,
         "ngram.bin": split2Tensors()[0].data]
    }

    static let smallFiles: [String: Data] = [
        "tokenizer.json": Qwen4SyntheticCheckpoint.tokenizerJSON,
        "tokenizer_config.json": Qwen4SyntheticCheckpoint.tokenizerConfigJSON,
        "chat_template.jinja": Qwen4SyntheticCheckpoint.chatTemplate,
        "config.json": config(),
        "generation_config.json": Data(#"{"temperature":0.7}"#.utf8),
    ]

    static func config() -> Data {
        let text: [String: Any] = [
            "num_hidden_layers": 2, "hidden_size": 64, "vocab_size": 16,
            "layer_types": ["linear_attention", "full_attention"], "full_attention_interval": 2,
            "hc_count": 4, "hc_lowrank": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
            "partial_rotary_factor": 0.25, "rope_parameters": ["rope_theta": 10_000_000, "partial_rotary_factor": 0.25],
            "output_gate_type": "sigmoid", "attention_bias": false,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
            "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64, "hidden_act": "silu", "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "bos_token_id": 1, "eos_token_id": 1,
            "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 1, "ngram_vocab_size_base": 100,
            "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 16,
            "indexer_n_heads": 4, "indexer_kv_heads": 1,
        ]
        let root: [String: Any] = ["model_type": "qwen4_moe", "eos_token_id": [2, 1], "tie_word_embeddings": false,
                                   "text_config": text]
        return try! JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
    }

    /// The fake Hugging Face files: both splits, the small files, and the
    /// i-quant experts' GGUF.
    func remoteFiles() -> [String: Data] {
        var files = Self.smallFiles
        files[Self.split1] = Self.gguf(split1Tensors()).file
        files[Self.split2] = Self.gguf(split2Tensors()).file
        files[Qwen4IQExpertInstallTests.file] = Qwen4IQExpertInstallTests.gguf
        return files
    }

    /// The pins for this fixture; `outputs` may override a hash.
    func source(outputHash: [String: String] = [:]) -> Qwen4ISTASource {
        let one = Self.gguf(split1Tensors()), two = Self.gguf(split2Tensors())
        let expected = expectedOutputs()
        let outputs = ["model_weights.bin", "token_embd.bin", "ngram.bin"].map {
            Qwen4ISTASource.PinnedFile(path: $0, size: UInt64(expected[$0]!.count),
                                       sha256: outputHash[$0] ?? Self.sha256(expected[$0]!))
        }
        return Qwen4ISTASource(
            repoID: "test/ista", revision: FakeHFURLProtocol.commit,
            splits: [.init(file: Self.split1, size: UInt64(one.file.count), dataOffset: UInt64(one.dataOffset)),
                     .init(file: Self.split2, size: UInt64(two.file.count), dataOffset: UInt64(two.dataOffset))],
            headerSHA256: Self.sha256(one.file.prefix(one.dataOffset)),
            smallFileRepoID: "test/unsloth", smallFileRevision: FakeHFURLProtocol.commit,
            smallFiles: Qwen4FormatV2Names.tokenizerFiles.map {
                .init(path: $0, size: UInt64(Self.smallFiles[$0]!.count), sha256: Self.sha256(Self.smallFiles[$0]!))
            },
            outputs: outputs)
    }
}

enum Qwen4FormatV2Names {
    static let tokenizerFiles = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                 "config.json", "generation_config.json"]
}
