import Foundation

/// A tiny Qwen4 MLX checkpoint on disk: the real tensor names, dtypes and
/// shape structure (stacked `[experts, …]` routed tensors, 260-row merged
/// hyper-connection mix-down, 5-bit down projections, 4-bit n-gram tables),
/// with small dimensions. Every tensor's bytes are pseudo-random from its name.
struct Qwen4SyntheticCheckpoint {
    struct Tensor {
        let name: String
        let dtype: String
        let shape: [UInt64]
        let shard: String
        let data: Data
    }

    var numLayers = 2
    var hidden = 128
    var vocab = 64
    var hcCount = 4
    var hcLowRank = 256
    var experts = 4
    var moeIntermediate = 64
    var groupSize = 64
    var ngramRows: [UInt64] = [101, 103, 107, 109]
    var pleEmbedDim = 512
    /// Bits the config claims for the routed down projection; the tensors
    /// are always packed at 5.
    var configDownBits = 5

    static let shardA = "model-00001-of-00003.safetensors"
    static let shardB = "model-00002-of-00003.safetensors"
    static let shardC = "model-00003-of-00003.safetensors"
    static let visionShard = "model-vision.safetensors"
    static let tokenizerJSON = Data(#"{"model":{"type":"BPE"},"qwen4":true}"#.utf8)
    static let tokenizerConfigJSON = Data(#"{"tokenizer_class":"Qwen2Tokenizer"}"#.utf8)
    static let chatTemplate = Data("{% for m in messages %}{{ m.content }}{% endfor %}".utf8)

    private(set) var tensors: [Tensor] = []
    private(set) var quantModules: [String: Int] = [:]

    var excludedNames: [String] {
        tensors.filter { $0.name.hasPrefix("mtp.") || $0.name.hasPrefix("vision_tower.") }.map(\.name)
    }

    func tensor(_ name: String) -> Tensor { tensors.first { $0.name == name }! }

    /// Writes the checkpoint into `directory` (created) and returns the
    /// tensors written.
    mutating func write(to directory: String) throws {
        tensors = []
        quantModules = [:]
        let routedShardFor: (Int, String) -> String = { layer, projection in
            layer == 0 ? Self.shardA : (projection == "gate_proj" ? Self.shardB : Self.shardC)
        }
        quantized("model.embed_tokens", rows: [UInt64(vocab)], inputs: hidden, bits: 8, shard: Self.shardA)
        for layer in 0..<numLayers {
            let prefix = "model.layers.\(layer)"
            let shard = layer == 0 ? Self.shardA : Self.shardB
            let streams = hcCount * hidden
            for block in ["attn_hyper_connection", "mlp_hyper_connection"] {
                // Rows 0..<lowRank are the mix-down, the last hcCount rows the merged inject.
                quantized("\(prefix).\(block).input_mix_weight_down",
                          rows: [UInt64(hcLowRank + hcCount)], inputs: streams, bits: 8,
                          shard: block == "attn_hyper_connection" && layer == 1 ? Self.shardC : shard)
                quantized("\(prefix).\(block).input_mix_weight_up",
                          rows: [UInt64(streams)], inputs: hcLowRank, bits: 8, shard: shard)
                plain("\(prefix).\(block).hc_norm.weight", "BF16", [UInt64(streams)], shard)
            }
            if layer % 2 == 0 {
                plain("\(prefix).linear_attn.A_log", "BF16", [4], shard)
                plain("\(prefix).linear_attn.conv1d.weight", "BF16", [32, 4, 1], shard)
                quantized("\(prefix).linear_attn.in_proj_qkv", rows: [64], inputs: hidden, bits: 8, shard: shard)
            } else {
                plain("\(prefix).self_attn.q_norm.weight", "BF16", [32], shard)
                quantized("\(prefix).self_attn.q_proj", rows: [256], inputs: hidden, bits: 8, shard: shard)
            }
            plain("\(prefix).mlp.gate.weight", "BF16", [UInt64(experts), UInt64(hidden)], shard)
            quantized("\(prefix).mlp.shared_expert.down_proj", rows: [UInt64(hidden)],
                      inputs: moeIntermediate, bits: 8, shard: shard)
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                let isDown = projection == "down_proj"
                quantized("\(prefix).mlp.switch_mlp.\(projection)",
                          rows: [UInt64(experts), UInt64(isDown ? hidden : moeIntermediate)],
                          inputs: isDown ? moeIntermediate : hidden, bits: isDown ? 5 : 4,
                          configBits: isDown ? configDownBits : 4,
                          shard: routedShardFor(layer, projection))
            }
        }
        let pleLayer = 1
        for (head, rows) in ngramRows.enumerated() {
            quantized("model.layers.\(pleLayer).ple.ple_embedding.ngram_embedding.\(head)",
                      rows: [rows], inputs: pleEmbedDim / ngramRows.count, bits: 4,
                      shard: head < 2 ? Self.shardA : Self.shardB)
        }
        plain("model.layers.\(pleLayer).ple.norm_key.weight", "BF16", [UInt64(pleEmbedDim)], Self.shardB)
        quantized("model.layers.\(pleLayer).ple.key_proj", rows: [UInt64(hcCount * hidden)],
                  inputs: pleEmbedDim, bits: 8, shard: Self.shardB)
        quantized("model.hyper_connection_mixer.input_mix_weight_down", rows: [UInt64(hcLowRank)],
                  inputs: hcCount * hidden, bits: 8, shard: Self.shardC)
        plain("model.hyper_connection_mixer.hc_norm.weight", "BF16", [UInt64(hcCount * hidden)], Self.shardC)
        quantized("lm_head", rows: [UInt64(vocab)], inputs: hidden, bits: 8, shard: Self.shardC)
        plain("mtp.layers.0.input_layernorm.weight", "BF16", [UInt64(hidden)], Self.shardA)
        plain("vision_tower.blocks.0.attn.qkv.weight", "BF16", [16, 8], Self.visionShard)

        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        for shard in [Self.shardA, Self.shardB, Self.shardC, Self.visionShard] {
            try writeShard(shard, tensors: tensors.filter { $0.shard == shard }, directory: directory)
        }
        let weightMap = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0.shard) })
        try json(["metadata": ["total_size": tensors.reduce(0) { $0 + $1.data.count }],
                  "weight_map": weightMap], to: directory, "model.safetensors.index.json")
        try json(config(), to: directory, "config.json")
        try Self.tokenizerJSON.write(to: URL(fileURLWithPath: directory + "/tokenizer.json"))
        try Self.tokenizerConfigJSON.write(to: URL(fileURLWithPath: directory + "/tokenizer_config.json"))
        try Self.chatTemplate.write(to: URL(fileURLWithPath: directory + "/chat_template.jinja"))
    }

    /// Every file a fake Hugging Face server should serve.
    static func remoteFiles(directory: String) throws -> [String: Data] {
        var files: [String: Data] = [:]
        for name in try FileManager.default.contentsOfDirectory(atPath: directory) {
            files[name] = try Data(contentsOf: URL(fileURLWithPath: directory + "/" + name))
        }
        return files
    }

    private mutating func plain(_ name: String, _ dtype: String, _ shape: [UInt64], _ shard: String) {
        let bytes = shape.reduce(1, *) * (dtype == "U32" || dtype == "F32" ? 4 : 2)
        tensors.append(Tensor(name: name, dtype: dtype, shape: shape, shard: shard,
                              data: Self.bytes(seed: name, count: Int(bytes))))
    }

    private mutating func quantized(_ module: String, rows: [UInt64], inputs: Int, bits: Int,
                                    configBits: Int? = nil, shard: String) {
        plain("\(module).weight", "U32", rows + [UInt64(inputs * bits / 32)], shard)
        plain("\(module).scales", "BF16", rows + [UInt64(inputs / groupSize)], shard)
        plain("\(module).biases", "BF16", rows + [UInt64(inputs / groupSize)], shard)
        quantModules[module] = configBits ?? bits
    }

    private func writeShard(_ shard: String, tensors: [Tensor], directory: String) throws {
        var header: [String: Any] = ["__metadata__": ["format": "mlx"]]
        var offset = 0
        // Reverse name order, so source order differs from name order.
        let ordered = tensors.sorted { $0.name > $1.name }
        for tensor in ordered {
            header[tensor.name] = ["dtype": tensor.dtype, "shape": tensor.shape.map(Int.init),
                                   "data_offsets": [offset, offset + tensor.data.count]]
            offset += tensor.data.count
        }
        var headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while headerData.count % 8 != 0 { headerData.append(0x20) }
        var file = Data()
        var length = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
        file.append(headerData)
        for tensor in ordered { file.append(tensor.data) }
        try file.write(to: URL(fileURLWithPath: directory + "/" + shard))
    }

    private func config() -> [String: Any] {
        var quantization: [String: Any] = ["group_size": groupSize, "bits": 4, "mode": "affine"]
        for (module, bits) in quantModules {
            quantization[module] = ["group_size": groupSize, "bits": bits, "mode": "affine"]
        }
        let layerTypes = (0..<numLayers).map { $0 % 2 == 0 ? "linear_attention" : "full_attention" }
        let text: [String: Any] = [
            "num_hidden_layers": numLayers, "hidden_size": hidden, "vocab_size": vocab,
            "layer_types": layerTypes, "full_attention_interval": 2,
            "hc_count": hcCount, "hc_lowrank": hcLowRank,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
            "partial_rotary_factor": 0.25,
            "rope_parameters": ["rope_theta": 10_000_000, "partial_rotary_factor": 0.25],
            "output_gate_type": "sigmoid", "attention_bias": false,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "num_experts": experts, "num_experts_per_tok": 2,
            "moe_intermediate_size": moeIntermediate, "shared_expert_intermediate_size": moeIntermediate,
            "hidden_act": "silu", "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
            "bos_token_id": 60, "eos_token_id": 60,
            "ple_layer_ids": [2], "ple_embed_dim": pleEmbedDim, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": ngramRows.count / 2, "ngram_vocab_size_base": 100,
            "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 16,
            "indexer_n_heads": 4, "indexer_kv_heads": 1,
        ]
        return ["model_type": "qwen4_moe", "eos_token_id": [62, 60], "tie_word_embeddings": false,
                "quantization": quantization, "quantization_config": quantization, "text_config": text]
    }

    private func json(_ object: Any, to directory: String, _ name: String) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: URL(fileURLWithPath: directory + "/" + name))
    }

    static func bytes(seed: String, count: Int) -> Data {
        var state = seed.utf8.reduce(UInt64(0xcbf2_9ce4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 }
        var bytes = [UInt8](repeating: 0, count: count)
        for index in 0..<count {
            if index % 8 == 0 {
                state &+= 0x9E37_79B9_7F4A_7C15
            }
            var z = state &+ UInt64(index / 8)
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            bytes[index] = UInt8(truncatingIfNeeded: z >> UInt64((index % 8) * 8))
        }
        let data = Data(bytes)
        return data
    }
}
