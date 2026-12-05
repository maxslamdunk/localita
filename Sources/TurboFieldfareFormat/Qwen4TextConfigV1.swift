import Foundation

/// The text-model fields of a Qwen4 checkpoint's `config.json`
/// (`text_config`), as the runtime needs them. Stored in `manifest.json`
/// under `text`.
package struct Qwen4TextConfigV1: Codable, Equatable, Sendable {
    package var numLayers: Int
    package var hiddenSize: Int
    package var vocabSize: Int
    /// `linear_attention` or `full_attention`, one per layer.
    package var layerTypes: [String]
    package var fullAttentionInterval: Int

    /// `hc_count`: residual streams carried per token.
    package var hyperConnectionCount: Int
    /// `hc_lowrank`: rows of the mix-down projection (without the inject rows).
    package var hyperConnectionLowRank: Int

    package var numAttentionHeads: Int
    package var numKeyValueHeads: Int
    package var headDim: Int
    package var partialRotaryFactor: Double
    package var ropeTheta: Double
    package var outputGateType: String
    package var attentionBias: Bool

    package var linearNumKeyHeads: Int
    package var linearNumValueHeads: Int
    package var linearKeyHeadDim: Int
    package var linearValueHeadDim: Int
    package var linearConvKernelDim: Int

    package var numExperts: Int
    package var numExpertsPerToken: Int
    package var moeIntermediateSize: Int
    package var sharedExpertIntermediateSize: Int

    package var hiddenAct: String
    package var rmsNormEps: Double
    package var tieWordEmbeddings: Bool
    package var maxPositionEmbeddings: Int

    package var bosTokenID: Int?
    /// `text_config.eos_token_id`.
    package var eosTokenID: Int
    /// The top-level `eos_token_id` list, when the config has one; generation
    /// stops on any of these.
    package var generationEosTokenIDs: [Int]

    /// `ple_layer_ids` as the config writes them (1-based: `[2]` is layer index 1).
    package var pleLayerIDs: [Int]
    package var pleEmbedDim: Int
    package var pleConvKernelSize: Int
    package var ngramSize: Int
    package var headsPerNgram: Int
    package var ngramVocabSizeBase: Int
    /// The n-gram hash seed. `config.json` does not carry it; the reference
    /// default is 1234.
    package var ngramSeed: Int

    package var indexerBudget: Int
    package var indexerCompressRatio: Int
    package var indexerHeadDim: Int
    package var indexerNumHeads: Int
    package var indexerNumKVHeads: Int

    package static let defaultNgramSeed = 1234

    /// Number of n-gram heads: `(ngramSize - 1) * headsPerNgram`.
    package var ngramHeadCount: Int { (ngramSize - 1) * headsPerNgram }

    /// The layer index that holds the PLE block (`ple_layer_ids[0] - 1`).
    package var pleLayerIndex: Int? { pleLayerIDs.first.map { $0 - 1 } }

    /// Parses a Hugging Face `config.json` (the multimodal wrapper with a
    /// `text_config`, or a text-only config at the top level).
    package init(huggingFaceConfig data: Data) throws {
        let root: [String: Any]
        do {
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw GTurboFormatError.invalid(field: "config.json", reason: "not a JSON object")
            }
            root = object
        } catch let error as GTurboFormatError {
            throw error
        } catch {
            throw GTurboFormatError.invalid(field: "config.json", reason: "\(error)")
        }
        let text = (root["text_config"] as? [String: Any]) ?? root
        let reader = ConfigReader(text: text)
        numLayers = try reader.int("num_hidden_layers")
        hiddenSize = try reader.int("hidden_size")
        vocabSize = try reader.int("vocab_size")
        layerTypes = try reader.strings("layer_types")
        fullAttentionInterval = try reader.int("full_attention_interval")
        hyperConnectionCount = try reader.int("hc_count")
        hyperConnectionLowRank = try reader.int("hc_lowrank")
        numAttentionHeads = try reader.int("num_attention_heads")
        numKeyValueHeads = try reader.int("num_key_value_heads")
        headDim = try reader.int("head_dim")
        let rope = text["rope_parameters"] as? [String: Any]
        partialRotaryFactor = try reader.double("partial_rotary_factor", fallback: rope)
        ropeTheta = try reader.double("rope_theta", fallback: rope)
        outputGateType = try reader.string("output_gate_type")
        attentionBias = (text["attention_bias"] as? Bool) ?? false
        linearNumKeyHeads = try reader.int("linear_num_key_heads")
        linearNumValueHeads = try reader.int("linear_num_value_heads")
        linearKeyHeadDim = try reader.int("linear_key_head_dim")
        linearValueHeadDim = try reader.int("linear_value_head_dim")
        linearConvKernelDim = try reader.int("linear_conv_kernel_dim")
        numExperts = try reader.int("num_experts")
        numExpertsPerToken = try reader.int("num_experts_per_tok")
        moeIntermediateSize = try reader.int("moe_intermediate_size")
        sharedExpertIntermediateSize = try reader.int("shared_expert_intermediate_size")
        hiddenAct = try reader.string("hidden_act")
        rmsNormEps = try reader.double("rms_norm_eps")
        tieWordEmbeddings = (text["tie_word_embeddings"] as? Bool)
            ?? (root["tie_word_embeddings"] as? Bool) ?? false
        maxPositionEmbeddings = try reader.int("max_position_embeddings")
        bosTokenID = ConfigReader.intValue(text["bos_token_id"])
        let textEos = ConfigReader.intList(text["eos_token_id"])
        let rootEos = ConfigReader.intList(root["eos_token_id"])
        guard let eos = textEos?.first ?? rootEos?.first else {
            throw GTurboFormatError.invalid(field: "config.eos_token_id", reason: "missing")
        }
        eosTokenID = eos
        generationEosTokenIDs = rootEos ?? textEos ?? [eos]
        pleLayerIDs = try reader.ints("ple_layer_ids")
        pleEmbedDim = try reader.int("ple_embed_dim")
        pleConvKernelSize = try reader.int("ple_conv_kernel_size")
        ngramSize = try reader.int("ngram_size")
        headsPerNgram = try reader.int("heads_per_ngram")
        ngramVocabSizeBase = try reader.int("ngram_vocab_size_base")
        ngramSeed = ConfigReader.intValue(text["seed"]) ?? Self.defaultNgramSeed
        indexerBudget = try reader.int("indexer_budget")
        indexerCompressRatio = try reader.int("indexer_compress_ratio")
        indexerHeadDim = try reader.int("indexer_head_dim")
        indexerNumHeads = try reader.int("indexer_n_heads")
        indexerNumKVHeads = try reader.int("indexer_kv_heads")
        try validate()
    }

    package func validate() throws {
        func fail(_ reason: String) -> GTurboFormatError {
            .invalid(field: "manifest.text", reason: reason)
        }
        let positive: [(String, Int)] = [
            ("numLayers", numLayers), ("hiddenSize", hiddenSize), ("vocabSize", vocabSize),
            ("fullAttentionInterval", fullAttentionInterval),
            ("hyperConnectionCount", hyperConnectionCount),
            ("hyperConnectionLowRank", hyperConnectionLowRank),
            ("numAttentionHeads", numAttentionHeads), ("numKeyValueHeads", numKeyValueHeads),
            ("headDim", headDim), ("linearNumKeyHeads", linearNumKeyHeads),
            ("linearNumValueHeads", linearNumValueHeads),
            ("linearKeyHeadDim", linearKeyHeadDim), ("linearValueHeadDim", linearValueHeadDim),
            ("linearConvKernelDim", linearConvKernelDim), ("numExperts", numExperts),
            ("numExpertsPerToken", numExpertsPerToken),
            ("moeIntermediateSize", moeIntermediateSize),
            ("sharedExpertIntermediateSize", sharedExpertIntermediateSize),
            ("maxPositionEmbeddings", maxPositionEmbeddings),
            ("pleEmbedDim", pleEmbedDim), ("pleConvKernelSize", pleConvKernelSize),
            ("headsPerNgram", headsPerNgram), ("ngramVocabSizeBase", ngramVocabSizeBase),
        ]
        for (name, value) in positive where value <= 0 {
            throw fail("\(name) must be positive")
        }
        guard ngramSize >= 2 else { throw fail("ngramSize must be at least 2") }
        guard layerTypes.count == numLayers,
              layerTypes.allSatisfy({
                  $0 == Qwen4FormatV1.layerTypeLinear || $0 == Qwen4FormatV1.layerTypeFull
              }) else {
            throw fail("layerTypes must name one known type per layer")
        }
        guard numExpertsPerToken <= numExperts else {
            throw fail("numExpertsPerToken exceeds numExperts")
        }
        guard numAttentionHeads % numKeyValueHeads == 0,
              linearNumValueHeads % linearNumKeyHeads == 0 else {
            throw fail("head counts must divide")
        }
        guard partialRotaryFactor.isFinite, partialRotaryFactor > 0, partialRotaryFactor <= 1,
              ropeTheta.isFinite, ropeTheta > 0,
              rmsNormEps.isFinite, rmsNormEps > 0 else {
            throw fail("invalid floating-point values")
        }
        guard !hiddenAct.isEmpty, !outputGateType.isEmpty else {
            throw fail("activation names must be non-empty")
        }
        guard eosTokenID >= 0, eosTokenID < vocabSize,
              !generationEosTokenIDs.isEmpty,
              generationEosTokenIDs.allSatisfy({ $0 >= 0 && $0 < vocabSize }),
              bosTokenID.map({ $0 >= 0 && $0 < vocabSize }) ?? true else {
            throw fail("token ids outside the vocabulary")
        }
        guard pleLayerIDs.count == 1, let pleLayer = pleLayerIndex,
              pleLayer >= 0, pleLayer < numLayers else {
            throw fail("exactly one PLE layer inside the model is supported")
        }
        guard pleEmbedDim % ngramHeadCount == 0 else {
            throw fail("pleEmbedDim must split evenly across n-gram heads")
        }
    }
}

private struct ConfigReader {
    let text: [String: Any]

    func int(_ key: String) throws -> Int {
        guard let value = Self.intValue(text[key]) else { throw missing(key) }
        return value
    }

    func ints(_ key: String) throws -> [Int] {
        guard let value = Self.intList(text[key]) else { throw missing(key) }
        return value
    }

    func double(_ key: String, fallback: [String: Any]? = nil) throws -> Double {
        for source in [text, fallback ?? [:]] {
            if let value = source[key] as? NSNumber,
               CFGetTypeID(value) != CFBooleanGetTypeID() {
                return value.doubleValue
            }
        }
        throw missing(key)
    }

    func string(_ key: String) throws -> String {
        guard let value = text[key] as? String else { throw missing(key) }
        return value
    }

    func strings(_ key: String) throws -> [String] {
        guard let value = text[key] as? [String] else { throw missing(key) }
        return value
    }

    private func missing(_ key: String) -> GTurboFormatError {
        .invalid(field: "config.text_config.\(key)", reason: "missing or wrong type")
    }

    static func intValue(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        let double = number.doubleValue
        guard double == double.rounded(), abs(double) < 9.0e15 else { return nil }
        return number.intValue
    }

    static func intList(_ value: Any?) -> [Int]? {
        if let single = intValue(value) { return [single] }
        guard let array = value as? [Any] else { return nil }
        let values = array.compactMap(intValue)
        return values.count == array.count ? values : nil
    }
}
