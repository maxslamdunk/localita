import Foundation
import Metal
import TurboFieldfareFormat

/// Format 2.0 (ISTA's GGUF) weights for `Qwen4ForwardRunner`: which resident
/// tensor feeds which block, by GGUF name (docs/QWEN4_ISTA_MIGRATION.md,
/// Part 1, and results/validation-results-2026-12-18-qwen4-ista-reference/mapping.md).
///
/// - Projections become `Projection.gguf`, read by `Qwen4GGUFLinear`.
///   Fused tensors are split by row range: `attn_qkv_gate` rows 0..<8192 are
///   q|k|v (the conv's input) and 8192..<12288 z; `ssm_beta_alpha` rows
///   0..<32 are b (beta) and 32..<64 a (alpha).
/// - Small tensors that fused kernels read as is stay `Tensor`s: F32 norms,
///   `ssm_a`, `ssm_dt.bias`; BF16 `ssm_conv1d`, `ple_conv1d` and the router.
/// - DeltaNet tensors stay in llama.cpp's tiled value-head order, which the
///   `.gguf` DeltaNet kernels expect.
///
/// The load fails, loudly, when a tensor is missing or has an unexpected type
/// or shape, when a projection has no pipeline at T = 1 or T > 1
/// (`Qwen4GGUFLinear.selection`), or when a resident tensor is left unused.
extension Qwen4ForwardRunner {
    struct WeightsV2 {
        var layers: [LayerWeights]
        var head: Projection
        var finalMixer: HCWeights
        /// Every GGUF projection, by tensor name (a fused tensor's parts get a
        /// suffix), with the token counts it runs at.
        var projections: [(name: String, matrix: Qwen4Model.GGUFMatrix, tokenCounts: [Int])]
    }

    /// The token counts whose pipelines a projection must have: decode (1)
    /// and, when the runner prefills in chunks, any T > 1 (one kernel serves
    /// every T > 1, so 2 stands for all of them). The head and the final mixer
    /// run on one token only.
    static func checkedTokenCounts(maxChunk: Int, decodeOnly: Bool) -> [Int] {
        decodeOnly || maxChunk < 2 ? [1] : [1, 2]
    }

    static func loadWeightsV2(model: Qwen4Model, layerTypes full: [Bool], maxChunk: Int,
                              gguf: Qwen4GGUFLinear) throws -> WeightsV2 {
        let cfg = model.config
        var used = Set<String>()
        var projections: [(name: String, matrix: Qwen4Model.GGUFMatrix, tokenCounts: [Int])] = []
        let anyT = checkedTokenCounts(maxChunk: maxChunk, decodeOnly: false)
        let oneT = checkedTokenCounts(maxChunk: maxChunk, decodeOnly: true)

        func matrix(_ name: String, _ rows: Int, _ columns: Int) throws -> Qwen4Model.GGUFMatrix {
            used.insert(name)
            return try model.ggufMatrix(name, shape: [rows, columns])
        }
        func proj(_ label: String, _ m: Qwen4Model.GGUFMatrix, tokenCounts: [Int]) -> Projection {
            projections.append((label, m, tokenCounts))
            return .gguf(m)
        }
        func linear(_ name: String, _ rows: Int, _ columns: Int, tokenCounts: [Int]? = nil) throws -> Projection {
            proj(name, try matrix(name, rows, columns), tokenCounts: tokenCounts ?? anyT)
        }
        func vector(_ name: String, _ type: Qwen4GGUFType, _ count: Int) throws -> Qwen4Model.Tensor {
            used.insert(name)
            return try model.vector(name, type: type, count: count)
        }

        let H = hidden, W = hcWidth
        let dnQKV = Qwen4DeltaNetDims.qkvDim, dnV = Qwen4DeltaNetDims.valueDim
        let dnHeads = Qwen4DeltaNetDims.numValueHeads
        func hc(_ p: String, down: String, up: String, downRows: Int, tokenCounts: [Int]) throws -> HCWeights {
            HCWeights(norm: try vector(p + "_norm.weight", .f32, W),
                      down: try linear(down, downRows, W, tokenCounts: tokenCounts),
                      up: try linear(up, W, lowrank, tokenCounts: tokenCounts))
        }

        var layers: [LayerWeights] = []
        for i in 0..<cfg.numLayers {
            let p = "blk.\(i)."
            var lw = LayerWeights(
                attnHC: try hc(p + "hc_attn", down: p + "hc_attn_down_inject.weight", up: p + "hc_attn_up.weight",
                               downRows: layerDownRows, tokenCounts: anyT),
                mlpHC: try hc(p + "hc_ffn", down: p + "hc_ffn_down_inject.weight", up: p + "hc_ffn_up.weight",
                              downRows: layerDownRows, tokenCounts: anyT),
                routerW: try vector(p + "ffn_gate_inp.weight", .bf16, numExperts * H),
                sharedGate: try linear(p + "ffn_gate_shexp.weight", moeIntermediate, H),
                sharedUp: try linear(p + "ffn_up_shexp.weight", moeIntermediate, H),
                sharedDown: try linear(p + "ffn_down_shexp.weight", H, moeIntermediate),
                sharedExpertGate: try linear(p + "ffn_gate_inp_shexp.weight", 1, H))
            if full[i] {
                lw.qProj = try linear(p + "attn_q.weight", Int(Qwen4FullAttention.qgWidth), H)
                lw.kProj = try linear(p + "attn_k.weight", Int(Qwen4FullAttention.kvWidth), H)
                lw.vProj = try linear(p + "attn_v.weight", Int(Qwen4FullAttention.kvWidth), H)
                lw.oProj = try linear(p + "attn_output.weight", H, Int(Qwen4FullAttention.qWidth))
                lw.qNorm = try vector(p + "attn_q_norm.weight", .f32, Int(Qwen4FullAttention.headDim))
                lw.kNorm = try vector(p + "attn_k_norm.weight", .f32, Int(Qwen4FullAttention.headDim))
                // Loaded and checked at every context; used past position 2,050.
                let idxHD = Int(Qwen4Indexer.headDim)
                lw.idxProj = try linear(p + "indexer.q_proj.weight", Int(Qwen4Indexer.numHeads) * idxHD, H)
                lw.idxKProj = try linear(p + "indexer.k_proj.weight", idxHD, H)
                lw.idxQNorm = try vector(p + "indexer.q_norm.weight", .f32, idxHD)
                lw.idxKNorm = try vector(p + "indexer.k_norm.weight", .f32, idxHD)
            } else {
                let qkvz = try matrix(p + "attn_qkv_gate.weight", dnQKV + dnV, H)
                lw.inQKV = proj(p + "attn_qkv_gate.weight[qkv]", qkvz.rows(0, dnQKV), tokenCounts: anyT)
                lw.inZ = proj(p + "attn_qkv_gate.weight[z]", qkvz.rows(dnQKV, dnQKV + dnV), tokenCounts: anyT)
                let ba = try matrix(p + "ssm_beta_alpha.weight", 2 * dnHeads, H)
                lw.inB = proj(p + "ssm_beta_alpha.weight[beta]", ba.rows(0, dnHeads), tokenCounts: anyT)
                lw.inA = proj(p + "ssm_beta_alpha.weight[alpha]", ba.rows(dnHeads, 2 * dnHeads), tokenCounts: anyT)
                lw.outProj = try linear(p + "ssm_out.weight", H, dnV)
                let conv = try vector(p + "ssm_conv1d.weight", .bf16, dnQKV * Qwen4DeltaNetDims.convKernel)
                let ssmA = try vector(p + "ssm_a", .f32, dnHeads)
                let dt = try vector(p + "ssm_dt.bias", .f32, dnHeads)
                let norm = try vector(p + "ssm_norm.weight", .f32, Qwen4DeltaNetDims.headDim)
                lw.dn = Qwen4DeltaNetWeights(convWeight: conv.buffer, convWeightOffset: conv.offset,
                                             aLog: ssmA.buffer, aLogOffset: ssmA.offset,
                                             dtBias: dt.buffer, dtBiasOffset: dt.offset,
                                             normWeight: norm.buffer, normWeightOffset: norm.offset)
            }
            if i == cfg.pleLayerIndex {
                let C = Qwen4PLE.channels
                lw.pleKey = try linear(p + "ple_key.weight", C, H)
                lw.pleValue = try linear(p + "ple_value.weight", H, H)
                lw.pleNormKey = try vector(p + "ple_norm_key.weight", .f32, C)
                lw.pleNormQuery = try vector(p + "ple_norm_query.weight", .f32, C)
                lw.pleNormConv = try vector(p + "ple_norm_conv.weight", .f32, C)
                lw.pleConv = try vector(p + "ple_conv1d.weight", .bf16, C * Int(Qwen4PLE.kernelSize))
            }
            layers.append(lw)
        }
        let finalMixer = try hc("output_hc", down: "output_hc_down.weight", up: "output_hc_up.weight",
                                downRows: lowrank, tokenCounts: oneT)
        let head = try linear("output.weight", cfg.vocabSize, H, tokenCounts: oneT)

        let unused = Set(model.residentTensorNamesV2).subtracting(used)
        guard unused.isEmpty else {
            throw RunnerError.unexpected("format 2.0 resident tensors left unused: \(unused.sorted().prefix(8))")
        }
        for (name, m, tokenCounts) in projections {
            guard m.tensor.offset % 2 == 0 else {
                throw RunnerError.unexpected("\(name) starts at an odd offset \(m.tensor.offset)")
            }
            for t in tokenCounts {
                do {
                    _ = try gguf.selection(t: t, m: m.rows, n: m.columns, type: m.type)
                } catch {
                    throw RunnerError.unexpected("\(name) (\(m.type) \(m.rows)×\(m.columns)) has no pipeline at T = \(t): \(error)")
                }
            }
        }
        return WeightsV2(layers: layers, head: head, finalMixer: finalMixer, projections: projections)
    }
}
