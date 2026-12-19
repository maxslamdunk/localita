import Foundation
import Metal

/// The Qwen4-35B-A3B forward pass (docs/QWEN4_PORT.md, "The forward pass").
///
/// Version 1 is built for correctness and a first phone run, not speed:
///
/// - Every projection uses `Qwen4Linear.encodeMatmul` (8-bit, T tokens; T = 1
///   in decode). The specialised decode GEMVs come later.
/// - Per layer, `cb1` runs everything up to the router and the shared expert,
///   then the CPU waits for the top-8, reads the missed experts (`io`), and
///   `cb2` runs the routed experts, adds the gated shared expert and injects
///   into the residual. The next layer's `cb1` is encoded right after, on the
///   same queue.
/// - Prefill runs chunks of up to `maxChunk` tokens; each layer's routed
///   experts go in tiles of up to 8 experts, one wait per tile.
/// - Full-attention layers run the model's sparse attention (QSA,
///   `Qwen4Indexer`): a query that sees more than 512 complete 4-token blocks
///   attends to the 512 its indexer scores highest plus the incomplete tail.
///   Up to position 2,050 every block is selected, so dense attention is
///   exact; a runner whose `maxContext` stays there skips the indexer.
///
/// The residual `X` is FP32 `[T, 4, 2048]` throughout; projection inputs and
/// outputs are FP16; the MoE input and output are FP32.
///
/// Format 2.0 (ISTA's GGUF, `model.format == .gguf`) runs the same blocks
/// with every resident projection through `Qwen4GGUFLinear` by its GGUF type
/// (GEMV at T = 1, matrix units at T > 1, no fallback), fused tensors read as
/// row ranges (`attn_qkv_gate` = q|k|v|z, `ssm_beta_alpha` = beta|alpha), the
/// indexer's q and k projections written side by side into the 1.x layout,
/// F32 norms, DeltaNet in llama.cpp's tiled value-head order, BF16 embedding
/// rows and Q8_0 n-gram rows. The load checks every projection's pipeline and
/// that every resident tensor is used. `prefillMatrixUnits` and
/// `oneTokenGEMV` act only on 1.x's projections.
final class Qwen4ForwardRunner: @unchecked Sendable {
    static let hidden = 2048
    static let streams = 4
    static let hcWidth = hidden * streams
    static let lowrank = 256
    static let layerDownRows = 260
    static let topK = 8
    static let numExperts = 256
    static let moeIntermediate = 512
    /// The longest context the runner allocates. The app's Qwen4 context is
    /// its own setting (`AppModelSettingsProfile.qwen4ContextTokens`).
    static let maxContextCap = 16_384

    enum RunnerError: Error, CustomStringConvertible {
        case contextFull(position: Int, adding: Int, capacity: Int)
        case allocation(String)
        case unexpected(String)

        var description: String {
            switch self {
            case .contextFull(let p, let n, let c):
                return "context full: position \(p) + \(n) tokens exceeds \(c)"
            case .allocation(let what): return "Metal allocation failed: \(what)"
            case .unexpected(let detail): return detail
            }
        }
    }

    /// Optional per-block taps for the layer check. Called after the block's
    /// GPU work completes, with `tokenCount × width` floats, token-major.
    /// Keys: `ple_out` (X after PLE, layer index), `attn_mix`, `mixer_out`,
    /// `mlp_mix`, `mlp_out`, `layer_out`, `router_idx`, `router_w`,
    /// `final_hidden`, and `indexer_sel` (each sparse row's 512 selected
    /// blocks, full-attention layers only). Setting it adds a wait per block.
    var debugTap: ((_ key: String, _ layer: Int, _ tokenCount: Int, _ values: [Float]) -> Void)?

    /// Phase totals since the last `resetTimings()`, nanoseconds.
    struct Timings {
        var tokens = 0
        var forwards = 0
        var wallNanos: UInt64 = 0
        var cb1WaitNanos: UInt64 = 0
        var ioNanos: UInt64 = 0
        var tailNanos: UInt64 = 0
        var expertsRequested = 0
        var expertsMissed = 0
        /// Keep-alive windows (one per decode layer), the spins run in them,
        /// and the windows whose last spin ran to its bound instead of seeing
        /// the release.
        var keepAliveWindows = 0
        var keepAliveLinks = 0
        var keepAliveLastRanOut = 0
        /// Decode tokens the `thermal` mode ran without the keep-alive.
        var keepAliveGatedTokens = 0
    }
    private(set) var timings = Timings()
    func resetTimings() { timings = Timings() }

    /// When set, every block runs in its own command buffer and adds its GPU
    /// time here, by label. Profiling only: the extra commits cost handoffs,
    /// so a profiled run's wall time is not a speed figure.
    var gpuProfile: Qwen4GPUProfile?

    /// Decode's early expert read: during layer L, layer L+1's router scores
    /// L's router input, and after L's own reads the best-scoring experts L+1
    /// does not hold are read into staging buffers, which L+1's plan adopts
    /// when it misses them. Nil is off. The plan, and so the hit rate and the
    /// output, do not change; only where some misses' bytes come from.
    private(set) var earlyReads: NextLayerExpertPrefetcher?

    /// The fitted guess the early read scores layer L+1's experts with, in
    /// place of L+1's own router. Nil uses the router. Changes which experts
    /// are read early, never the plan or the output.
    var nextLayerGuess: Qwen4NextLayerGuess?
    var layerCount: Int { weights.count }

    /// 0 turns the early read off; 1–8 reads per layer.
    func setEarlyReadsPerLayer(_ count: Int) throws {
        try earlyReads?.waitForPending()
        earlyReads = count > 0
            ? try NextLayerExpertPrefetcher(readsPerLayer: count, streamer: model.streamer(layer: 0),
                                            minimumBytes: Int(model.maxExpertStride))
            : nil
    }

    /// Prefill reads a routed tile while the GPU runs the previous one (on),
    /// or reads, runs and waits tile by tile.
    var overlapPrefillReads = true

    /// Decode keeps the GPU busy while the CPU reads each layer's experts:
    /// after the router's wait, a chain of short one-simdgroup spins
    /// (`GPUKeepAliveChain`) runs until the CPU commits the next buffer. The
    /// GPU otherwise idles through every layer's reads and starts the next
    /// layer's work slowed down. Off during profiling and with a debug tap.
    /// Output is unchanged: the spins touch only their own buffers.
    /// `gpuKeepAliveMode` says when: never, always, or below `serious`.
    var gpuKeepAliveMode: Qwen4GPUKeepAlive = .off
    var gpuKeepAlive: Bool {
        get { gpuKeepAliveMode != .off }
        set { gpuKeepAliveMode = newValue ? .on : .off }
    }
    /// Read once per decode forward by the `thermal` mode; tests replace it.
    var thermalState: () -> ProcessInfo.ThermalState = { ProcessInfo.processInfo.thermalState }
    private let keepAlive: GPUKeepAliveChain

    /// Decode's expert skipping, Gemma's `ExpertSkipPolicy` (`miss:<t>` drops
    /// a routed expert of rank 2 or later that weighs under t and would be a
    /// foreground read). Nil is off. **This changes the output.** Qwen4's
    /// router weights are the softmax of the top 8 logits, the same weights the
    /// policy computes, so it takes the router's logits with a per-expert scale
    /// of 1. Prefill is unaffected.
    var expertSkip: ExpertSkipPolicy?
    /// What `expertSkip` did since the last reset.
    var expertSkipCounts = ExpertSkipCounts()
    private var expertSkipAverageLogitRange: Float = 0
    /// One decode layer's routing after `skip`: the experts and weights for the
    /// routed kernels, and what the policy did. Routing the policy left alone
    /// keeps the router's own weights, so the output changes only where it acted.
    static func applySkip(_ skip: ExpertSkipPolicy, experts: [Int], weights: [Float], logits: [Float],
                          resident: Set<Int>, residentByUse: [Int], pendingEarly: Set<Int>,
                          averageLogitRange: Float)
        -> (experts: [Int], weights: [Float], decision: ExpertSkipPolicy.Decision) {
        let decision = skip.decide(experts: experts, logits: logits,
                                   perExpertScale: [Float](repeating: 1, count: logits.count),
                                   resident: resident, residentByUse: residentByUse,
                                   pendingEarly: pendingEarly, averageLogitRange: averageLogitRange)
        guard decision.dropped > 0 || decision.experts != experts else {
            return (experts, weights, decision)
        }
        return (decision.experts, decision.weights, decision)
    }

    /// Prefill's projections on the matrix units (on, where the device has
    /// them) or the T-token matmul.
    var prefillMatrixUnits: Bool {
        get { linear.mppEnabled && linear.hasMPP }
        set { linear.mppEnabled = newValue }
    }

    /// Prefill's dense full attention on the TensorOps kernel (on) or the
    /// scalar tiled kernel, for A/B runs.
    var prefillTensorOpsAttention = true

    /// Decode's projections on the one-token GEMV (on) or the T-token matmul.
    var oneTokenGEMV: Bool {
        get { linear.gemvEnabled }
        set { linear.gemvEnabled = newValue }
    }

    let model: Qwen4Model
    let context: MetalContext
    let maxContext: Int
    let maxChunk: Int
    private(set) var position = 0

    private let linear: Qwen4Linear
    /// Format 2.0's projections; nil for 1.x.
    private let ggufLinear: Qwen4GGUFLinear?
    private let hyper: Qwen4HyperConnection
    private let fullAttn: Qwen4FullAttention
    /// Nil while `maxContext` keeps every query dense.
    private let indexer: Qwen4Indexer?
    /// Off: every query attends to all keys, past 2,051 tokens too, which is
    /// not the model's attention. A control for the sparse path's checks.
    var sparseAttention = true
    /// Decode attention on the grouped vector kernel, the sparse rows read in
    /// place (default), or on the per-Q-head kernel over a gathered copy, as
    /// before 2026-12-17. Bit-identical output; an A/B control.
    var groupedDecodeAttention = true
    private let attention: Attention
    private let prefillAttention: PrefillAttention
    private let deltaNet: Qwen4GatedDeltaNet
    private let ple: Qwen4PLE
    private let router: Qwen4Router
    /// The routed experts, in i-quant form.
    private let routedIQ: Qwen4RoutedExpertsIQ

    private let layerTypes: [Bool]           // true = full attention
    private let linearOrdinal: [Int]         // layer -> DeltaNet state slot
    private let fullOrdinal: [Int]           // layer -> KV cache index
    private let pleLayer: Int?
    private let weights: [LayerWeights]
    /// 1.x's 8-bit table; nil for 2.0, whose BF16 rows go through `embedRowsBF16`.
    private let embed: Qwen4Model.Embedding?
    /// Set when the table's rows come from the file: per-chunk copies of the
    /// rows, their scales and biases, and the row index `0..<T` that the
    /// embed kernel then looks them up by.
    private let embedStage: (rows: MTLBuffer, scales: MTLBuffer, biases: MTLBuffer, index: MTLBuffer)?
    /// Format 2.0: the chunk's BF16 embedding rows, read from `token_embd.bin`.
    private let embedRowsBF16: MTLBuffer?
    private let lmHead: Projection
    private let finalMixer: HCWeights

    // State
    private let x: MTLBuffer
    private let dnState: Qwen4DeltaNetState
    private let dnScratch: Qwen4DeltaNetScratch
    private let kCache: [MTLBuffer]
    private let vCache: [MTLBuffer]
    private let pleConvState: MTLBuffer
    /// Per full layer, with the indexer: raw indexer keys (FP16 `[maxContext,
    /// 128]`) and block keys (FP32 `[maxContext / 4, 128]`).
    private let idxRawK: [MTLBuffer]
    private let idxBlockK: [MTLBuffer]
    private var hasher: Qwen4NGramHasher

    // Scratch, sized for maxChunk tokens.
    private let tokensBuf, n16, invRms, d16, a16, u16, h16, inj, mixOut16: MTLBuffer
    private let qkv16, z16, dnA16, dnB16, core16: MTLBuffer
    private let qg16, k16, v16, q16, attnOut16, gated16: MTLBuffer
    private let h32, routerLogits, topIdx, topW, y32: MTLBuffer
    /// Layer L+1's router logits over layer L's router input (early read).
    private let guessLogits: MTLBuffer
    private let sg16, su16, sAct16, sd16, sGate16: MTLBuffer
    private let acts, routeW: MTLBuffer
    private let prefillLists: Qwen4IQPrefillLists
    private let layerArgBuffers: [MTLBuffer]
    private let prefillArgBuffer: MTLBuffer
    private let pleRows, pleE16, pleKey16, pleValue16, pleCoef: MTLBuffer
    private let finalH16: MTLBuffer
    /// Indexer scratch: projection output, queries, block scores (`[T,
    /// maxContext / 4]`), selection, and the gathered K/V of a sparse decode.
    private let idxQK16, idxQ32, idxScores, idxSel, idxSelCount, idxGK, idxGV: MTLBuffer

    /// One projection: 1.x's 8-bit affine matrix or 2.0's GGUF-typed one.
    enum Projection {
        case affine(Qwen4Model.Quantized)
        case gguf(Qwen4Model.GGUFMatrix)

        var rows: Int {
            switch self {
            case .affine(let q): return q.rows
            case .gguf(let g): return g.rows
            }
        }
        var columns: Int {
            switch self {
            case .affine(let q): return q.columns
            case .gguf(let g): return g.columns
            }
        }
    }

    struct HCWeights {
        let norm: Qwen4Model.Tensor
        let down: Projection
        let up: Projection
    }

    struct LayerWeights {
        let attnHC: HCWeights
        let mlpHC: HCWeights
        // DeltaNet
        var inQKV, inZ, inA, inB, outProj: Projection?
        var dn: Qwen4DeltaNetWeights?
        // Full attention
        var qProj, kProj, vProj, oProj: Projection?
        var qNorm, kNorm: Qwen4Model.Tensor?
        /// 1.x: the fused 640-row projection. 2.0: `indexer.q_proj` (512 rows),
        /// with `idxKProj` (128 rows) written beside it.
        var idxProj: Projection?
        var idxKProj: Projection?
        var idxQNorm, idxKNorm: Qwen4Model.Tensor?
        // MoE
        let routerW: Qwen4Model.Tensor
        let sharedGate, sharedUp, sharedDown, sharedExpertGate: Projection
        // PLE
        var pleKey, pleValue: Projection?
        var pleNormKey, pleNormQuery, pleNormConv, pleConv: Qwen4Model.Tensor?
    }

    init(model: Qwen4Model, context: MetalContext, maxContext: Int = 2048, maxChunk: Int = 256) throws {
        precondition(maxContext > 0 && maxContext <= Self.maxContextCap,
                     "the runner allocates up to \(Self.maxContextCap) tokens")
        precondition(maxChunk > 0)
        self.model = model
        self.context = context
        self.maxContext = maxContext
        self.maxChunk = min(maxChunk, maxContext)
        let device = context.device
        let cfg = model.config

        let format = model.format
        linear = try Qwen4Linear(context: context)
        ggufLinear = format == .gguf ? try Qwen4GGUFLinear(context: context) : nil
        hyper = try Qwen4HyperConnection(context: context, format: format)
        fullAttn = try Qwen4FullAttention(context: context, format: format)
        let sparse = Qwen4Indexer.isSparse(position: maxContext - 1)
        indexer = sparse ? try Qwen4Indexer(context: context, format: format) : nil
        attention = try Attention(context: context)
        prefillAttention = try PrefillAttention(context: context, simulatingMissingTensorOps: false)
        deltaNet = try Qwen4GatedDeltaNet(context: context, format: format)
        ple = try Qwen4PLE(context: context, format: format)
        router = try Qwen4Router(context: context)
        routedIQ = try Qwen4RoutedExpertsIQ(context: context)
        // Prefill has one path, on the matrix units: refuse the model here,
        // loudly, rather than at the first prompt.
        for layer in 0..<model.config.numLayers {
            _ = try routedIQ.prefillSelection(for: model.iqBlob(layer: layer))
        }
        keepAlive = try GPUKeepAliveChain(context: context)

        guard cfg.hiddenSize == Self.hidden, cfg.hyperConnectionCount == Self.streams,
              cfg.numExperts == Self.numExperts, cfg.numExpertsPerToken == Self.topK,
              cfg.moeIntermediateSize == Self.moeIntermediate else {
            throw RunnerError.unexpected("config does not match the shapes the v1 kernels are built for")
        }
        let full = cfg.layerTypes.map { $0 == "full_attention" }
        layerTypes = full
        var lin: [Int] = [], fo: [Int] = []
        var nl = 0, nf = 0
        for f in full {
            lin.append(f ? -1 : nl); fo.append(f ? nf : -1)
            if f { nf += 1 } else { nl += 1 }
        }
        linearOrdinal = lin
        fullOrdinal = fo
        pleLayer = cfg.pleLayerIndex

        let all: [LayerWeights]
        if format == .gguf {
            let loaded = try Self.loadWeightsV2(model: model, layerTypes: full, maxChunk: self.maxChunk,
                                                gguf: ggufLinear!)
            all = loaded.layers
            lmHead = loaded.head
            finalMixer = loaded.finalMixer
            embed = nil
        } else {
            func hc(_ p: String) throws -> HCWeights {
                HCWeights(norm: try model.tensor(p + ".hc_norm.weight"),
                          down: .affine(try model.quantized(p + ".input_mix_weight_down")),
                          up: .affine(try model.quantized(p + ".input_mix_weight_up")))
            }
            func q(_ name: String) throws -> Projection { .affine(try model.quantized(name)) }
            var layers: [LayerWeights] = []
            var eightBit: [Qwen4Model.Quantized] = []
            for i in 0..<cfg.numLayers {
                let p = "model.layers.\(i)."
                let attnDown = try model.quantized(p + "attn_hyper_connection.input_mix_weight_down")
                let attnUp = try model.quantized(p + "attn_hyper_connection.input_mix_weight_up")
                let sharedGate = try model.quantized(p + "mlp.shared_expert.gate_proj")
                eightBit += [attnDown, attnUp, sharedGate]
                var lw = LayerWeights(
                    attnHC: HCWeights(norm: try model.tensor(p + "attn_hyper_connection.hc_norm.weight"),
                                      down: .affine(attnDown), up: .affine(attnUp)),
                    mlpHC: try hc(p + "mlp_hyper_connection"),
                    routerW: try model.tensor(p + "mlp.gate.weight"),
                    sharedGate: .affine(sharedGate),
                    sharedUp: try q(p + "mlp.shared_expert.up_proj"),
                    sharedDown: try q(p + "mlp.shared_expert.down_proj"),
                    sharedExpertGate: try q(p + "mlp.shared_expert_gate"))
                if full[i] {
                    lw.qProj = try q(p + "self_attn.q_proj")
                    lw.kProj = try q(p + "self_attn.k_proj")
                    lw.vProj = try q(p + "self_attn.v_proj")
                    lw.oProj = try q(p + "self_attn.o_proj")
                    lw.qNorm = try model.tensor(p + "self_attn.q_norm.weight")
                    lw.kNorm = try model.tensor(p + "self_attn.k_norm.weight")
                    if sparse {
                        let ip = p + "self_attn.indexer."
                        let proj = try model.quantized(ip + "index_qk_proj")
                        guard proj.bits == 8, proj.rows == Int(Qwen4Indexer.qkWidth), proj.columns == Self.hidden else {
                            throw RunnerError.unexpected("indexer projection is \(proj.bits)-bit \(proj.rows)×\(proj.columns)")
                        }
                        lw.idxProj = .affine(proj)
                        lw.idxQNorm = try model.tensor(ip + "q_layernorm.weight")
                        lw.idxKNorm = try model.tensor(ip + "k_layernorm.weight")
                    }
                } else {
                    lw.inQKV = try q(p + "linear_attn.in_proj_qkv")
                    lw.inZ = try q(p + "linear_attn.in_proj_z")
                    lw.inA = try q(p + "linear_attn.in_proj_a")
                    lw.inB = try q(p + "linear_attn.in_proj_b")
                    lw.outProj = try q(p + "linear_attn.out_proj")
                    let conv = try model.tensor(p + "linear_attn.conv1d.weight")
                    let aLog = try model.tensor(p + "linear_attn.A_log")
                    let dt = try model.tensor(p + "linear_attn.dt_bias")
                    let norm = try model.tensor(p + "linear_attn.norm.weight")
                    lw.dn = Qwen4DeltaNetWeights(convWeight: conv.buffer, convWeightOffset: conv.offset,
                                                 aLog: aLog.buffer, aLogOffset: aLog.offset,
                                                 dtBias: dt.buffer, dtBiasOffset: dt.offset,
                                                 normWeight: norm.buffer, normWeightOffset: norm.offset)
                }
                if i == cfg.pleLayerIndex {
                    lw.pleKey = try q(p + "ple.key_proj")
                    lw.pleValue = try q(p + "ple.value_proj")
                    lw.pleNormKey = try model.tensor(p + "ple.norm_key.weight")
                    lw.pleNormQuery = try model.tensor(p + "ple.norm_query.weight")
                    lw.pleNormConv = try model.tensor(p + "ple.norm_conv.weight")
                    lw.pleConv = try model.tensor(p + "ple.conv1d.weight")
                }
                layers.append(lw)
            }
            all = layers
            let embed1 = try model.embedding()
            let head = try model.quantized("lm_head")
            embed = embed1
            lmHead = .affine(head)
            finalMixer = try hc("model.hyper_connection_mixer")
            guard embed1.bits == 8 else {
                throw RunnerError.unexpected("embedding is \(embed1.bits)-bit; v1 kernels are 8-bit only")
            }
            for q in [head] + eightBit where q.bits != 8 {
                throw RunnerError.unexpected("resident projection is \(q.bits)-bit; v1 kernels are 8-bit only")
            }
        }
        weights = all

        func buf(_ bytes: Int, _ what: String) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw RunnerError.allocation(what)
            }
            return b
        }
        let T = self.maxChunk
        let f16 = 2, f32 = 4
        x = try buf(T * Self.hcWidth * f32, "x")
        dnState = try Qwen4DeltaNetState(device: device, layerCount: nl)
        dnScratch = try Qwen4DeltaNetScratch(device: device, maxTokens: T)
        let kvBytes = maxContext * Int(Qwen4FullAttention.kvWidth) * f16
        kCache = try (0..<nf).map { try buf(kvBytes, "k cache \($0)") }
        vCache = try (0..<nf).map { try buf(kvBytes, "v cache \($0)") }
        pleConvState = try buf(Qwen4PLE.convStateBytes, "ple conv state")
        let idxHD = Int(Qwen4Indexer.headDim), maxBlocks = maxContext / Int(Qwen4Indexer.blockSize)
        idxRawK = sparse ? try (0..<nf).map { try buf(maxContext * idxHD * f16, "indexer keys \($0)") } : []
        idxBlockK = sparse ? try (0..<nf).map { try buf(maxBlocks * idxHD * f32, "indexer blocks \($0)") } : []
        if format == .gguf {
            // The hash's table sizes come from the config; the manifest's
            // rows must agree (they address the same Q8_0 rows).
            let h = Qwen4NGramHasher(vocabSize: UInt64(cfg.vocabSize), eos: UInt64(cfg.eosTokenID),
                                     seed: UInt64(cfg.ngramSeed),
                                     vocabSizeBase: UInt64(cfg.ngramVocabSizeBase),
                                     ngramSize: cfg.ngramSize, headsPerNgram: cfg.headsPerNgram)
            guard h.headSizes == model.ngram.headSizes else {
                throw RunnerError.unexpected("n-gram table rows \(model.ngram.headSizes) disagree with the hash's \(h.headSizes)")
            }
            hasher = h
        } else {
            hasher = Qwen4NGramHasher()
        }

        tokensBuf = try buf(T * 4, "tokens")
        if format == .gguf {
            guard let rows = model.embeddingRows, rows.rowBytes == Self.hidden * 2 else {
                throw RunnerError.unexpected("format 2.0 needs BF16 embedding rows of \(Self.hidden)")
            }
            embedRowsBF16 = try buf(T * rows.rowBytes, "embedding rows (BF16)")
            embedStage = nil
        } else if let rows = model.embeddingRows, let embed {
            embedRowsBF16 = nil
            let index = try buf(T * 4, "embedding row index")
            let ip = index.contents().bindMemory(to: UInt32.self, capacity: T)
            for i in 0..<T { ip[i] = UInt32(i) }
            embedStage = (rows: try buf(T * rows.rowBytes, "embedding rows"),
                          scales: try buf(T * embed.scales.size / embed.rows, "embedding scales"),
                          biases: try buf(T * embed.biases.size / embed.rows, "embedding biases"),
                          index: index)
        } else {
            embedRowsBF16 = nil
            embedStage = nil
        }
        n16 = try buf(T * Self.hcWidth * f16, "n16")
        invRms = try buf(T * Self.streams * f32, "invRms")
        d16 = try buf(T * Self.layerDownRows * f16, "d16")
        a16 = try buf(T * Self.lowrank * f16, "a16")
        u16 = try buf(T * Self.hcWidth * f16, "u16")
        h16 = try buf(T * Self.hidden * f16, "h16")
        inj = try buf(T * Self.streams * f32, "inj")
        mixOut16 = try buf(T * Self.hidden * f16, "mixOut16")
        qkv16 = try buf(T * Qwen4DeltaNetDims.qkvDim * f16, "qkv16")
        z16 = try buf(T * Qwen4DeltaNetDims.valueDim * f16, "z16")
        dnA16 = try buf(T * Qwen4DeltaNetDims.numValueHeads * f16, "dnA16")
        dnB16 = try buf(T * Qwen4DeltaNetDims.numValueHeads * f16, "dnB16")
        core16 = try buf(T * Qwen4DeltaNetDims.valueDim * f16, "core16")
        qg16 = try buf(T * Int(Qwen4FullAttention.qgWidth) * f16, "qg16")
        k16 = try buf(T * Int(Qwen4FullAttention.kvWidth) * f16, "k16")
        v16 = try buf(T * Int(Qwen4FullAttention.kvWidth) * f16, "v16")
        q16 = try buf(T * Int(Qwen4FullAttention.qWidth) * f16, "q16")
        attnOut16 = try buf(T * Int(Qwen4FullAttention.qWidth) * f16, "attnOut16")
        gated16 = try buf(T * Int(Qwen4FullAttention.qWidth) * f16, "gated16")
        h32 = try buf(T * Self.hidden * f32, "h32")
        routerLogits = try buf(T * Self.numExperts * f32, "routerLogits")
        topIdx = try buf(T * Self.topK * 4, "topIdx")
        topW = try buf(T * Self.topK * f32, "topW")
        guessLogits = try buf(Self.numExperts * f32, "guessLogits")
        y32 = try buf(T * Self.hidden * f32, "y32")
        sg16 = try buf(T * Self.moeIntermediate * f16, "sg16")
        su16 = try buf(T * Self.moeIntermediate * f16, "su16")
        sAct16 = try buf(T * Self.moeIntermediate * f16, "sAct16")
        sd16 = try buf(T * Self.hidden * f16, "sd16")
        sGate16 = try buf(T * f16, "sGate16")
        // Decode: FP32 [8, F]. Prefill: FP16 [T * 8, F] and its block scales.
        acts = try buf(max(Qwen4RoutedExperts.maxSlots * Self.moeIntermediate * f32,
                           Qwen4RoutedExpertsIQ.prefillActsBytes(maxAssignments: T * Self.topK)), "acts")
        routeW = try buf(Self.topK * f32, "routeW")
        prefillLists = try Qwen4IQPrefillLists(device: device, maxAssignments: T * Self.topK)
        let argLen = routedIQ.argumentBufferLength
        layerArgBuffers = try (0..<cfg.numLayers).map { try buf(argLen, "arg \($0)") }
        prefillArgBuffer = try buf(argLen, "prefill arg")
        guard model.ngram.rowBytes == ple.rowBytes else {
            throw RunnerError.unexpected("n-gram rows are \(model.ngram.rowBytes) B; the PLE kernel reads \(ple.rowBytes)")
        }
        pleRows = try buf(T * Int(Qwen4PLE.heads) * ple.rowBytes, "pleRows")
        pleE16 = try buf(T * Self.hidden * f16, "pleE16")
        pleKey16 = try buf(T * Self.hcWidth * f16, "pleKey16")
        pleValue16 = try buf(T * Self.hidden * f16, "pleValue16")
        pleCoef = try buf(T * Self.streams * 2 * f32, "pleCoef")
        finalH16 = try buf(Self.hidden * f16, "finalH16")
        let idxRows = sparse ? T : 0, gatherRows = sparse ? Qwen4Indexer.maxSparseKeys : 0
        idxQK16 = try buf(idxRows * Int(Qwen4Indexer.qkWidth) * f16, "idxQK16")
        idxQ32 = try buf(idxRows * Int(Qwen4Indexer.numHeads) * idxHD * f32, "idxQ32")
        idxScores = try buf(idxRows * maxBlocks * f32, "idxScores")
        idxSel = try buf(idxRows * Int(Qwen4Indexer.budgetBlocks) * 4, "idxSel")
        idxSelCount = try buf(idxRows * 4, "idxSelCount")
        idxGK = try buf(gatherRows * Int(Qwen4FullAttention.kvWidth) * f16, "idxGK")
        idxGV = try buf(gatherRows * Int(Qwen4FullAttention.kvWidth) * f16, "idxGV")
        reset()
    }

    /// Starts a new sequence.
    func reset() {
        position = 0
        dnState.reset()
        memset(pleConvState.contents(), 0, pleConvState.length)
        hasher.reset()
        model.expertContextDidReset()
    }

    // MARK: Entry points

    /// Runs `tokens` from the current position and writes the last token's
    /// logits (FP16 `[vocab]`) into `logits`, when given.
    func prefill(tokens: [Int32], into logits: MTLBuffer?) throws {
        precondition(!tokens.isEmpty)
        var start = 0
        while start < tokens.count {
            let end = min(start + maxChunk, tokens.count)
            try forward(Array(tokens[start..<end]), logits: end == tokens.count ? logits : nil)
            start = end
        }
    }

    /// One decode step.
    func decode(token: Int32, into logits: MTLBuffer) throws {
        try forward([token], logits: logits)
    }

    // MARK: Forward

    private func now() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }

    private func forward(_ tokens: [Int32], logits: MTLBuffer?) throws {
        let T = tokens.count
        guard position + T <= maxContext else {
            throw RunnerError.contextFull(position: position, adding: T, capacity: maxContext)
        }
        let t0 = now()
        var spins = false
        if T == 1 && gpuKeepAliveMode != .off && gpuProfile == nil && debugTap == nil {
            spins = gpuKeepAliveMode.runs(at: thermalState())
            if !spins { timings.keepAliveGatedTokens += 1 }
        }
        // An early read never crosses a forward: prefill may change the cache.
        try earlyReads?.beginForward()
        let tp = tokensBuf.contents().bindMemory(to: UInt32.self, capacity: T)
        for (i, t) in tokens.enumerated() { tp[i] = UInt32(bitPattern: t) }

        var cb = try makeCB()
        if let stage = embedRowsBF16, let rows = model.embeddingRows {
            // Format 2.0. The previous forward has completed, so the stage is free.
            try rows.read(tokens: tokens, into: stage.contents())
            linear.encodeEmbedBF16(commandBuffer: cb, rows: stage, x: x, t: T, d: Self.hidden, streams: Self.streams)
        } else if let stage = embedStage, let rows = model.embeddingRows, let embed {
            // The previous forward has completed, so the stage is free.
            try rows.read(tokens: tokens, into: stage.rows.contents())
            Self.gatherRows(embed.scales, rows: embed.rows, tokens: tokens, into: stage.scales)
            Self.gatherRows(embed.biases, rows: embed.rows, tokens: tokens, into: stage.biases)
            linear.encodeEmbed(commandBuffer: cb, table: stage.rows, scales: stage.scales, biases: stage.biases,
                               tokens: stage.index, x: x, t: T, d: Self.hidden, streams: Self.streams)
        } else if let embed, let table = embed.gpuTable {
            linear.encodeEmbed(commandBuffer: cb, table: table.buffer, tableOffset: table.offset,
                               scales: embed.scales.buffer, scalesOffset: embed.scales.offset,
                               biases: embed.biases.buffer, biasesOffset: embed.biases.offset,
                               tokens: tokensBuf, x: x, t: T, d: Self.hidden, streams: Self.streams)
        } else {
            throw RunnerError.unexpected("embedding table neither on the GPU nor readable from the file")
        }
        cb = try section(cb, "embed")

        for layer in 0..<weights.count {
            let lw = weights[layer]
            if layer == pleLayer {
                try encodePLE(cb, lw, tokens: tokens)
                cb = try section(cb, "ple")
                cb = try flushIfTapped(cb) { tap in tap("ple_out", layer, T, self.readF32(self.x, T * Self.hcWidth)) }
            }
            try encodeHC(cb, lw.attnHC, T: T, downRows: Self.layerDownRows, xOffset: 0, inject: true)
            cb = try section(cb, "hc")
            cb = try flushIfTapped(cb) { tap in tap("attn_mix", layer, T, self.readF16(self.h16, T * Self.hidden)) }
            if layerTypes[layer] {
                try encodeFullAttention(&cb, lw, layer: layer, T: T)
                if indexer != nil, sparseAttention, Qwen4Indexer.isSparse(position: position + T - 1) {
                    let n = T * Int(Qwen4Indexer.budgetBlocks)
                    cb = try flushIfTapped(cb) { tap in tap("indexer_sel", layer, T, self.readU32AsFloat(self.idxSel, n)) }
                }
            } else {
                try encodeDeltaNet(cb, lw, layer: layer, T: T)
            }
            cb = try flushIfTapped(cb) { tap in tap("mixer_out", layer, T, self.readF16(self.mixOut16, T * Self.hidden)) }
            hyper.encodeInject(commandBuffer: cb, x: x, inject: inj, o: mixOut16, tokenCount: T)
            cb = try section(cb, layerTypes[layer] ? "full-attn" : "deltanet")

            // MLP: hyper-connection, router, shared expert.
            try encodeHC(cb, lw.mlpHC, T: T, downRows: Self.layerDownRows, xOffset: 0, inject: true)
            cb = try section(cb, "hc")
            linear.encodeWiden(commandBuffer: cb, src: h16, dst: h32, count: T * Self.hidden)
            for t in 0..<T {
                router.encode(commandBuffer: cb, weights: lw.routerW.buffer, weightsOffset: lw.routerW.offset,
                              x: h32, xOffset: t * Self.hidden * 4,
                              logits: routerLogits, logitsOffset: t * Self.numExperts * 4,
                              outIndices: topIdx, outIndicesOffset: t * Self.topK * 4,
                              outWeights: topW, outWeightsOffset: t * Self.topK * 4)
            }
            let guessesNext = T == 1 && earlyReads != nil && layer + 1 < weights.count
            if guessesNext {
                if let guess = nextLayerGuess {
                    router.encodeLogits(commandBuffer: cb, weights: guess.buffer,
                                        weightsOffset: guess.weightsOffset(targetLayer: layer + 1),
                                        x: h32, logits: guessLogits)
                } else {
                    let next = weights[layer + 1].routerW
                    router.encodeLogits(commandBuffer: cb, weights: next.buffer, weightsOffset: next.offset,
                                        x: h32, logits: guessLogits)
                }
            }
            cb = try section(cb, "router")
            try encodeShared(cb, lw, T: T)
            profile(cb, "shared")
            let tw = now()
            releaseSpin()
            cb.commit()
            cb.waitUntilCompleted()
            try check(cb)
            timings.cb1WaitNanos += now() - tw
            finishSpin()
            if spins {
                try startSpin()
            }
            if let tap = debugTap {
                tap("mlp_mix", layer, T, readF16(h16, T * Self.hidden))
                tap("router_idx", layer, T, readU32AsFloat(topIdx, T * Self.topK))
                tap("router_w", layer, T, readF32(topW, T * Self.topK))
            }

            // io + cb2: routed experts, then shared add and inject.
            cb = try makeCB()
            try encodeRouted(&cb, layer: layer, T: T, issueEarlyRead: guessesNext)
            linear.encodeSharedAdd(commandBuffer: cb, y: y32, sd: sd16, gate: sGate16, gateStride: 1,
                                   t: T, d: Self.hidden)
            if debugTap != nil {
                cb = try flushIfTapped(cb) { tap in tap("mlp_out", layer, T, self.readF32(self.y32, T * Self.hidden)) }
            }
            hyper.encodeInject(commandBuffer: cb, x: x, inject: inj, o: y32, oIsFloat: true, tokenCount: T)
            cb = try section(cb, "routed")
            cb = try flushIfTapped(cb) { tap in tap("layer_out", layer, T, self.readF32(self.x, T * Self.hcWidth)) }
        }

        if let logits {
            // Final mixer on the last token only, then the head.
            let lastX = (T - 1) * Self.hcWidth * 4
            try encodeHC(cb, finalMixer, T: 1, downRows: Self.lowrank, xOffset: lastX, inject: false,
                         hOut: finalH16)
            try mm(cb, lmHead, x: finalH16, y: logits, t: 1)
        }
        profile(cb, "head")
        let tt = now()
        releaseSpin()
        cb.commit()
        cb.waitUntilCompleted()
        try check(cb)
        timings.tailNanos += now() - tt
        finishSpin()
        if let tap = debugTap, logits != nil {
            tap("final_hidden", -1, 1, readF16(finalH16, Self.hidden))
        }
        position += T
        timings.tokens += T
        timings.forwards += 1
        timings.wallNanos += now() - t0
    }

    // MARK: Blocks

    /// Copies row `token` of a `[rows, …]` resident tensor to row `i` of `stage`.
    private static func gatherRows(_ t: Qwen4Model.Tensor, rows: Int, tokens: [Int32], into stage: MTLBuffer) {
        let rowBytes = t.size / rows
        let src = t.buffer.contents().advanced(by: t.offset)
        let dst = stage.contents()
        for (i, token) in tokens.enumerated() {
            dst.advanced(by: i * rowBytes).copyMemory(from: src.advanced(by: Int(token) * rowBytes),
                                                      byteCount: rowBytes)
        }
    }

    /// `y = W x` for `t` tokens. 1.x takes `Qwen4Linear` exactly as before
    /// (its own GEMV/matrix-unit choice); 2.0 takes `Qwen4GGUFLinear` by the
    /// tensor's type, whose pipeline the load already checked.
    private func mm(_ cb: MTLCommandBuffer, _ proj: Projection, x: MTLBuffer, xOffset: Int = 0,
                    y: MTLBuffer, yOffset: Int = 0, t: Int, yStride: Int? = nil) throws {
        switch proj {
        case .affine(let q):
            linear.encodeMatmul(commandBuffer: cb,
                                weights: q.weight.buffer, weightsOffset: q.weight.offset,
                                scales: q.scales.buffer, scalesOffset: q.scales.offset,
                                biases: q.biases.buffer, biasesOffset: q.biases.offset,
                                x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                                m: q.rows, n: q.columns, t: t, yStride: yStride)
        case .gguf(let g):
            guard let ggufLinear else { throw RunnerError.unexpected("GGUF projection without its kernels") }
            try ggufLinear.encode(commandBuffer: cb, type: g.type,
                                  weights: g.tensor.buffer, weightsOffset: g.tensor.offset,
                                  x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                                  m: g.rows, n: g.columns, t: t, yStride: yStride)
        }
    }

    /// One hyper-connection: X (at `xOffset`) -> h16 (or `hOut`) and inj.
    private func encodeHC(_ cb: MTLCommandBuffer, _ w: HCWeights, T: Int, downRows: Int,
                          xOffset: Int, inject: Bool, hOut: MTLBuffer? = nil) throws {
        precondition(w.down.rows == downRows, "hyper-connection down has \(w.down.rows) rows, expected \(downRows)")
        hyper.encodeNorm(commandBuffer: cb, x: x, xOffset: xOffset,
                         hcNorm: w.norm.buffer, hcNormOffset: w.norm.offset,
                         n: n16, invRms: invRms, tokenCount: T)
        try mm(cb, w.down, x: n16, y: d16, t: T)
        hyper.encodeDownAct(commandBuffer: cb, d: d16, a: a16, tokenCount: T, dStride: UInt32(downRows))
        try mm(cb, w.up, x: a16, y: u16, t: T)
        hyper.encodeMix(commandBuffer: cb, x: x, xOffset: xOffset,
                        hcNorm: w.norm.buffer, hcNormOffset: w.norm.offset,
                        invRms: invRms, up: u16, d: d16, h: hOut ?? h16,
                        inject: inject ? inj : nil, tokenCount: T, dStride: UInt32(downRows))
    }

    private func encodeDeltaNet(_ cb: MTLCommandBuffer, _ lw: LayerWeights, layer: Int, T: Int) throws {
        try mm(cb, lw.inQKV!, x: h16, y: qkv16, t: T)
        try mm(cb, lw.inZ!, x: h16, y: z16, t: T)
        try mm(cb, lw.inA!, x: h16, y: dnA16, t: T)
        try mm(cb, lw.inB!, x: h16, y: dnB16, t: T)
        deltaNet.encode(commandBuffer: cb, tokenCount: T, qkv: qkv16, z: z16, a: dnA16, b: dnB16,
                        weights: lw.dn!, state: dnState, layer: linearOrdinal[layer],
                        scratch: dnScratch, out: core16)
        try mm(cb, lw.outProj!, x: core16, y: mixOut16, t: T)
    }

    /// When profiling, the projections, the indexer's steps and attention are
    /// sections of their own (`fa-qkv`, `idx-prep`, `idx-scores`, `idx-select`,
    /// `idx-gather`, `fa-attn`); the output gate and projection stay in the
    /// caller's `full-attn`.
    private func encodeFullAttention(_ cb: inout MTLCommandBuffer, _ lw: LayerWeights, layer: Int, T: Int) throws {
        let f = fullOrdinal[layer]
        try mm(cb, lw.qProj!, x: h16, y: qg16, t: T)
        try mm(cb, lw.kProj!, x: h16, y: k16, t: T)
        try mm(cb, lw.vProj!, x: h16, y: v16, t: T)
        fullAttn.encodeQKPrep(commandBuffer: cb, qg: qg16, k: k16, v: v16,
                              qNorm: lw.qNorm!.buffer, qNormOffset: lw.qNorm!.offset,
                              kNorm: lw.kNorm!.buffer, kNormOffset: lw.kNorm!.offset,
                              qOut: q16, kCache: kCache[f], vCache: vCache[f],
                              tokenCount: T, startPosition: position)
        cb = try section(cb, "fa-qkv")
        if let indexer {
            // Raw keys and block keys on every forward: later queries need them.
            if let kProj = lw.idxKProj {
                // 2.0: q (512 rows) and k (128 rows) side by side, the 1.x
                // fused projection's [T, 640] layout.
                let width = Int(Qwen4Indexer.qkWidth)
                try mm(cb, lw.idxProj!, x: h16, y: idxQK16, t: T, yStride: width)
                try mm(cb, kProj, x: h16, y: idxQK16, yOffset: lw.idxProj!.rows * 2, t: T, yStride: width)
            } else {
                try mm(cb, lw.idxProj!, x: h16, y: idxQK16, t: T)
            }
            indexer.encodePrep(commandBuffer: cb, qk: idxQK16,
                               qNorm: lw.idxQNorm!.buffer, qNormOffset: lw.idxQNorm!.offset,
                               qOut: idxQ32, rawK: idxRawK[f], tokenCount: T, startPosition: position)
            indexer.encodeBlocks(commandBuffer: cb, rawK: idxRawK[f],
                                 kNorm: lw.idxKNorm!.buffer, kNormOffset: lw.idxKNorm!.offset,
                                 blockK: idxBlockK[f], tokenCount: T, startPosition: position)
            cb = try section(cb, "idx-prep")
        }
        if let indexer, sparseAttention, Qwen4Indexer.isSparse(position: position + T - 1) {
            let stride = maxContext / Int(Qwen4Indexer.blockSize)
            indexer.encodeScores(commandBuffer: cb, q: idxQ32, blockK: idxBlockK[f], scores: idxScores,
                                 scoreRowStride: stride, tokenCount: T, startPosition: position)
            cb = try section(cb, "idx-scores")
            indexer.encodeSelect(commandBuffer: cb, scores: idxScores, scoreRowStride: stride,
                                 sel: idxSel, selCount: idxSelCount, tokenCount: T, startPosition: position)
            cb = try section(cb, "idx-select")
            if T == 1, groupedDecodeAttention {
                indexer.encodeSparseDecodeAttention(commandBuffer: cb, attention: attention, q: q16,
                                                    kCache: kCache[f], vCache: vCache[f],
                                                    out: attnOut16, sel: idxSel, position: position)
            } else if T == 1 {
                let keys = indexer.encodeGatherKV(commandBuffer: cb, kCache: kCache[f], vCache: vCache[f],
                                                  gK: idxGK, gV: idxGV, sel: idxSel, position: position)
                cb = try section(cb, "idx-gather")
                attention.encodeFull(commandBuffer: cb, q: q16, k: idxGK, v: idxGV, out: attnOut16,
                                     headDim: Qwen4FullAttention.headDim,
                                     numQHeads: Qwen4FullAttention.numQHeads,
                                     numKVHeads: Qwen4FullAttention.numKVHeads,
                                     seqLen: UInt32(keys), scale: Qwen4FullAttention.scale,
                                     useGroupedVector: false)
            } else {
                indexer.encodeSparsePrefillAttention(commandBuffer: cb, q: q16, kCache: kCache[f], vCache: vCache[f],
                                                     out: attnOut16, sel: idxSel, selCount: idxSelCount,
                                                     tokenCount: T, startPosition: position)
            }
        } else {
            fullAttn.encodeAttention(commandBuffer: cb, attention: attention, prefillAttention: prefillAttention,
                                     q: q16, kCache: kCache[f], vCache: vCache[f], out: attnOut16,
                                     tokenCount: T, startPosition: position,
                                     grouped: groupedDecodeAttention,
                                     prefillPath: prefillTensorOpsAttention
                                        ? Qwen4FullAttention.defaultPrefillPath : .causalTiled)
        }
        cb = try section(cb, "fa-attn")
        fullAttn.encodeOutputGate(commandBuffer: cb, attn: attnOut16, qg: qg16, out: gated16, tokenCount: T)
        try mm(cb, lw.oProj!, x: gated16, y: mixOut16, t: T)
    }

    private func encodeShared(_ cb: MTLCommandBuffer, _ lw: LayerWeights, T: Int) throws {
        try mm(cb, lw.sharedGate, x: h16, y: sg16, t: T)
        try mm(cb, lw.sharedUp, x: h16, y: su16, t: T)
        linear.encodeSiluMul(commandBuffer: cb, gate: sg16, up: su16, out: sAct16, count: T * Self.moeIntermediate)
        try mm(cb, lw.sharedDown, x: sAct16, y: sd16, t: T)
        try mm(cb, lw.sharedExpertGate, x: h16, y: sGate16, t: T)
    }

    private func encodePLE(_ cb: MTLCommandBuffer, _ lw: LayerWeights, tokens: [Int32]) throws {
        let T = tokens.count
        let ids = hasher.hash(tokens: tokens)
        try model.ngram.gather(ids: ids, into: pleRows.contents())
        ple.encodeDequantRows(commandBuffer: cb, rows: pleRows, e: pleE16, tokenCount: T)
        try mm(cb, lw.pleKey!, x: pleE16, y: pleKey16, t: T)
        try mm(cb, lw.pleValue!, x: pleE16, y: pleValue16, t: T)
        ple.encodeGate(commandBuffer: cb, key: pleKey16, value: pleValue16, x: x,
                       normKey: lw.pleNormKey!.buffer, normKeyOffset: lw.pleNormKey!.offset,
                       normQuery: lw.pleNormQuery!.buffer, normQueryOffset: lw.pleNormQuery!.offset,
                       coef: pleCoef, tokenCount: T)
        ple.encodeConvAdd(commandBuffer: cb, value: pleValue16, coef: pleCoef,
                          normConv: lw.pleNormConv!.buffer, normConvOffset: lw.pleNormConv!.offset,
                          convWeight: lw.pleConv!.buffer, convWeightOffset: lw.pleConv!.offset,
                          convState: pleConvState, x: x, tokenCount: T)
    }

    /// Reads the layer's top-8 (cb1 has completed), fetches missed experts and
    /// encodes the routed branch into `y32` on `cb`. Prefill tiles commit and
    /// wait inside, so `cb` may be replaced.
    private func encodeRouted(_ cb: inout MTLCommandBuffer, layer: Int, T: Int,
                              issueEarlyRead: Bool = false) throws {
        let streamer = try model.streamer(layer: layer)
        let idx = topIdx.contents().bindMemory(to: UInt32.self, capacity: T * Self.topK)
        let wts = topW.contents().bindMemory(to: Float.self, capacity: T * Self.topK)
        if T == 1 {
            var experts = (0..<Self.topK).map { Int(idx[$0]) }
            var weights = (0..<Self.topK).map { wts[$0] }
            if let skip = expertSkip {
                let logits = Array(UnsafeBufferPointer(
                    start: routerLogits.contents().assumingMemoryBound(to: Float.self), count: Self.numExperts))
                let range = (logits.max() ?? 0) - (logits.min() ?? 0)
                expertSkipAverageLogitRange = expertSkipAverageLogitRange == 0
                    ? range : 0.999 * expertSkipAverageLogitRange + 0.001 * range
                let decision: ExpertSkipPolicy.Decision
                (experts, weights, decision) = Self.applySkip(
                    skip, experts: experts, weights: weights, logits: logits,
                    resident: streamer.residentExperts(), residentByUse: streamer.residentExpertsByUse(),
                    pendingEarly: earlyReads?.pendingExperts(layer: layer) ?? [],
                    averageLogitRange: expertSkipAverageLogitRange)
                expertSkipCounts.layerSteps += 1
                expertSkipCounts.dropped += decision.dropped
                expertSkipCounts.droppedMass += decision.droppedMass
                expertSkipCounts.substituted += decision.substituted
            }
            let ti = now()
            let plan = streamer.planExpertsCached(experts: experts)
            // Before the plan's buffers are read out: adopting swaps them.
            let adopted = earlyReads?.adopt(layer: layer, plan: plan, streamer: streamer) ?? []
            let blobs = try streamer.executeExpertCachePlan(
                plan, skippingMisses: adopted,
                beforeAdmitting: { if !adopted.isEmpty { try earlyReads?.waitForAdopted() } })
            timings.ioNanos += now() - ti
            timings.expertsRequested += experts.count
            timings.expertsMissed += plan.misses.count
            // This layer's reads are done, so storage is idle until the next
            // layer's: start the next layer's early read now.
            if issueEarlyRead, let early = earlyReads {
                let next = try model.streamer(layer: layer + 1)
                let scores = guessLogits.contents().bindMemory(to: Float.self, capacity: Self.numExperts)
                let guess = NextLayerExpertPrefetcher.choose(
                    scores: scores, count: Self.numExperts,
                    resident: next.residentExperts(), limit: early.readsPerLayer)
                if !guess.isEmpty {
                    try early.issue(layer: layer + 1, experts: guess, streamer: next)
                }
            }
            var weightOf: [Int: Float] = [:]
            for k in 0..<Self.topK { weightOf[experts[k]] = weights[k] }
            let rw = routeW.contents().bindMemory(to: Float.self, capacity: Self.topK)
            for (k, e) in plan.experts.enumerated() { rw[k] = weightOf[e] ?? 0 }
            let buffers = blobs.map(\.buffer)
            precondition(blobs.allSatisfy { $0.offset == 0 }, "slot buffers start at offset 0")
            routedIQ.encodeRoutedArgumentBuffer(layerArgBuffers[layer], routedBlobs: buffers)
            routedIQ.encode(commandBuffer: cb, blob: model.iqBlob(layer: layer),
                            routedArgBuffer: layerArgBuffers[layer], routedBlobs: buffers,
                            x: h32, acts: acts, routingWeights: routeW, y: y32, accumulate: false)
            return
        }

        // Prefill: group tokens by expert, tiles of up to 8 experts.
        var byExpert: [Int: [(token: UInt32, weight: Float)]] = [:]
        for t in 0..<T {
            for k in 0..<Self.topK {
                byExpert[Int(idx[t * Self.topK + k]), default: []].append((UInt32(t), wts[t * Self.topK + k]))
            }
        }
        let experts = byExpert.keys.sorted()
        if let blit = cb.makeBlitCommandEncoder() {
            blit.fill(buffer: y32, range: 0..<(T * Self.hidden * 4), value: 0)
            blit.endEncoding()
        }
        var tileStart = 0
        // With the overlap on, a tile's reads run while the previous tile's
        // GPU work does: its plan leaves the previous tile's slots alone, and
        // the previous tile is waited for only before the shared lists and
        // argument buffer are rewritten. Tiles still run in queue order, so
        // `y32` sums them in the same order either way.
        var inFlight: (cb: MTLCommandBuffer, slots: Set<Int>)?
        while tileStart < experts.count {
            let tile = Array(experts[tileStart..<min(tileStart + Qwen4RoutedExperts.maxSlots, experts.count)])
            let ti = now()
            let plan = streamer.planExpertsCached(experts: tile, avoidingSlots: inFlight?.slots ?? [])
            let blobs = try streamer.executeExpertCachePlan(plan)
            timings.ioNanos += now() - ti
            timings.expertsRequested += tile.count
            timings.expertsMissed += plan.misses.count
            if let previous = inFlight {
                let tw = now()
                previous.cb.waitUntilCompleted()
                try check(previous.cb)
                timings.cb1WaitNanos += now() - tw
                inFlight = nil
            }

            prefillLists.fill(slots: plan.experts.map { byExpert[$0] ?? [] })
            var buffers = blobs.map(\.buffer)
            while buffers.count < Qwen4RoutedExperts.maxSlots { buffers.append(buffers[0]) }
            routedIQ.encodeRoutedArgumentBuffer(prefillArgBuffer, routedBlobs: buffers)
            try routedIQ.encodePrefill(commandBuffer: cb, blob: model.iqBlob(layer: layer),
                                       routedArgBuffer: prefillArgBuffer, routedBlobs: buffers,
                                       x16: h16, lists: prefillLists, acts: acts, y: y32)
            // The lists and the argument buffer are rewritten next tile, and
            // the tile's slots may be evicted: wait before reusing them.
            profile(cb, "routed")
            if overlapPrefillReads {
                cb.commit()
                inFlight = (cb, Set(plan.assignedSlots))
            } else {
                let tw = now()
                cb.commit()
                cb.waitUntilCompleted()
                try check(cb)
                timings.cb1WaitNanos += now() - tw
            }
            cb = try makeCB()
            tileStart += tile.count
        }
        if let previous = inFlight {
            let tw = now()
            previous.cb.waitUntilCompleted()
            try check(previous.cb)
            timings.cb1WaitNanos += now() - tw
        }
    }

    // MARK: Keep-alive

    /// Opens a keep-alive window over this layer's expert reads.
    private func startSpin() throws {
        try keepAlive.open()
    }

    /// Closes the window, right before the next buffer is committed.
    private func releaseSpin() {
        if keepAlive.inFlight { keepAlive.close() }
    }

    /// After a buffer committed behind the window has completed, waits for
    /// its last spin (already done in practice) and counts the window.
    private func finishSpin() {
        guard keepAlive.inFlight else { return }
        let w = keepAlive.drain()
        timings.keepAliveWindows += 1
        timings.keepAliveLinks += w.links
        if w.lastRanOut { timings.keepAliveLastRanOut += 1 }
    }

    // MARK: Helpers

    private func makeCB() throws -> MTLCommandBuffer {
        guard let cb = context.queue.makeCommandBuffer() else {
            throw RunnerError.allocation("command buffer")
        }
        return cb
    }

    private func check(_ cb: MTLCommandBuffer) throws {
        if let error = cb.error { throw error }
        if cb.status == .error { throw RunnerError.unexpected("command buffer failed") }
    }

    /// Adds `cb`'s GPU time to `label` when profiling.
    private func profile(_ cb: MTLCommandBuffer, _ label: String) {
        guard let gpuProfile else { return }
        cb.addCompletedHandler { done in
            gpuProfile.add(label, seconds: done.gpuEndTime - done.gpuStartTime)
        }
    }

    /// When profiling, ends a block: commits `cb` with its GPU time going to
    /// `label` and returns a fresh command buffer. Otherwise returns `cb`.
    private func section(_ cb: MTLCommandBuffer, _ label: String) throws -> MTLCommandBuffer {
        guard gpuProfile != nil else { return cb }
        profile(cb, label)
        cb.commit()
        return try makeCB()
    }

    /// When a tap is installed: commit, wait, call it, and return a fresh
    /// command buffer. Otherwise returns `cb` untouched.
    private func flushIfTapped(_ cb: MTLCommandBuffer,
                               _ body: ((String, Int, Int, [Float]) -> Void) -> Void) throws -> MTLCommandBuffer {
        guard let tap = debugTap else { return cb }
        cb.commit()
        cb.waitUntilCompleted()
        try check(cb)
        body(tap)
        return try makeCB()
    }

    private func readF32(_ b: MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }

    private func readF16(_ b: MTLBuffer, _ count: Int) -> [Float] {
        let p = b.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func readU32AsFloat(_ b: MTLBuffer, _ count: Int) -> [Float] {
        let p = b.contents().bindMemory(to: UInt32.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }
}

/// GPU seconds per block label, summed over command buffers.
public final class Qwen4GPUProfile: @unchecked Sendable {
    public struct Entry: Sendable {
        public var label: String
        public var seconds: Double
        public var count: Int
    }

    private let lock = NSLock()
    private var totals: [String: Entry] = [:]

    public init() {}

    func add(_ label: String, seconds: Double) {
        lock.lock(); defer { lock.unlock() }
        totals[label, default: Entry(label: label, seconds: 0, count: 0)].seconds += seconds
        totals[label]!.count += 1
    }

    public func reset() {
        lock.lock(); defer { lock.unlock() }
        totals = [:]
    }

    /// Entries, largest first.
    public var entries: [Entry] {
        lock.lock(); defer { lock.unlock() }
        return totals.values.sorted { $0.seconds > $1.seconds }
    }
}

/// When Qwen4's decode runs the GPU keep-alive (`Qwen4ForwardRunner.gpuKeepAlive`).
public enum Qwen4GPUKeepAlive: String, Sendable, CaseIterable {
    case off
    case on
    /// On while the phone is `nominal` or `fair`, off from `serious` up. Hot
    /// and back to back, the keep-alive was about 5% slower in decode and
    /// 15–19% in prefill (2026-12-14 drain test), apparently because the
    /// phone held the GPU at a lower clock; cool, it was 17–40% faster.
    case thermal

    /// The default for a platform (`Qwen4Engine.defaultGPUKeepAlive`).
    public static func platformDefault(isPhone: Bool) -> Qwen4GPUKeepAlive {
        isPhone ? .on : .off
    }

    public func runs(at state: ProcessInfo.ThermalState) -> Bool {
        switch self {
        case .off: return false
        case .on: return true
        case .thermal:
            switch state {
            case .nominal, .fair: return true
            case .serious, .critical: return false
            @unknown default: return false
            }
        }
    }
}
