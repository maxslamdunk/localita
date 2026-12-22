import Accelerate
import Foundation
import Metal
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareFormat
import TurboFieldfareValidationSupport

/// False only on a device that cannot build the matrix-unit pipelines and is
/// not one that must (CI's virtual GPU): there a Qwen4 load refuses, so the
/// tests that load a model have nothing to run. On an Apple silicon Mac or
/// the phone this is always true, so a broken pipeline still fails them.
private let canLoadQwen4: Bool = {
    guard let context = try? MetalContext() else { return true }
    if Qwen4IQPrefillMPPTests.mustHaveMatrixUnits(context.device) { return true }
    guard let linear = try? Qwen4GGUFLinear(context: context) else { return true }
    return linear.mppUnavailableReason == nil
}()

/// Format 2.0 (ISTA's GGUF) through `Qwen4ForwardRunner` (ISTA migration
/// Phase 5): which pipeline each projection takes, and a forward over a
/// synthetic 2.0 folder against a CPU forward, block by block.
///
/// The CPU check runs each block from the GPU's own input to that block (the
/// previous tap), so an error shows at the block that makes it instead of
/// spreading: the embedding rows, PLE (Q8_0 n-gram rows at the manifest's
/// offsets), each hyper-connection, DeltaNet in tiled head order, full
/// attention, the router, the shared expert, the final mixer and the head.
@Suite(.serialized) struct Qwen4FormatV2RunnerTests {
    typealias HC = Qwen4HyperConnectionRef
    typealias DN = Qwen4DeltaNetRef
    typealias Fixture = Qwen4FormatV2Fixture

    // MARK: Pipeline per shape

    /// Every resident projection shape and type in ISTA's build
    /// (`results/validation-results-2026-12-18-qwen4-ista-install/layout.json`),
    /// with the fused tensors' row ranges as the runner reads them.
    static let istaProjections: [(String, Qwen4GGUFTensorType, Int, Int)] = {
        var list: [(String, Qwen4GGUFTensorType, Int, Int)] = []
        for type in [Qwen4GGUFTensorType.q4K, .q5K, .iq4xs] {
            list.append(("attn_qkv_gate[qkv]", type, 8192, 2048))
            list.append(("attn_qkv_gate[z]", type, 4096, 2048))
            list.append(("attn_q", type, 8192, 2048))
        }
        for type in [Qwen4GGUFTensorType.q4K, .q5K, .q6K, .iq4xs] {
            list.append(("ssm_out", type, 2048, 4096))
        }
        for type in [Qwen4GGUFTensorType.q4K, .q5K, .q6K] {
            list.append(("attn_output", type, 2048, 4096))
        }
        list += [
            ("ssm_beta_alpha[beta]", .bf16, 32, 2048), ("ssm_beta_alpha[alpha]", .bf16, 32, 2048),
            ("attn_k", .bf16, 512, 2048), ("attn_v", .bf16, 512, 2048),
            ("indexer.q_proj", .bf16, 512, 2048), ("indexer.k_proj", .bf16, 128, 2048),
            ("hc_*_down_inject", .q8_0, 260, 8192), ("hc_*_up", .q8_0, 8192, 256),
            ("ffn_gate_shexp", .q8_0, 512, 2048), ("ffn_up_shexp", .q8_0, 512, 2048),
            ("ffn_down_shexp", .q8_0, 2048, 512), ("ffn_gate_inp_shexp", .bf16, 1, 2048),
            ("ple_key", .bf16, 8192, 2048), ("ple_value", .bf16, 2048, 2048),
            ("output_hc_down", .bf16, 256, 8192), ("output_hc_up", .bf16, 8192, 256),
            ("output", .q6K, 248_320, 2048),
        ]
        return list
    }()

    /// One token takes the GEMV (`gemv16` below 512 columns), more than one
    /// the matrix units, and the device has every one of those pipelines.
    @Test(.enabled(if: canLoadQwen4, "Qwen4 needs the matrix units to load"))
    func everyISTAShapeHasItsPipelineAtOneAndManyTokens() throws {
        let gguf = try Qwen4GGUFLinear(context: MetalContext())
        for (name, type, m, n) in Self.istaProjections {
            let one = try Qwen4GGUFLinear.kernel(t: 1, m: m, n: n, type: type)
            #expect(one == (n < 512 ? .gemv16 : .gemv), "\(name) \(type) at T = 1")
            #expect(try Qwen4GGUFLinear.kernel(t: 2, m: m, n: n, type: type) == .mpp, "\(name) \(type) at T > 1")
            #expect(try Qwen4GGUFLinear.kernel(t: 1024, m: m, n: n, type: type) == .mpp)
            #expect(try gguf.selection(t: 1, m: m, n: n, type: type)
                    == Qwen4GGUFLinear.kernelName(one, type))
            #expect(try gguf.selection(t: 2, m: m, n: n, type: type)
                    == Qwen4GGUFLinear.kernelName(.mpp, type))
        }
    }

    /// A format 1.x folder is refused at load with a message that says to
    /// update it, and a major version this build does not know is refused
    /// too: neither falls back to reading it some other way.
    @Test(arguments: [1, 3])
    func loadRefusesOtherFormatVersions(major: Int) throws {
        let fixture = try Fixture.make()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let url = fixture.directory.appendingPathComponent(Qwen4FormatV2.manifestFile)
        var manifest = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        manifest["versionMajor"] = major
        try JSONSerialization.data(withJSONObject: manifest).write(to: url)
        let context = try MetalContext()
        do {
            _ = try Qwen4Engine(modelDirectory: fixture.directory, context: context, slots: 16, maxContext: 64)
            Issue.record("a \(major).x folder loaded")
        } catch let error as Qwen4Model.LoadError {
            if major == 1 {
                guard case .formatVersion1 = error else { Issue.record("\(error)"); return }
                #expect("\(error)" == "Qwen4 format 1.x: update the model")
            } else {
                guard case .unexpected = error else { Issue.record("\(error)"); return }
                #expect("\(error)".contains("format \(major).x"))
            }
        }
    }

    /// The load lists every projection of a 2.0 model with the token counts
    /// it runs at, and refuses a model whose tensor list it does not use up.
    @Test(.enabled(if: canLoadQwen4, "Qwen4 needs the matrix units to load"))
    func loadChecksEveryProjectionAndUsesEveryTensor() throws {
        let fixture = try Fixture.make()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let context = try MetalContext()
        let model = try Qwen4Model(directory: fixture.directory, context: context, slotCount: 16)
        let full = fixture.config.layerTypes.map { $0 == "full_attention" }
        let gguf = try Qwen4GGUFLinear(context: context)
        let v2 = try Qwen4ForwardRunner.loadWeightsV2(model: model, layerTypes: full, maxChunk: 16, gguf: gguf)
        // Per layer: 4 HC + 4 shared; DeltaNet 5 (two fused tensors read as
        // four ranges, and ssm_out); full attention 6 (q, k, v, o, indexer
        // q and k); PLE 2; plus the final mixer's 2 and the head.
        #expect(v2.projections.count == 4 * 8 + 3 * 5 + 6 + 2 + 3)
        for p in v2.projections {
            let decodeOnly = p.name.hasPrefix("output")
            #expect(p.tokenCounts == (decodeOnly ? [1] : [1, 2]), "\(p.name)")
        }
        #expect(v2.projections.contains { $0.name == "blk.0.attn_qkv_gate.weight[z]" && $0.matrix.rows == 4096 })
        #expect(v2.projections.contains { $0.name == "blk.0.ssm_beta_alpha.weight[alpha]" && $0.matrix.rows == 32 })
        // The fused tensors' ranges start where the rows before them end.
        let qkv = try #require(v2.projections.first { $0.name == "blk.0.attn_qkv_gate.weight[qkv]" })
        let z = try #require(v2.projections.first { $0.name == "blk.0.attn_qkv_gate.weight[z]" })
        #expect(z.matrix.tensor.offset == qkv.matrix.tensor.offset + 8192 * qkv.matrix.rowBytes)
    }

    // MARK: Forward against the CPU

    struct Call {
        let tokens: [Int32]
        let start: Int
        var taps: [String: [Float]] = [:]
        var logits: [Float] = []
    }

    static func relError(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var num = 0.0, den = 0.0
        for i in 0..<a.count {
            let d = Double(a[i]) - Double(b[i])
            num += d * d
            den += Double(b[i]) * Double(b[i])
        }
        return Float((num / max(den, 1e-30)).squareRoot())
    }

    /// `y[t, r] = W[r, :] · x[t, :]`, FP32 (Accelerate).
    static func mm(_ w: [Float], rows m: Int, cols n: Int, _ x: [Float], t: Int) -> [Float] {
        precondition(w.count == m * n && x.count == t * n)
        var xT = [Float](repeating: 0, count: n * t)
        for tt in 0..<t { for k in 0..<n { xT[k * t + tt] = x[tt * n + k] } }
        var yT = [Float](repeating: 0, count: m * t)
        vDSP_mmul(w, 1, xT, 1, &yT, 1, vDSP_Length(m), vDSP_Length(t), vDSP_Length(n))
        var y = [Float](repeating: 0, count: t * m)
        for tt in 0..<t { for r in 0..<m { y[tt * m + r] = yT[r * t + tt] } }
        return y
    }

    /// Dequantized weights, kept until `reset()` (one layer's worth at a time).
    final class Weights {
        let fixture: Fixture
        private var memo: [String: [Float]] = [:]
        init(_ fixture: Fixture) { self.fixture = fixture }
        func callAsFunction(_ name: String) -> [Float] {
            if let v = memo[name] { return v }
            let v = fixture[name].floats()
            memo[name] = v
            return v
        }
        func reset() { memo.removeAll() }
    }

    static func mm(_ w: Weights, _ name: String, _ x: [Float], t: Int) -> [Float] {
        let tensor = w.fixture[name]
        return mm(w(name), rows: tensor.rows, cols: tensor.columns, x, t: t)
    }

    static func silu(_ x: Float) -> Float { x / (1 + Foundation.exp(-x)) }
    static func sigmoid(_ x: Float) -> Float { 1 / (1 + Foundation.exp(-x)) }

    static func hyper(_ w: Weights, prefix p: String, x: [Float], t: Int, dRows: Int,
                      down: String? = nil, up: String? = nil) -> (h: [Float], inject: [Float]) {
        let (n, _) = HC.norm(x: x, weight: w(p + "_norm.weight"), tokens: t)
        let d = mm(w, down ?? p + "_down_inject.weight", n, t: t)
        let a = HC.downAct(d: d, tokens: t, dRows: dRows)
        let u = mm(w, up ?? p + "_up.weight", a, t: t)
        return HC.mix(n: n, up: u, d: d, tokens: t, dRows: dRows)
    }

    /// GGUF (tiled) value head n is MLX (grouped) head `(n % 16) * 2 + n / 16`.
    static func grouped(_ n: Int) -> Int { (n % 16) * 2 + n / 16 }

    /// Moves `width`-wide value-head blocks of each token's row from tiled to
    /// grouped order (`toGrouped`) or back.
    static func permuteHeads(_ x: [Float], tokens: Int, stride: Int, base: Int, width: Int,
                             toGrouped: Bool) -> [Float] {
        var out = x
        for t in 0..<tokens {
            for n in 0..<32 {
                let tiled = t * stride + base + n * width
                let grp = t * stride + base + grouped(n) * width
                for i in 0..<width {
                    if toGrouped { out[grp + i] = x[tiled + i] } else { out[tiled + i] = x[grp + i] }
                }
            }
        }
        return out
    }

    /// One DeltaNet layer from the 2.0 tensors, by putting them in grouped
    /// order for `Qwen4DeltaNetRef` and the output back in tiled order for
    /// `ssm_out`. `tiledOrder: false` instead reads the tiled tensors as if
    /// they were grouped, the 1.x kernel's assumption: a negative control.
    static func deltaNet(_ w: Weights, layer: Int, h: [Float], t: Int, state: inout DN.State,
                         tiledOrder: Bool = true) -> [Float] {
        let p = "blk.\(layer)."
        let qkvz = mm(w, p + "attn_qkv_gate.weight", h, t: t)
        let ba = mm(w, p + "ssm_beta_alpha.weight", h, t: t)
        var qkv = [Float](), z = [Float](), b = [Float](), a = [Float]()
        for tt in 0..<t {
            qkv += qkvz[(tt * 12288)..<(tt * 12288 + 8192)]
            z += qkvz[(tt * 12288 + 8192)..<((tt + 1) * 12288)]
            b += ba[(tt * 64)..<(tt * 64 + 32)]
            a += ba[(tt * 64 + 32)..<((tt + 1) * 64)]
        }
        var conv = w(p + "ssm_conv1d.weight")
        var dt = w(p + "ssm_dt.bias")
        var aLog = w(p + "ssm_a").map { Float(Foundation.log(Double(-$0))) }
        if tiledOrder {
            qkv = permuteHeads(qkv, tokens: t, stride: 8192, base: 4096, width: 128, toGrouped: true)
            z = permuteHeads(z, tokens: t, stride: 4096, base: 0, width: 128, toGrouped: true)
            b = permuteHeads(b, tokens: t, stride: 32, base: 0, width: 1, toGrouped: true)
            a = permuteHeads(a, tokens: t, stride: 32, base: 0, width: 1, toGrouped: true)
            conv = permuteHeads(conv, tokens: 1, stride: 8192 * 4, base: 4096 * 4, width: 128 * 4, toGrouped: true)
            dt = permuteHeads(dt, tokens: 1, stride: 32, base: 0, width: 1, toGrouped: true)
            aLog = permuteHeads(aLog, tokens: 1, stride: 32, base: 0, width: 1, toGrouped: true)
        }
        let weights = DN.Weights(convWeight: conv, aLog: aLog, dtBias: dt,
                                 normWeight: w(p + "ssm_norm.weight"))
        var out = DN.run(qkv: qkv, z: z, a: a, b: b, weights: weights, state: &state).out
        if tiledOrder {
            out = permuteHeads(out, tokens: t, stride: 4096, base: 0, width: 128, toGrouped: false)
        }
        return mm(w, p + "ssm_out.weight", out, t: t)
    }

    struct Check {
        var worst: [String: Float] = [:]
        var failures: [String] = []

        mutating func expect(_ gpu: [Float], _ cpu: [Float], _ label: String, layer: Int, bound: Float) {
            let e = Qwen4FormatV2RunnerTests.relError(gpu, cpu)
            worst[label] = max(worst[label] ?? 0, e)
            if !(e <= bound) { failures.append("\(label) layer \(layer): rel error \(e) > \(bound)") }
        }
    }

    /// A context past the cap (32,768 since 2026-12-20) is a thrown error,
    /// not a trap; the cap itself allocates, and so does a size between
    /// indexer blocks.
    @Test(.enabled(if: canLoadQwen4, "Qwen4 needs the matrix units to load"))
    func aContextPastTheCapThrows() throws {
        #expect(Qwen4Engine.maxContextLimit == 32_768)
        let f = try Fixture.make()
        defer { try? FileManager.default.removeItem(at: f.directory) }
        let context = try MetalContext()
        let model = try Qwen4Model(directory: f.directory, context: context, slotCount: 16)
        for bad in [0, 32_769] {
            do {
                _ = try Qwen4ForwardRunner(model: model, context: context, maxContext: bad, maxChunk: 16)
                Issue.record("a context of \(bad) loaded")
            } catch let error as Qwen4ForwardRunner.RunnerError {
                guard case .contextOutOfRange(bad) = error else { Issue.record("\(error)"); continue }
            }
        }
        let runner = try Qwen4ForwardRunner(model: model, context: context, maxContext: 32_768, maxChunk: 16)
        #expect(runner.maxContext == 32_768)
        // Settings takes any size since 2026-12-20; one that is not a whole
        // number of 4-token indexer blocks allocates too.
        let odd = try Qwen4ForwardRunner(model: model, context: context, maxContext: 12_801, maxChunk: 16)
        #expect(odd.maxContext == 12_801)
    }

    /// Prefill of 5 tokens (the matrix units), then 2 decode steps (the
    /// GEMVs), on a synthetic 2.0 folder. Each block's GPU output matches the
    /// CPU's from the same input within `bound`; DeltaNet read in 1.x's
    /// grouped order does not.
    @Test(.enabled(if: canLoadQwen4, "Qwen4 needs the matrix units to load"))
    func forwardMatchesCPUBlockByBlock() throws {
        let f = try Fixture.make()
        defer { try? FileManager.default.removeItem(at: f.directory) }
        let context = try MetalContext()
        let model = try Qwen4Model(directory: f.directory, context: context, slotCount: 16)
        let runner = try Qwen4ForwardRunner(model: model, context: context, maxContext: 64, maxChunk: 16)
        #expect(runner.expertSkip == nil)
        let vocab = Fixture.vocab
        let logits = try #require(context.device.makeBuffer(length: vocab * 2, options: .storageModeShared))

        // BF16 embedding rows come back byte for byte.
        let rows = model.embeddingRows
        var row = [UInt8](repeating: 0, count: 2 * 4096)
        try row.withUnsafeMutableBytes { try rows.read(tokens: [7, 499], into: $0.baseAddress!) }
        #expect(Array(row[0..<4096]) == Array(f.embedding[(7 * 4096)..<(8 * 4096)]))
        #expect(Array(row[4096...]) == Array(f.embedding[(499 * 4096)..<(500 * 4096)]))

        // An EOS inside the prompt exercises the hash's segment rule.
        var calls = [Call(tokens: [3, 17, Int32(Fixture.eos), 42, 99], start: 0),
                     Call(tokens: [7], start: 5), Call(tokens: [256], start: 6)]
        for c in calls.indices {
            var taps: [String: [Float]] = [:]
            runner.debugTap = { key, layer, _, values in taps["\(key)#\(layer)"] = values }
            if calls[c].tokens.count > 1 {
                try runner.prefill(tokens: calls[c].tokens, into: logits)
            } else {
                try runner.decode(token: calls[c].tokens[0], into: logits)
            }
            runner.debugTap = nil
            calls[c].taps = taps
            let p = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
            calls[c].logits = (0..<vocab).map { Float(p[$0]) }
        }
        func tap(_ c: Call, _ key: String, _ layer: Int) throws -> [Float] {
            try #require(c.taps["\(key)#\(layer)"], "no tap \(key) at layer \(layer)")
        }

        var hasher = Fixture.hasher(f.config)
        let ngramIDs = calls.map { hasher.hash(tokens: $0.tokens) }
        let bound: Float = 5e-3
        var check = Check()
        let W = Fixture.width, H = Fixture.hidden
        var pleState = [Float](repeating: 0, count: Qwen4PLERef.stateLength * W)
        var kCache = [Float](), vCache = [Float]()
        let w = Weights(f)

        for layer in 0..<Fixture.numLayers {
            w.reset()
            let p = "blk.\(layer)."
            var dnState = DN.State.zero
            for (ci, c) in calls.enumerated() {
                let T = c.tokens.count
                var x: [Float]
                if layer == 0 {
                    x = []
                    for token in c.tokens {
                        let e = f.embeddingRow(Int(token))
                        for _ in 0..<4 { x += e }
                    }
                } else {
                    x = try tap(c, "layer_out", layer - 1)
                }
                if layer == Fixture.pleLayer {
                    var e = [Float]()
                    for t in 0..<T {
                        for h in 0..<16 {
                            e += f.ngramRow(head: h, row: UInt64(ngramIDs[ci][t * 16 + h])).map { Float(Float16($0)) }
                        }
                    }
                    let key = Self.mm(w, p + "ple_key.weight", e, t: T)
                    let value = Self.mm(w, p + "ple_value.weight", e, t: T)
                    let (xp, s) = Qwen4PLERef.apply(
                        key: key, value: value, x: x,
                        normKey: w(p + "ple_norm_key.weight"),
                        normQuery: w(p + "ple_norm_query.weight"),
                        normConv: w(p + "ple_norm_conv.weight"),
                        convWeight: w(p + "ple_conv1d.weight"), state: pleState, tokens: T)
                    pleState = s
                    let gpu = try tap(c, "ple_out", layer)
                    check.expect(gpu, xp, "ple_out", layer: layer, bound: bound)
                    x = gpu
                }
                let attn = Self.hyper(w, prefix: p + "hc_attn", x: x, t: T, dRows: 260)
                check.expect(try tap(c, "attn_mix", layer), attn.h, "attn_mix", layer: layer, bound: bound)
                let h = try tap(c, "attn_mix", layer)

                let mixer: [Float]
                if Fixture.layerTypes[layer] == "full_attention" {
                    let qg = Self.mm(w, p + "attn_q.weight", h, t: T)
                    let k = Self.mm(w, p + "attn_k.weight", h, t: T)
                    let v = Self.mm(w, p + "attn_v.weight", h, t: T)
                    var gated = [Float]()
                    for t in 0..<T {
                        let step = Qwen4FullAttentionRef.prep(
                            qg: Array(qg[(t * 8192)..<((t + 1) * 8192)]),
                            k: Array(k[(t * 512)..<((t + 1) * 512)]), v: Array(v[(t * 512)..<((t + 1) * 512)]),
                            qNorm: w(p + "attn_q_norm.weight"), kNorm: w(p + "attn_k_norm.weight"),
                            position: c.start + t)
                        kCache += step.k
                        vCache += step.v
                        let o = Qwen4FullAttentionRef.attend(q: step.q, kCache: kCache, vCache: vCache,
                                                             seqLen: c.start + t + 1)
                        gated += Qwen4FullAttentionRef.outputGate(attn: o, qg: Array(qg[(t * 8192)..<((t + 1) * 8192)]))
                    }
                    mixer = Self.mm(w, p + "attn_output.weight", gated, t: T)
                } else {
                    if ci == 0 && layer == 0 {
                        var wrongState = DN.State.zero
                        let wrong = Self.deltaNet(w, layer: layer, h: h, t: T, state: &wrongState, tiledOrder: false)
                        let e = Self.relError(try tap(c, "mixer_out", layer), wrong)
                        #expect(e > 0.2, "DeltaNet read in grouped order should not match (rel error \(e))")
                    }
                    mixer = Self.deltaNet(w, layer: layer, h: h, t: T, state: &dnState)
                }
                let mixerGPU = try tap(c, "mixer_out", layer)
                check.expect(mixerGPU, mixer, "mixer_out", layer: layer, bound: bound)
                let x2 = HC.inject(x: x, inject: attn.inject, o: mixerGPU, tokens: T)

                let mlp = Self.hyper(w, prefix: p + "hc_ffn", x: x2, t: T, dRows: 260)
                let h2 = try tap(c, "mlp_mix", layer)
                check.expect(h2, mlp.h, "mlp_mix", layer: layer, bound: bound)

                // Router: the GPU's top 8 are the CPU's (up to near ties), and
                // their weights are the softmax of those 8 logits.
                let routerLogits = Self.mm(w, p + "ffn_gate_inp.weight", h2, t: T)
                let idx = try tap(c, "router_idx", layer), wts = try tap(c, "router_w", layer)
                for t in 0..<T {
                    let l = Array(routerLogits[(t * 256)..<((t + 1) * 256)])
                    let eighth = l.sorted(by: >)[7]
                    let chosen = (0..<8).map { Int(idx[t * 8 + $0]) }
                    #expect(Set(chosen).count == 8)
                    for e in chosen { #expect(l[e] >= eighth - 1e-3, "layer \(layer) expert \(e) is not in the top 8") }
                    let m = chosen.map { l[$0] }.max()!
                    let ex = chosen.map { Foundation.exp(Double(l[$0] - m)) }
                    let sum = ex.reduce(0, +)
                    for k in 0..<8 {
                        #expect(abs(Float(ex[k] / sum) - wts[t * 8 + k]) < 2e-3, "layer \(layer) router weight \(k)")
                    }
                }

                // Shared expert (the routed experts are all zero here).
                let sg = Self.mm(w, p + "ffn_gate_shexp.weight", h2, t: T)
                let su = Self.mm(w, p + "ffn_up_shexp.weight", h2, t: T)
                let act = (0..<sg.count).map { Self.silu(sg[$0]) * su[$0] }
                let sd = Self.mm(w, p + "ffn_down_shexp.weight", act, t: T)
                let gate = Self.mm(w, p + "ffn_gate_inp_shexp.weight", h2, t: T)
                let mlpOut = (0..<(T * H)).map { Self.sigmoid(gate[$0 / H]) * sd[$0] }
                let mlpOutGPU = try tap(c, "mlp_out", layer)
                check.expect(mlpOutGPU, mlpOut, "mlp_out", layer: layer, bound: bound)

                let out = HC.inject(x: x2, inject: mlp.inject, o: mlpOutGPU, tokens: T)
                check.expect(try tap(c, "layer_out", layer), out, "layer_out", layer: layer, bound: bound)
            }
        }

        // Final mixer on the last token, then the head.
        for c in calls {
            let last = try tap(c, "layer_out", Fixture.numLayers - 1)
            let xLast = Array(last[((c.tokens.count - 1) * W)...])
            let final = Self.hyper(w, prefix: "output_hc", x: xLast, t: 1, dRows: 256,
                                   down: "output_hc_down.weight", up: "output_hc_up.weight")
            let finalGPU = try tap(c, "final_hidden", -1)
            check.expect(finalGPU, final.h, "final_hidden", layer: -1, bound: bound)
            check.expect(c.logits, Self.mm(w, "output.weight", finalGPU, t: 1), "logits", layer: -1, bound: bound)
        }

        print("[qwen4-v2-forward] worst rel error per block: "
              + check.worst.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " "))
        #expect(check.failures.isEmpty, "\(check.failures)")
        #expect(check.worst.count == 8)
    }

    // MARK: Format 2.0 files

    /// The n-gram table reads Q8_0 rows at the offsets it is given, not at
    /// packed ones: table h row i is file row `rowOffset[h] + i`.
    @Test func ngramRowsComeFromTheManifestsOffsets() throws {
        let headSizes: [UInt64] = [5, 3, 4]
        let rowOffsets: [UInt64] = [2, 9, 13]          // gaps before each table
        let totalRows = 20
        var rng = SplitMix64(seed: 0x9_6A11)
        let bytes = (0..<(totalRows * 136)).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ngram-\(UUID().uuidString).bin")
        try Data(bytes).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let table = try Qwen4NGramTable(url: url, headSizes: headSizes,
                                        headByteOffsets: rowOffsets.map { Int($0) * 136 })
        #expect(Qwen4NGramTable.rowBytes == 136)
        let ids: [UInt32] = [4, 0, 3, 1, 2, 2]          // two tokens of three heads
        var out = [UInt8](repeating: 0, count: ids.count * 136)
        try out.withUnsafeMutableBytes { try table.gather(ids: ids, into: $0.baseAddress!) }
        for (i, id) in ids.enumerated() {
            let fileRow = Int(rowOffsets[i % 3]) + Int(id)
            #expect(Array(out[(i * 136)..<((i + 1) * 136)]) == Array(bytes[(fileRow * 136)..<((fileRow + 1) * 136)]))
        }
    }
}
