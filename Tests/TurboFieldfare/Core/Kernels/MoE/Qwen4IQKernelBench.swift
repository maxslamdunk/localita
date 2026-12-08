import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareValidationSupport

/// Prototype decode kernels for GGUF codebook experts (IQ3_S, IQ2_XXS), timed
/// beside today's 4/5-bit affine kernels at the real Qwen4 shapes. Gate for
/// the IQ3_XXS expert plan: does codebook dequant keep the routed GPU time
/// where the bytes say it should be? Not production code; the kernels compile
/// from the source below at test time.
///
/// Skipped unless `QWEN4_KERNEL_BENCH` is set (on the phone, pass
/// `TEST_RUNNER_QWEN4_KERNEL_BENCH=1` to `xcodebuild test`). `checkAgainstCPU`
/// compares each variant with a CPU dequant before any timing is trusted.
///
/// Expert blob, as llama.cpp stores one expert of a `*_exps` tensor: gate
/// [512 rows x 8 blocks], then up, then down [2048 rows x 2 blocks]; a block
/// covers 256 inputs. Blocks are 110 B (IQ3_S) or 66 B (IQ2_XXS), so loads
/// are `ushort` or narrower (Metal/AGENTS.md, load-width rule).
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["QWEN4_KERNEL_BENCH"] != nil))
struct Qwen4IQKernelBench {
    static let d = 2048, f = 512
    static let repeats = 5

    enum Kind: String, CaseIterable {
        case iq3s, iq2xxs
        var blockBytes: Int { self == .iq3s ? 110 : 66 }
        var gateBytes: Int { Qwen4IQKernelBench.f * (Qwen4IQKernelBench.d / 256) * blockBytes }
        var downBytes: Int { Qwen4IQKernelBench.d * (Qwen4IQKernelBench.f / 256) * blockBytes }
        var stride: Int { 2 * gateBytes + downBytes }
    }

    /// Codebook storage, gate/up rows per phase-1 simdgroup, output rows per
    /// phase-2 threadgroup. `fakeGrid` replaces the codebook lookup with
    /// arithmetic: wrong values, a timing bound on what the lookups cost.
    struct Variant {
        let name: String
        let threadgroupTables: Bool
        let upRows: Int
        let downRows: Int
        var intSign = false
        var v2 = false
        var fakeGrid = false
    }
    static let variants = [
        Variant(name: "const-p1-r8", threadgroupTables: false, upRows: 1, downRows: 8),
        Variant(name: "tg-p1-r8-isign", threadgroupTables: true, upRows: 1, downRows: 8, intSign: true),
        Variant(name: "v2-const-isign", threadgroupTables: false, upRows: 1, downRows: 8, intSign: true, v2: true),
        Variant(name: "v2-tg-isign", threadgroupTables: true, upRows: 1, downRows: 8, intSign: true, v2: true),
        Variant(name: "v2-fake-isign", threadgroupTables: false, upRows: 1, downRows: 8, intSign: true, v2: true,
                fakeGrid: true),
    ]

    let context: MetalContext
    let device: MTLDevice
    let routed: Qwen4RoutedExperts

    init() throws {
        context = try MetalContext()
        device = context.device
        routed = try Qwen4RoutedExperts(context: context)
    }

    // MARK: Metal source

    static func source() -> String {
        let g3 = Qwen4IQBenchTables.iq3sGrid.map { String(format: "0x%08xu", $0) }.joined(separator: ",")
        let g2 = Qwen4IQBenchTables.iq2xxsGrid.map {
            String(format: "uint2(0x%08xu,0x%08xu)", UInt32($0 & 0xFFFF_FFFF), UInt32($0 >> 32))
        }.joined(separator: ",")
        return """
        #include <metal_stdlib>
        using namespace metal;

        struct BenchIQBlobs { device const uint8_t* blob[8]; };
        struct BenchIQOffs { uint gate; uint up; uint down; };

        constant uint bench_iq3s_grid[512] = { \(g3) };
        constant uint2 bench_iq2xxs_grid[256] = { \(g2) };

        static inline float bench_silu(float v) { return v / (1.0f + exp(-v)); }
        static inline uint bench_ksigns(uint s7) { return s7 | ((popcount(s7) & 1u) << 7); }
        #if BENCH_FAKE_GRID
        #define BENCH_G3(g, i) ((i) * 0x01010101u)
        #define BENCH_G2(g, i) uint2((i) * 0x01010101u)
        #else
        #define BENCH_G3(g, i) (g[i])
        #define BENCH_G2(g, i) (g[i])
        #endif
        // dot(grid bytes g4 with lanes negated where bits[0..3] are set, x).
        static inline float bench_sdot(uint g4, uint bits, float4 x) {
        #if BENCH_INT_SIGN
            // Spread the 4 bits to the low bit of each byte, make 0xFF masks, then
            // negate those bytes in place: (g ^ 0xFF) + 1. Grid bytes are 1..127.
            const uint m = ((bits * 0x00204081u) & 0x01010101u) * 0xFFu;
            return dot(float4(as_type<char4>((g4 ^ m) + (m & 0x01010101u))), x);
        #else
            return dot(float4(as_type<uchar4>(g4)), select(x, -x, bool4((bits & 1u) != 0u, (bits & 2u) != 0u,
                                                                     (bits & 4u) != 0u, (bits & 8u) != 0u)));
        #endif
        }

        // ---- IQ3_S: d half | qs[64] | qh[8] | signs[32] | scales[4] = 110 B ----
        // Sub-blocks 2p and 2p+1 (64 inputs) of one block against xr[0..15].
        template <typename G>
        static inline float bench_iq3s_pair(device const uint8_t* b, uint p, thread const float4* xr, G grid) {
            const float d = float(*(device const half*)b);
            device const ushort* qs = (device const ushort*)(b + 2u + 16u * p);
            const uint qh = *(device const ushort*)(b + 66u + 2u * p);
            device const ushort* sg = (device const ushort*)(b + 74u + 8u * p);
            const uint sc = b[106u + p];
            float total = 0.0f;
            for (uint h = 0; h < 2u; ++h) {
                const uint w0 = uint(qs[4u * h]) | (uint(qs[4u * h + 1u]) << 16);
                const uint w1 = uint(qs[4u * h + 2u]) | (uint(qs[4u * h + 3u]) << 16);
                const uint hb = (qh >> (8u * h)) & 0xFFu;
                const uint signs = uint(sg[2u * h]) | (uint(sg[2u * h + 1u]) << 16);
                float sum = 0.0f;
                for (uint m = 0; m < 8u; ++m) {
                    const uint qb = ((m < 4u ? w0 : w1) >> (8u * (m & 3u))) & 0xFFu;
                    const uint idx = qb | (((hb >> m) & 1u) << 8);
                    sum += bench_sdot(BENCH_G3(grid, idx), (signs >> (4u * m)) & 0xFu, xr[h * 8u + m]);
                }
                total = fma(d * float(1u + 2u * ((sc >> (4u * h)) & 0xFu)), sum, total);
            }
            return total;
        }

        // Half a sub-block (16 inputs) of a down row of two blocks.
        template <typename G>
        static inline float bench_iq3s_down_half(device const uint8_t* row, uint lane, device const float* a, G grid) {
            const uint b = lane >> 4, k = (lane >> 1) & 7u, h = lane & 1u;
            device const uint8_t* blk = row + b * 110u;
            const float d = float(*(device const half*)blk);
            device const ushort* qs = (device const ushort*)(blk + 2u + 8u * k + 4u * h);
            const uint qw = uint(qs[0]) | (uint(qs[1]) << 16);
            const uint hb = (uint(blk[66u + k]) >> (4u * h)) & 0xFu;
            const uint signs = *(device const ushort*)(blk + 74u + 4u * k + 2u * h);
            const uint sc = (uint(blk[106u + (k >> 1)]) >> (4u * (k & 1u))) & 0xFu;
            device const float4* av = (device const float4*)(a + b * 256u + k * 32u + h * 16u);
            float sum = 0.0f;
            for (uint m = 0; m < 4u; ++m) {
                const uint idx = ((qw >> (8u * m)) & 0xFFu) | (((hb >> m) & 1u) << 8);
                sum += bench_sdot(BENCH_G3(grid, idx), (signs >> (4u * m)) & 0xFu, av[m]);
            }
            return d * float(1u + 2u * sc) * sum;
        }

        // ---- IQ2_XXS: d half | qs[64] = 66 B; per sub-block 4 grid bytes + a word of 4x7 sign bits and a 4-bit scale ----
        template <typename G>
        static inline float bench_iq2xxs_pair(device const uint8_t* b, uint p, thread const float4* xr, G grid) {
            const float d = float(*(device const half*)b);
            device const ushort* q = (device const ushort*)(b + 2u + 16u * p);
            float total = 0.0f;
            for (uint h = 0; h < 2u; ++h) {
                const uint aux0 = uint(q[4u * h]) | (uint(q[4u * h + 1u]) << 16);
                const uint aux1 = uint(q[4u * h + 2u]) | (uint(q[4u * h + 3u]) << 16);
                float sum = 0.0f;
                for (uint l = 0; l < 4u; ++l) {
                    const uint2 gv = BENCH_G2(grid, (aux0 >> (8u * l)) & 0xFFu);
                    const uint s = bench_ksigns((aux1 >> (7u * l)) & 127u);
                    sum += bench_sdot(gv.x, s & 0xFu, xr[h * 8u + 2u * l]);
                    sum += bench_sdot(gv.y, s >> 4, xr[h * 8u + 2u * l + 1u]);
                }
                total = fma(d * (0.5f + float(aux1 >> 28)) * 0.25f, sum, total);
            }
            return total;
        }

        template <typename G>
        static inline float bench_iq2xxs_down_half(device const uint8_t* row, uint lane, device const float* a, G grid) {
            const uint b = lane >> 4, k = (lane >> 1) & 7u, h = lane & 1u;
            device const uint8_t* blk = row + b * 66u;
            const float d = float(*(device const half*)blk);
            device const ushort* q = (device const ushort*)(blk + 2u + 8u * k);
            const uint idx2 = q[h];
            const uint aux1 = uint(q[2]) | (uint(q[3]) << 16);
            device const float4* av = (device const float4*)(a + b * 256u + k * 32u + h * 16u);
            float sum = 0.0f;
            for (uint t = 0; t < 2u; ++t) {
                const uint2 gv = BENCH_G2(grid, (idx2 >> (8u * t)) & 0xFFu);
                const uint s = bench_ksigns((aux1 >> (7u * (2u * h + t))) & 127u);
                sum += bench_sdot(gv.x, s & 0xFu, av[2u * t]);
                sum += bench_sdot(gv.y, s >> 4, av[2u * t + 1u]);
            }
            return d * (0.5f + float(aux1 >> 28)) * 0.25f * sum;
        }

        // One sub-block (32 inputs) against xr[0..7]: lane-per-sub-block phase 1.
        template <typename G>
        static inline float bench_iq3s_sub(device const uint8_t* b, uint k, thread const float4* xr, G grid) {
            const float d = float(*(device const half*)b);
            device const ushort* qs = (device const ushort*)(b + 2u + 8u * k);
            const uint w0 = uint(qs[0]) | (uint(qs[1]) << 16);
            const uint w1 = uint(qs[2]) | (uint(qs[3]) << 16);
            const uint hb = b[66u + k];
            device const ushort* sg = (device const ushort*)(b + 74u + 4u * k);
            const uint signs = uint(sg[0]) | (uint(sg[1]) << 16);
            const uint sc = (uint(b[106u + (k >> 1)]) >> (4u * (k & 1u))) & 0xFu;
            float sum = 0.0f;
            for (uint m = 0; m < 8u; ++m) {
                const uint qb = ((m < 4u ? w0 : w1) >> (8u * (m & 3u))) & 0xFFu;
                sum += bench_sdot(BENCH_G3(grid, qb | (((hb >> m) & 1u) << 8)), (signs >> (4u * m)) & 0xFu, xr[m]);
            }
            return d * float(1u + 2u * sc) * sum;
        }

        template <typename G>
        static inline float bench_iq2xxs_sub(device const uint8_t* b, uint k, thread const float4* xr, G grid) {
            const float d = float(*(device const half*)b);
            device const ushort* q = (device const ushort*)(b + 2u + 8u * k);
            const uint aux0 = uint(q[0]) | (uint(q[1]) << 16);
            const uint aux1 = uint(q[2]) | (uint(q[3]) << 16);
            float sum = 0.0f;
            for (uint l = 0; l < 4u; ++l) {
                const uint2 gv = BENCH_G2(grid, (aux0 >> (8u * l)) & 0xFFu);
                const uint s = bench_ksigns((aux1 >> (7u * l)) & 127u);
                sum += bench_sdot(gv.x, s & 0xFu, xr[2u * l]);
                sum += bench_sdot(gv.y, s >> 4, xr[2u * l + 1u]);
            }
            return d * (0.5f + float(aux1 >> 28)) * 0.25f * sum;
        }

        #if BENCH_TG_TABLES
        #define BENCH_TABLES_IQ3S \\
            threadgroup uint tg_grid[512]; \\
            tg_grid[tid] = bench_iq3s_grid[tid]; tg_grid[tid + 256u] = bench_iq3s_grid[tid + 256u]; \\
            threadgroup_barrier(mem_flags::mem_threadgroup); \\
            threadgroup const uint* grid = tg_grid;
        #define BENCH_TABLES_IQ2XXS \\
            threadgroup uint2 tg_grid[256]; \\
            tg_grid[tid] = bench_iq2xxs_grid[tid]; \\
            threadgroup_barrier(mem_flags::mem_threadgroup); \\
            threadgroup const uint2* grid = tg_grid;
        #else
        #define BENCH_TABLES_IQ3S constant const uint* grid = bench_iq3s_grid;
        #define BENCH_TABLES_IQ2XXS constant const uint2* grid = bench_iq2xxs_grid;
        #endif

        // Phase 1: acts[slot, f] = silu(gate . x) * (up . x). BENCH_UP_ROWS rows per
        // simdgroup, 8 simdgroups per threadgroup; lane = block (lane / 4) and
        // sub-block pair (lane % 4). The rows of a simdgroup share its x registers.
        #define BENCH_PHASE1(NAME, TABLES, PAIR, BLK) \\
        kernel void NAME(device const BenchIQBlobs& routed [[buffer(0)]], \\
                         constant BenchIQOffs& offs [[buffer(1)]], \\
                         device const float* x [[buffer(2)]], \\
                         device float* acts [[buffer(3)]], \\
                         constant uint& slot_count [[buffer(4)]], \\
                         uint tg_idx [[threadgroup_position_in_grid]], \\
                         uint tid [[thread_index_in_threadgroup]], \\
                         uint sg_idx [[simdgroup_index_in_threadgroup]], \\
                         uint lane [[thread_index_in_simdgroup]]) { \\
            TABLES \\
            const uint row0 = (tg_idx * 8u + sg_idx) * uint(BENCH_UP_ROWS); \\
            if (row0 >= slot_count * 512u) return; \\
            const uint slot = row0 / 512u; \\
            const uint blk = lane >> 2, p = lane & 3u; \\
            device const float4* xv = (device const float4*)(x + blk * 256u + p * 64u); \\
            float4 xr[16]; \\
            for (uint i = 0; i < 16u; ++i) xr[i] = xv[i]; \\
            device const uint8_t* base = routed.blob[slot]; \\
            for (uint r = 0; r < uint(BENCH_UP_ROWS); ++r) { \\
                const uint row = row0 % 512u + r; \\
                const uint off = row * (8u * BLK) + blk * BLK; \\
                const float g = simd_sum(PAIR(base + offs.gate + off, p, xr, grid)); \\
                const float u = simd_sum(PAIR(base + offs.up + off, p, xr, grid)); \\
                if (lane == 0) acts[slot * 512u + row] = bench_silu(g) * u; \\
            } \\
        }

        // Phase 1, lane per sub-block: lane = block (lane / 8, plus 4 on the second
        // pass) and sub-block (lane % 8); x streams in 32 values per pass.
        #define BENCH_PHASE1_V2(NAME, TABLES, SUB, BLK) \\
        kernel void NAME(device const BenchIQBlobs& routed [[buffer(0)]], \\
                         constant BenchIQOffs& offs [[buffer(1)]], \\
                         device const float* x [[buffer(2)]], \\
                         device float* acts [[buffer(3)]], \\
                         constant uint& slot_count [[buffer(4)]], \\
                         uint tg_idx [[threadgroup_position_in_grid]], \\
                         uint tid [[thread_index_in_threadgroup]], \\
                         uint sg_idx [[simdgroup_index_in_threadgroup]], \\
                         uint lane [[thread_index_in_simdgroup]]) { \\
            TABLES \\
            const uint rowg = tg_idx * 8u + sg_idx; \\
            if (rowg >= slot_count * 512u) return; \\
            const uint slot = rowg / 512u, row = rowg % 512u; \\
            const uint k = lane & 7u; \\
            device const uint8_t* base = routed.blob[slot]; \\
            device const uint8_t* g_row = base + offs.gate + row * (8u * BLK); \\
            device const uint8_t* u_row = base + offs.up + row * (8u * BLK); \\
            float g = 0.0f, u = 0.0f; \\
            for (uint it = 0; it < 2u; ++it) { \\
                const uint blk = it * 4u + (lane >> 3); \\
                device const float4* xv = (device const float4*)(x + blk * 256u + k * 32u); \\
                float4 xr[8]; \\
                for (uint i = 0; i < 8u; ++i) xr[i] = xv[i]; \\
                g += SUB(g_row + blk * BLK, k, xr, grid); \\
                u += SUB(u_row + blk * BLK, k, xr, grid); \\
            } \\
            g = simd_sum(g); u = simd_sum(u); \\
            if (lane == 0) acts[slot * 512u + row] = bench_silu(g) * u; \\
        }

        // Phase 2: y[d] = sum_slot w[slot] * (down_slot[d] . acts[slot]); one simdgroup
        // per slot, BENCH_DOWN_ROWS outputs per threadgroup, partials summed in slot order.
        #define BENCH_PHASE2(NAME, TABLES, HALF, BLK) \\
        kernel void NAME(device const BenchIQBlobs& routed [[buffer(0)]], \\
                         constant BenchIQOffs& offs [[buffer(1)]], \\
                         device const float* acts [[buffer(2)]], \\
                         device const float* routing_w [[buffer(3)]], \\
                         device float* y [[buffer(4)]], \\
                         uint tg_idx [[threadgroup_position_in_grid]], \\
                         uint tid [[thread_index_in_threadgroup]], \\
                         uint sg_idx [[simdgroup_index_in_threadgroup]], \\
                         uint lane [[thread_index_in_simdgroup]]) { \\
            threadgroup float partial[8 * BENCH_DOWN_ROWS]; \\
            TABLES \\
            const float w = routing_w[sg_idx]; \\
            device const uint8_t* base = routed.blob[sg_idx] + offs.down; \\
            device const float* a = acts + sg_idx * 512u; \\
            for (uint r = 0; r < uint(BENCH_DOWN_ROWS); ++r) { \\
                const uint d = tg_idx * uint(BENCH_DOWN_ROWS) + r; \\
                float v = 0.0f; \\
                if (w != 0.0f) v = simd_sum(HALF(base + d * (2u * BLK), lane, a, grid)); \\
                if (lane == 0) partial[r * 8u + sg_idx] = w * v; \\
            } \\
            threadgroup_barrier(mem_flags::mem_threadgroup); \\
            if (sg_idx == 0 && lane < uint(BENCH_DOWN_ROWS)) { \\
                float sum = 0.0f; \\
                for (uint i = 0; i < 8u; ++i) sum += partial[lane * 8u + i]; \\
                y[tg_idx * uint(BENCH_DOWN_ROWS) + lane] = sum; \\
            } \\
        }

        #if BENCH_P1_V2
        BENCH_PHASE1_V2(bench_iq3s_phase1, BENCH_TABLES_IQ3S, bench_iq3s_sub, 110u)
        BENCH_PHASE1_V2(bench_iq2xxs_phase1, BENCH_TABLES_IQ2XXS, bench_iq2xxs_sub, 66u)
        #else
        BENCH_PHASE1(bench_iq3s_phase1, BENCH_TABLES_IQ3S, bench_iq3s_pair, 110u)
        BENCH_PHASE1(bench_iq2xxs_phase1, BENCH_TABLES_IQ2XXS, bench_iq2xxs_pair, 66u)
        #endif
        BENCH_PHASE2(bench_iq3s_phase2, BENCH_TABLES_IQ3S, bench_iq3s_down_half, 110u)
        BENCH_PHASE2(bench_iq2xxs_phase2, BENCH_TABLES_IQ2XXS, bench_iq2xxs_down_half, 66u)
        """
    }

    struct Pipelines {
        let phase1: MTLComputePipelineState
        let phase2: MTLComputePipelineState
    }

    func pipelines(_ kind: Kind, _ v: Variant) throws -> Pipelines {
        let options = MTLCompileOptions()
        options.preprocessorMacros = [
            "BENCH_TG_TABLES": NSNumber(value: v.threadgroupTables ? 1 : 0),
            "BENCH_DOWN_ROWS": NSNumber(value: v.downRows),
            "BENCH_UP_ROWS": NSNumber(value: v.upRows),
            "BENCH_FAKE_GRID": NSNumber(value: v.fakeGrid ? 1 : 0),
            "BENCH_INT_SIGN": NSNumber(value: v.intSign ? 1 : 0),
            "BENCH_P1_V2": NSNumber(value: v.v2 ? 1 : 0),
        ]
        let lib = try device.makeLibrary(source: Self.source(), options: options)
        func pso(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: try #require(lib.makeFunction(name: name)))
        }
        return Pipelines(phase1: try pso("bench_\(kind.rawValue)_phase1"),
                         phase2: try pso("bench_\(kind.rawValue)_phase2"))
    }

    // MARK: Buffers

    func buffer(_ length: Int, fill: (UnsafeMutableRawPointer) -> Void = { _ in }) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        fill(b.contents())
        return b
    }

    func floats(_ count: Int, seed: UInt64) throws -> MTLBuffer {
        try buffer(count * 4) { p in
            var rng = SplitMix64(seed: seed)
            let f = p.bindMemory(to: Float.self, capacity: count)
            for i in 0..<count { f[i] = rng.uniform(-1, 1) }
        }
    }

    /// Random block bytes with each block's FP16 `d` set to a finite value.
    func expertBlob(_ kind: Kind, seed: UInt64) throws -> MTLBuffer {
        try buffer(kind.stride) { p in
            var rng = SplitMix64(seed: seed)
            let words = p.bindMemory(to: UInt64.self, capacity: kind.stride / 8)
            for i in 0..<(kind.stride / 8) { words[i] = rng.next() }
            for off in stride(from: 0, to: kind.stride, by: kind.blockBytes) {
                let dv = Float16(rng.uniform(0.002, 0.02))
                p.storeBytes(of: dv.bitPattern, toByteOffset: off, as: UInt16.self)
            }
        }
    }

    func offsets(_ kind: Kind) -> [UInt32] {
        [0, UInt32(kind.gateBytes), UInt32(2 * kind.gateBytes)]
    }

    func encode(_ p: Pipelines, _ kind: Kind, _ v: Variant, cb: MTLCommandBuffer, arg: MTLBuffer,
                blobs: [MTLBuffer], x: MTLBuffer, acts: MTLBuffer, w: MTLBuffer, y: MTLBuffer,
                phase1: Bool = true, phase2: Bool = true) {
        var offs = offsets(kind)
        if phase1 {
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(p.phase1)
            enc.setBuffer(arg, offset: 0, index: 0)
            for b in blobs { enc.useResource(b, usage: .read) }
            enc.setBytes(&offs, length: 12, index: 1)
            enc.setBuffer(x, offset: 0, index: 2)
            enc.setBuffer(acts, offset: 0, index: 3)
            var slots: UInt32 = 8
            enc.setBytes(&slots, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 8 * Self.f / (8 * (v.v2 ? 1 : v.upRows)), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
        }
        if phase2 {
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(p.phase2)
            enc.setBuffer(arg, offset: 0, index: 0)
            for b in blobs { enc.useResource(b, usage: .read) }
            enc.setBytes(&offs, length: 12, index: 1)
            enc.setBuffer(acts, offset: 0, index: 2)
            enc.setBuffer(w, offset: 0, index: 3)
            enc.setBuffer(y, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: Self.d / v.downRows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
        }
    }

    // MARK: CPU reference

    static func half(_ p: UnsafeRawPointer, _ off: Int) -> Float {
        Float(Float16(bitPattern: p.loadUnaligned(fromByteOffset: off, as: UInt16.self)))
    }

    /// One 256-value block, as llama.cpp's `dequantize_row_iq3_s` / `_iq2_xxs`.
    static func dequantBlock(_ kind: Kind, _ p: UnsafeRawPointer, _ out: inout [Float], _ at: Int) {
        let b = p.assumingMemoryBound(to: UInt8.self)
        let d = half(p, 0)
        switch kind {
        case .iq3s:
            for k in 0..<8 {
                let sc = Int(b[106 + k / 2] >> UInt8(4 * (k % 2))) & 0xF
                let db = d * Float(1 + 2 * sc)
                let qh = Int(b[66 + k])
                for m in 0..<8 {
                    let idx = Int(b[2 + 8 * k + m]) | (((qh >> m) & 1) << 8)
                    let g = Qwen4IQBenchTables.iq3sGrid[idx]
                    for j in 0..<4 {
                        let v = 4 * m + j
                        let neg = (Int(b[74 + 4 * k + v / 8]) >> (v % 8)) & 1 == 1
                        let q = Float((g >> UInt32(8 * j)) & 0xFF)
                        out[at + 32 * k + v] = db * q * (neg ? -1 : 1)
                    }
                }
            }
        case .iq2xxs:
            for k in 0..<8 {
                let aux0 = p.loadUnaligned(fromByteOffset: 2 + 8 * k, as: UInt32.self)
                let aux1 = p.loadUnaligned(fromByteOffset: 6 + 8 * k, as: UInt32.self)
                let db = d * (0.5 + Float(aux1 >> 28)) * 0.25
                for l in 0..<4 {
                    let g = Qwen4IQBenchTables.iq2xxsGrid[Int((aux0 >> UInt32(8 * l)) & 0xFF)]
                    let s7 = Int((aux1 >> UInt32(7 * l)) & 127)
                    let signs = s7 | ((s7.nonzeroBitCount & 1) << 7)
                    for j in 0..<8 {
                        let q = Float((g >> UInt64(8 * j)) & 0xFF)
                        out[at + 32 * k + 8 * l + j] = db * q * ((signs >> j) & 1 == 1 ? -1 : 1)
                    }
                }
            }
        }
    }

    /// Rows x cols matrix starting at `offset` of the blob.
    static func dequant(_ kind: Kind, _ blob: MTLBuffer, offset: Int, rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        let p = UnsafeRawPointer(blob.contents())
        for r in 0..<rows {
            for c in 0..<(cols / 256) {
                dequantBlock(kind, p + offset + (r * (cols / 256) + c) * kind.blockBytes, &out, r * cols + c * 256)
            }
        }
        return out
    }

    // MARK: Tests

    @Test func checkAgainstCPU() throws {
        for kind in Kind.allCases {
            let blobs = try (0..<8).map { try expertBlob(kind, seed: UInt64(10 + $0)) }
            let arg = try #require(routed.makeRoutedArgumentBuffer(routedBlobs: blobs))
            let x = try floats(Self.d, seed: 3)
            let routingW: [Float] = [0.3, 0.2, 0.15, 0.1, 0.1, 0.08, 0.05, 0.02]
            let w = try buffer(32) { p in
                let f = p.bindMemory(to: Float.self, capacity: 8)
                for i in 0..<8 { f[i] = routingW[i] }
            }
            let xs = Array(UnsafeBufferPointer(start: x.contents().bindMemory(to: Float.self, capacity: Self.d), count: Self.d))
            // CPU: acts and y.
            var refActs = [Float](repeating: 0, count: 8 * Self.f)
            var refY = [Double](repeating: 0, count: Self.d)
            for s in 0..<8 {
                let gate = Self.dequant(kind, blobs[s], offset: 0, rows: Self.f, cols: Self.d)
                let up = Self.dequant(kind, blobs[s], offset: kind.gateBytes, rows: Self.f, cols: Self.d)
                let down = Self.dequant(kind, blobs[s], offset: 2 * kind.gateBytes, rows: Self.d, cols: Self.f)
                for r in 0..<Self.f {
                    var g = 0.0, u = 0.0
                    for c in 0..<Self.d {
                        g += Double(gate[r * Self.d + c]) * Double(xs[c])
                        u += Double(up[r * Self.d + c]) * Double(xs[c])
                    }
                    refActs[s * Self.f + r] = Float(g / (1 + exp(-g)) * u)
                }
                for r in 0..<Self.d {
                    var acc = 0.0
                    for c in 0..<Self.f { acc += Double(down[r * Self.f + c]) * Double(refActs[s * Self.f + c]) }
                    refY[r] += Double(routingW[s]) * acc
                }
            }
            for v in Self.variants where !v.fakeGrid {
                let p = try pipelines(kind, v)
                let y = try buffer(Self.d * 4)
                let acts1 = try buffer(8 * Self.f * 4)
                let cb1 = try #require(context.queue.makeCommandBuffer())
                encode(p, kind, v, cb: cb1, arg: arg, blobs: blobs, x: x, acts: acts1, w: w, y: y, phase2: false)
                cb1.commit(); cb1.waitUntilCompleted()
                let a1 = acts1.contents().bindMemory(to: Float.self, capacity: 8 * Self.f)
                var actErr: Float = 0, actMax: Float = 0
                for i in 0..<(8 * Self.f) {
                    actErr = max(actErr, abs(a1[i] - refActs[i]))
                    actMax = max(actMax, abs(refActs[i]))
                }
                // Phase 2 runs on the CPU's acts, so its error is its own.
                let acts = try buffer(8 * Self.f * 4) { dst in
                    refActs.withUnsafeBytes { dst.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                }
                let cb2 = try #require(context.queue.makeCommandBuffer())
                encode(p, kind, v, cb: cb2, arg: arg, blobs: blobs, x: x, acts: acts, w: w, y: y, phase1: false)
                cb2.commit(); cb2.waitUntilCompleted()
                let gy = y.contents().bindMemory(to: Float.self, capacity: Self.d)
                var yErr: Double = 0, yMax: Double = 0
                for i in 0..<Self.d {
                    yErr = max(yErr, abs(Double(gy[i]) - refY[i]))
                    yMax = max(yMax, abs(refY[i]))
                }
                print(String(format: "[qwen4-iq-check] %@/%@ acts max_err=%.3g of max %.3g, y max_err=%.3g of max %.3g",
                             kind.rawValue, v.name, actErr, actMax, yErr, yMax))
                fflush(stdout)
                #expect(actErr <= 1e-4 * actMax + 1e-6)
                #expect(yErr <= 1e-4 * yMax + 1e-6)
            }
        }
    }

    /// Median GPU microseconds per iteration.
    func time(_ name: String, iterations: Int, bytesPerIteration: Int,
              _ encode: (MTLCommandBuffer, Int) -> Void) throws -> Double {
        if let cb = context.queue.makeCommandBuffer() {
            encode(cb, 0); cb.commit(); cb.waitUntilCompleted()
        }
        var samples: [Double] = []
        for _ in 0..<Self.repeats {
            let cb = try #require(context.queue.makeCommandBuffer())
            for i in 0..<iterations { encode(cb, i) }
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            samples.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(iterations))
        }
        samples.sort()
        let us = samples[samples.count / 2]
        print(String(format: "[qwen4-iq-bench] %@ us=%.2f min=%.2f max=%.2f GB/s=%.1f MB=%.2f",
                     name, us, samples.first!, samples.last!,
                     Double(bytesPerIteration) / (us * 1e-6) / 1e9, Double(bytesPerIteration) / 1e6))
        fflush(stdout)
        return us
    }

    /// Today's 4/5-bit kernels, then each codebook variant, then today's again
    /// (drift check). Six blob sets per kind, larger than the GPU's caches.
    @Test func routedTimings() throws {
        let sets = 6, n = 80
        let x = try floats(Self.d, seed: 7)
        let acts = try floats(8 * Self.f, seed: 8)
        let w = try buffer(32) { p in
            let f = p.bindMemory(to: Float.self, capacity: 8)
            for i in 0..<8 { f[i] = 0.125 }
        }
        let y = try buffer(Self.d * 4)

        // Today's affine blobs with finite scales (2^-7 as BF16 0x3C00) and zero biases.
        let o = Qwen4ExpertLayout.offsets()
        let affineStride = Qwen4ExpertLayout.stride()
        var affine: [[MTLBuffer]] = [], affineArgs: [MTLBuffer] = []
        for s in 0..<sets {
            let set = try (0..<8).map { k -> MTLBuffer in
                try buffer(affineStride) { p in
                    var rng = SplitMix64(seed: UInt64(100 + s * 8 + k))
                    let words = p.bindMemory(to: UInt64.self, capacity: affineStride / 8)
                    for i in 0..<(affineStride / 8) { words[i] = rng.next() }
                    for (sOff, bOff, end) in [(Int(o.gateSOff), Int(o.gateBOff), Int(o.upWOff)),
                                              (Int(o.upSOff), Int(o.upBOff), Int(o.downWOff)),
                                              (Int(o.downSOff), Int(o.downBOff), affineStride)] {
                        for off in stride(from: sOff, to: end, by: 2) {
                            p.storeBytes(of: off < bOff ? UInt16(0x3C00) : 0, toByteOffset: off, as: UInt16.self)
                        }
                    }
                }
            }
            affine.append(set)
            affineArgs.append(try #require(routed.makeRoutedArgumentBuffer(routedBlobs: set)))
        }
        func runAffine(_ tag: String) throws {
            let gateUp = 8 * Int(o.downWOff), down = 8 * (affineStride - Int(o.downWOff))
            _ = try time("affine-4/4/5 \(tag) phase1", iterations: n, bytesPerIteration: gateUp) { cb, i in
                routed.encodePhase1(commandBuffer: cb, routedArgBuffer: affineArgs[i % sets], routedBlobs: affine[i % sets],
                                    offsets: o, x: x, acts: acts, d: 2048, f: 512, slotCount: 8)
            }
            _ = try time("affine-4/4/5 \(tag) phase2", iterations: n, bytesPerIteration: down) { cb, i in
                routed.encodePhase2(commandBuffer: cb, routedArgBuffer: affineArgs[i % sets], routedBlobs: affine[i % sets],
                                    offsets: o, acts: acts, routingWeights: w, y: y, d: 2048, accumulate: false)
            }
            _ = try time("affine-4/4/5 \(tag) both", iterations: n, bytesPerIteration: 8 * affineStride) { cb, i in
                routed.encode(commandBuffer: cb, routedArgBuffer: affineArgs[i % sets], routedBlobs: affine[i % sets],
                              x: x, acts: acts, routingWeights: w, y: y)
            }
        }

        try runAffine("first")
        for kind in Kind.allCases {
            var blobs: [[MTLBuffer]] = [], args: [MTLBuffer] = []
            for s in 0..<sets {
                let set = try (0..<8).map { try expertBlob(kind, seed: UInt64(500 + s * 8 + $0)) }
                blobs.append(set)
                args.append(try #require(routed.makeRoutedArgumentBuffer(routedBlobs: set)))
            }
            for v in Self.variants {
                let p = try pipelines(kind, v)
                let label = "\(kind.rawValue)/\(v.name)"
                _ = try time("\(label) phase1", iterations: n, bytesPerIteration: 8 * 2 * kind.gateBytes) { cb, i in
                    encode(p, kind, v, cb: cb, arg: args[i % sets], blobs: blobs[i % sets],
                           x: x, acts: acts, w: w, y: y, phase2: false)
                }
                _ = try time("\(label) phase2", iterations: n, bytesPerIteration: 8 * kind.downBytes) { cb, i in
                    encode(p, kind, v, cb: cb, arg: args[i % sets], blobs: blobs[i % sets],
                           x: x, acts: acts, w: w, y: y, phase1: false)
                }
                _ = try time("\(label) both", iterations: n, bytesPerIteration: 8 * kind.stride) { cb, i in
                    encode(p, kind, v, cb: cb, arg: args[i % sets], blobs: blobs[i % sets],
                           x: x, acts: acts, w: w, y: y)
                }
            }
        }
        try runAffine("last")
    }
}
