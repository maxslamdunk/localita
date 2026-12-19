// Reference activations from llama.cpp's `qwen4exp` graph, in the format of
// results/benchmark-results-2026-12-04-qwen4-port/reference_dump.py, so the runtime's layer check
// and compare_dumps.py read both alike.
//
// Feeds token ids directly (no tokenizer), prefill in one ubatch with logits for every position,
// then greedy decode. An eval callback copies named graph tensors out as they are computed:
//
//   llama.cpp tensor (per layer L)          dump key              shape
//   l_last-L                                layer_out.L           [T, 8192]  4 HC streams, stream-major
//   hc_mixed-L, 1st in the layer            attn_mix.L            [T, 2048]
//   hc_inject-L, 1st                        attn_inject.L         [T, 4]     pre-sigmoid, already * 1/hc
//   attn_output-L / linear_attn_out-L       mixer_out.L           [T, 2048]
//   hc_mixed-L, 2nd                         mlp_mix.L             [T, 2048]
//   hc_inject-L, 2nd                        mlp_inject.L          [T, 4]
//   ffn_moe_topk-L                          router_idx.L          [T, 8]     unordered (as f32, like the HF dump)
//   ffn_moe_weights_norm-L                  router_w.L            [T, 8]     same order as router_idx
//   ffn_out-L                               mlp_out.L             [T, 2048]  routed + gated shared expert
//   ple_gated_value-1 + ple_conv_out-1      ple_out.1             [T, 8192]  the PLE delta, as the HF hook records it
//   indexer_sel-L                           not kept (prompts here are under the 2,051-token budget)
//   result_norm                             final_hidden          [T, 2048]
//
// Build (against a llama.cpp build tree with shared libraries):
//   c++ -O2 -std=c++17 llama_dump.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o llama_dump
// Run:
//   llama_dump --model <split 1, split 2 linked beside it> --prompts prompts.json --out <dir>
//       [--decode-steps 16] [--layers-decode 2] [--full-logit-stride 16] [--kv f32|f16] [--fa 0|1]
//       [--ngl 999] [--threads N] [--case name]
// prompts.json: {"case": {"ids": [...], ...}, ...} (the "ids" of each entry are read; nothing else).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

// ---------------------------------------------------------------------------------------------
// Minimal prompts.json reader: top-level object of objects, each with an "ids" integer array.

static std::map<std::string, std::vector<int32_t>> read_prompts(const std::string & path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::stringstream ss; ss << f.rdbuf();
    const std::string s = ss.str();
    std::map<std::string, std::vector<int32_t>> out;
    size_t i = s.find('{') + 1;
    int depth = 1;
    std::string key;
    while (i < s.size() && depth > 0) {
        char c = s[i];
        if (c == '"') {
            size_t j = s.find('"', i + 1);
            std::string tok = s.substr(i + 1, j - i - 1);
            i = j + 1;
            if (depth == 1) { key = tok; continue; }
            if (depth == 2 && tok == "ids") {
                size_t a = s.find('[', i), b = s.find(']', a);
                std::vector<int32_t> ids;
                std::stringstream arr(s.substr(a + 1, b - a - 1));
                std::string num;
                while (std::getline(arr, num, ',')) ids.push_back((int32_t) std::stol(num));
                out[key] = ids;
                i = b + 1;
            }
            continue;
        }
        if (c == '{' || c == '[') depth++;
        if (c == '}' || c == ']') depth--;
        i++;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Writer: raw little-endian arrays + manifest.json

struct Array { std::string file, dtype; std::vector<int64_t> shape; };

struct Writer {
    std::string dir;
    std::map<std::string, Array> manifest;
    explicit Writer(const std::string & d) : dir(d) { mkdir(d.c_str(), 0755); }
    void write(const std::string & name, const void * data, size_t elem, size_t n, const char * dtype,
               std::vector<int64_t> shape) {
        const std::string fname = name + "." + dtype;
        FILE * f = fopen((dir + "/" + fname).c_str(), "wb");
        fwrite(data, elem, n, f);
        fclose(f);
        manifest[name] = {fname, dtype, shape};
    }
    void f32(const std::string & name, const std::vector<float> & v, std::vector<int64_t> shape) {
        write(name, v.data(), 4, v.size(), "f32", shape);
    }
    void i32(const std::string & name, const std::vector<int32_t> & v, std::vector<int64_t> shape) {
        write(name, v.data(), 4, v.size(), "i32", shape);
    }
    void close(const std::string & extra_json) {
        FILE * f = fopen((dir + "/manifest.json").c_str(), "w");
        fprintf(f, "{\n \"arrays\": {\n");
        size_t k = 0;
        for (auto & [name, a] : manifest) {
            fprintf(f, "  \"%s\": {\"dtype\": \"%s\", \"file\": \"%s\", \"shape\": [", name.c_str(), a.dtype.c_str(),
                    a.file.c_str());
            for (size_t i = 0; i < a.shape.size(); i++) fprintf(f, "%s%lld", i ? ", " : "", (long long) a.shape[i]);
            fprintf(f, "]}%s\n", ++k < manifest.size() ? "," : "");
        }
        fprintf(f, " },\n%s\n}\n", extra_json.c_str());
        fclose(f);
    }
};

// ---------------------------------------------------------------------------------------------
// Eval callback: capture the tensors above, as f32 in ggml's natural order (ne0 fastest)

struct Captured { std::vector<float> v; int64_t ne[4]; };

struct Capture {
    bool on = false;
    std::map<std::string, Captured> got;       // dump key -> data
    std::map<std::string, int> seen;           // llama.cpp name -> count within this decode call
    std::vector<uint8_t> buf;

    static bool split_name(const char * n, std::string & base, int & il) {
        const char * dash = strrchr(n, '-');
        if (!dash || !dash[1]) { base = n; il = -1; return true; }
        char * end;
        long v = strtol(dash + 1, &end, 10);
        if (*end) { base = n; il = -1; return true; }
        base.assign(n, dash - n);
        il = (int) v;
        return true;
    }

    std::string key_for(const char * name, bool count) {
        std::string base; int il;
        split_name(name, base, il);
        const std::string L = std::to_string(il);
        if (base == "l_last") return "layer_out." + L;
        if (base == "attn_output" || base == "linear_attn_out") return "mixer_out." + L;
        if (base == "ffn_out") return "mlp_out." + L;
        if (base == "ffn_moe_topk") return "router_idx." + L;
        if (base == "ffn_moe_weights_norm") return "router_w." + L;
        if (base == "ple_gated_value") return "ple_gated." + L;
        if (base == "ple_conv_out") return "ple_conv." + L;
        if (base == "result_norm") return "final_hidden";
        if (base == "hc_mixed" || base == "hc_inject") {
            if (il < 0) return "";
            int n = count ? seen[name]++ : seen[name] - 1;
            const char * which = n == 0 ? "attn" : "mlp";
            return std::string(which) + (base == "hc_mixed" ? "_mix." : "_inject.") + L;
        }
        return "";
    }

    bool want(ggml_tensor * t) {
        std::string base; int il;
        split_name(t->name, base, il);
        static const char * names[] = {"l_last", "attn_output", "linear_attn_out", "ffn_out", "ffn_moe_topk",
                                       "ffn_moe_weights_norm", "ple_gated_value", "ple_conv_out", "result_norm",
                                       "hc_mixed", "hc_inject"};
        for (auto * n : names) if (base == n) return true;
        return false;
    }

    void take(ggml_tensor * t) {
        // hc_mixed/hc_inject appear twice per layer under one name; count them in graph order.
        // ffn_out is named twice on one tensor, so it may be offered twice: the later copy wins (same data).
        const std::string key = key_for(t->name, true);
        if (key.empty()) return;
        const size_t nb = ggml_nbytes(t);
        buf.resize(nb);
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
        Captured c;
        for (int i = 0; i < 4; i++) c.ne[i] = t->ne[i];
        c.v.resize(ggml_nelements(t));
        size_t k = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
        for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
        for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
            const uint8_t * p = buf.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
            float x;
            switch (t->type) {
                case GGML_TYPE_F32: memcpy(&x, p, 4); break;
                case GGML_TYPE_F16: x = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p); break;
                case GGML_TYPE_BF16: x = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p); break;
                case GGML_TYPE_I32: { int32_t v; memcpy(&v, p, 4); x = (float) v; break; }
                default: fprintf(stderr, "unhandled type for %s\n", t->name); exit(1);
            }
            c.v[k++] = x;
        }
        got[key] = std::move(c);
    }
};

static bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * cap = (Capture *) ud;
    if (!cap->on) return !ask ? true : false;
    if (ask) return cap->want(t);
    if (cap->want(t)) cap->take(t);
    return true;
}

// ---------------------------------------------------------------------------------------------

struct Args {
    std::string model, prompts, out, only;
    int decode_steps = 16, layers_decode = 2, stride = 16, ngl = 999, fa = 0, ctx = 4096, threads = 0;
    std::string kv = "f32";
};

static void write_layers(Writer & w, Capture & cap, const std::string & prefix, int64_t T, int n_layer) {
    auto shape_of = [&](const Captured & c) -> std::vector<int64_t> {
        const int64_t per = c.v.size() / T;
        return {T, per};
    };
    for (auto & [key, c] : cap.got) {
        if (key.rfind("ple_gated.", 0) == 0 || key.rfind("ple_conv.", 0) == 0) continue;
        if ((int64_t) c.v.size() % T != 0) {
            fprintf(stderr, "%s: %zu values, not a multiple of %lld tokens\n", key.c_str(), c.v.size(), (long long) T);
            continue;
        }
        w.f32(prefix + key, c.v, shape_of(c));
    }
    // ple_out at the PLE layer: what the PLE block adds to the residual (gated value + conv output),
    // as in reference_dump.py, whose hook records the module output; the layer check adds layer_out.(L-1)
    for (int L = 1; L < n_layer; L++) {
        auto g = cap.got.find("ple_gated." + std::to_string(L));
        auto cv = cap.got.find("ple_conv." + std::to_string(L));
        if (g == cap.got.end() || cv == cap.got.end()) continue;
        std::vector<float> s(g->second.v.size());
        for (size_t i = 0; i < s.size(); i++) s[i] = g->second.v[i] + cv->second.v[i];
        w.f32(prefix + "ple_out." + std::to_string(L), s, {T, (int64_t) s.size() / T});
    }
}

static std::vector<std::pair<float, int32_t>> topk(const float * lg, int n_vocab, int k) {
    std::vector<std::pair<float, int32_t>> v(n_vocab);
    for (int i = 0; i < n_vocab; i++) v[i] = {lg[i], i};
    std::partial_sort(v.begin(), v.begin() + k, v.end(),
                      [](auto & a, auto & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    v.resize(k);
    return v;
}

int main(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (s == "--model") a.model = next();
        else if (s == "--prompts") a.prompts = next();
        else if (s == "--out") a.out = next();
        else if (s == "--case") a.only = next();
        else if (s == "--decode-steps") a.decode_steps = std::stoi(next());
        else if (s == "--layers-decode") a.layers_decode = std::stoi(next());
        else if (s == "--full-logit-stride") a.stride = std::stoi(next());
        else if (s == "--ngl") a.ngl = std::stoi(next());
        else if (s == "--fa") a.fa = std::stoi(next());
        else if (s == "--kv") a.kv = next();
        else if (s == "--ctx") a.ctx = std::stoi(next());
        else if (s == "--threads") a.threads = std::stoi(next());
        else { fprintf(stderr, "unknown argument %s\n", s.c_str()); return 1; }
    }
    if (a.model.empty() || a.prompts.empty() || a.out.empty()) {
        fprintf(stderr, "usage: llama_dump --model <gguf> --prompts <json> --out <dir> [...]\n");
        return 1;
    }
    mkdir(a.out.c_str(), 0755);
    const auto prompts = read_prompts(a.prompts);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;   // read everything up front (see the quant study's env.sh)
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.load_mtp = false;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    char arch[64] = {0}, nl[16] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch);
    llama_model_meta_val_str(model, (std::string(arch) + ".block_count").c_str(), nl, sizeof nl);
    const int n_layer = atoi(nl) - 1;  // the last block is the MTP head
    fprintf(stderr, "arch %s, %d layers, vocab %d\n", arch, n_layer, n_vocab);

    Capture cap;
    std::string summary = "{\n";
    size_t done = 0;
    for (auto & [name, ids] : prompts) {
        if (!a.only.empty() && name != a.only) continue;
        const int T = (int) ids.size();
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = a.ctx;
        cp.n_batch = cp.n_ubatch = std::max(T, 512);
        cp.n_seq_max = 1;
        cp.flash_attn_type = a.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = a.kv == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
        cp.cb_eval = eval_cb;
        cp.cb_eval_user_data = &cap;
        cp.no_perf = true;
        if (a.threads > 0) cp.n_threads = cp.n_threads_batch = a.threads;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

        Writer w(a.out + "/" + name);
        w.i32("input_ids", ids, {T});

        llama_batch b = llama_batch_init(T, 0, 1);
        for (int i = 0; i < T; i++) {
            b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = T;
        cap.got.clear(); cap.seen.clear(); cap.on = true;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "prefill failed\n"); return 1; }
        cap.on = false;
        write_layers(w, cap, "prefill.", T, n_layer);

        // logits: top-20 at every position, full rows at every `stride`-th position and the last
        std::vector<int32_t> top_ids; std::vector<float> top_vals, rows; std::vector<int32_t> row_pos;
        for (int i = 0; i < T; i++) {
            const float * lg = llama_get_logits_ith(ctx, i);
            for (auto & [v, id] : topk(lg, n_vocab, 20)) { top_ids.push_back(id); top_vals.push_back(v); }
            if (i % a.stride == 0 || i == T - 1) {
                rows.insert(rows.end(), lg, lg + n_vocab);
                row_pos.push_back(i);
            }
        }
        w.i32("prefill.top20_ids", top_ids, {T, 20});
        w.f32("prefill.top20_logits", top_vals, {T, 20});
        w.f32("prefill.logits_rows", rows, {(int64_t) row_pos.size(), n_vocab});
        w.i32("prefill.logits_rows_pos", row_pos, {(int64_t) row_pos.size()});
        const float * last = llama_get_logits_ith(ctx, T - 1);
        w.f32("prefill.logits_last", std::vector<float>(last, last + n_vocab), {n_vocab});

        // greedy decode
        int32_t nxt = topk(last, n_vocab, 1)[0].second;
        std::vector<int32_t> gen, dtop_ids, drouter; std::vector<float> dtop_vals;
        for (int step = 0; step < a.decode_steps; step++) {
            gen.push_back(nxt);
            llama_batch d = llama_batch_init(1, 0, 1);
            d.token[0] = nxt; d.pos[0] = T + step; d.n_seq_id[0] = 1; d.seq_id[0][0] = 0; d.logits[0] = 1;
            d.n_tokens = 1;
            cap.got.clear(); cap.seen.clear(); cap.on = true;
            if (llama_decode(ctx, d) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
            cap.on = false;
            llama_batch_free(d);
            const float * lg = llama_get_logits_ith(ctx, 0);
            for (auto & [v, id] : topk(lg, n_vocab, 20)) { dtop_ids.push_back(id); dtop_vals.push_back(v); }
            for (int L = 0; L < n_layer; L++) {
                auto it = cap.got.find("router_idx." + std::to_string(L));
                for (int k = 0; k < 8; k++) drouter.push_back(it == cap.got.end() ? -1 : (int32_t) it->second.v[k]);
            }
            if (step < a.layers_decode) {
                write_layers(w, cap, "decode" + std::to_string(step) + ".", 1, n_layer);
                w.f32("decode" + std::to_string(step) + ".logits", std::vector<float>(lg, lg + n_vocab), {n_vocab});
            }
            nxt = topk(lg, n_vocab, 1)[0].second;
        }
        const int64_t S = a.decode_steps;
        if (S) {
            w.i32("decode.generated_ids", gen, {S});
            w.i32("decode.top20_ids", dtop_ids, {S, 20});
            w.f32("decode.top20_logits", dtop_vals, {S, 20});
            w.i32("decode.router_idx", drouter, {S, n_layer, 8});
        }
        std::ostringstream extra;
        extra << " \"prompt\": \"" << name << "\", \"prompt_tokens\": " << T << ", \"decode_steps\": " << S
              << ", \"greedy\": true, \"source\": \"llama.cpp qwen4exp\", \"kv\": \"" << a.kv << "\", \"flash_attn\": "
              << a.fa << ", \"router_idx_order\": \"unordered\"";
        w.close(extra.str());
        summary += std::string(done++ ? ",\n" : "") + " \"" + name + "\": {\"generated_ids\": [";
        for (size_t i = 0; i < gen.size(); i++) summary += (i ? ", " : "") + std::to_string(gen[i]);
        summary += "]}";
        fprintf(stderr, "[%s] %d tokens, %lld decode steps\n", name.c_str(), T, (long long) S);
        llama_batch_free(b);
        llama_free(ctx);
    }
    summary += "\n}\n";
    std::ofstream(a.out + "/summary.json") << summary;
    llama_model_free(model);
    return 0;
}
