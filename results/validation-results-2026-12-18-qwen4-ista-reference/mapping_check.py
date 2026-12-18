#!/usr/bin/env python3
"""How each tensor of ISTA's GGUF relates to the unsloth MLX tensor the runtime reads today.

For every resident family, on a few layers (linear-attention 0, 1, 38 and full-attention 3, 39;
PLE on layer 1), dequantizes ISTA's tensor (gguf-py) and the MLX tensor (MLX affine, group 64,
as in `reference_dump.py`), and compares them by relative RMS, ||g - m|| / ||m||:

- per row, under the transform llama.cpp's converter is expected to have applied
  (`conversion/qwen4exp.py` and `conversion/qwen.py` at llama.cpp 845648f8), and under the identity;
- by block matching where rows (or columns) may be permuted: every GGUF block of B rows against
  every MLX block, and the argmin. This finds a permutation from the data instead of assuming one.

Unrelated rows give about 1.4, a 4-6-bit tensor against an 8-bit one about 0.02-0.1, BF16 against
8-bit about 0.005. Exact copies give 0.

    python -I mapping_check.py --gguf <split 1> --mlx <unsloth dir> [--ngram <split 2>] --out <json>

Needs numpy, torch, safetensors and gguf-py (llama.cpp's). Reads only the tensors it compares.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_header import read_header  # noqa: E402

NK, NV, DK, DV = 16, 32, 128, 128      # DeltaNet key heads, value heads, head dims


def load_reference_dump():
    for p in (HERE / "reference_dump.py",
              HERE.parents[1] / "results/benchmark-results-2026-12-04-qwen4-port/reference_dump.py"):
        if p.exists():
            spec = importlib.util.spec_from_file_location("reference_dump", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise FileNotFoundError("reference_dump.py")


RD = load_reference_dump()


# ----------------------------------------------------------------------------------------------
# Readers

class MLX:
    def __init__(self, d: Path):
        self.dir = d
        self.map = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self.h = {}

    def _handle(self, name):
        shard = self.map[name]
        if shard not in self.h:
            self.h[shard] = safe_open(str(self.dir / shard), framework="pt")
        return self.h[shard]

    def raw(self, name, rows=None):
        h = self._handle(name)
        if rows is None:
            return h.get_tensor(name)
        sl = h.get_slice(name)
        return torch.stack([sl[int(r):int(r) + 1][0] for r in rows]) if not isinstance(rows, slice) else sl[rows]

    def quantized(self, base):
        return base + ".scales" in self.map

    def dense(self, name, rows=None) -> np.ndarray:
        """FP32 [out, in] (or 1-D), dequantized when MLX-quantized. `rows`: a slice or an index list."""
        if name.endswith(".weight") and self.quantized(name[:-7]):
            b = name[:-7]
            w = self.raw(b + ".weight", rows)
            if w.dtype != torch.int32:
                w = w.view(torch.int32)
            s, z = self.raw(b + ".scales", rows), self.raw(b + ".biases", rows)
            return RD.dequant(w, s, z, RD.infer_bits(w, s)).numpy()
        return self.raw(name, rows).to(torch.float32).numpy()

    def bits(self, name):
        if name.endswith(".weight") and self.quantized(name[:-7]):
            b = name[:-7]
            w, s = self.raw(b + ".weight", slice(0, 1)), self.raw(b + ".scales", slice(0, 1))
            return RD.infer_bits(w.view(torch.int32) if w.dtype != torch.int32 else w, s)
        return str(self.raw(name).dtype).replace("torch.", "")


class GG:
    def __init__(self, path):
        self.path = path
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def info(self, name):
        t = self.t[name]
        return t.tensor_type.name, [int(x) for x in t.shape]

    def dense(self, name, rows=None) -> np.ndarray:
        """FP32, numpy order [ne1, ne0] (i.e. [out, in]); 1-D stays 1-D."""
        t = self.t[name]
        data = t.data if rows is None else t.data[rows]
        if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            return np.asarray(data, dtype=np.float32)
        return dequantize(np.asarray(data), t.tensor_type).astype(np.float32)

    def low16_zero(self, name):
        t = self.t[name]
        if t.tensor_type != GGMLQuantizationType.F32:
            return None
        return bool((np.asarray(t.data).view(np.uint32) & 0xFFFF == 0).all())


# ----------------------------------------------------------------------------------------------
# Metrics

def rel_rows(g: np.ndarray, m: np.ndarray) -> np.ndarray:
    g = g.reshape(g.shape[0], -1).astype(np.float64)
    m = m.reshape(m.shape[0], -1).astype(np.float64)
    return np.linalg.norm(g - m, axis=1) / np.maximum(np.linalg.norm(m, axis=1), 1e-30)


def rel_all(g, m) -> float:
    g, m = np.asarray(g, np.float64).ravel(), np.asarray(m, np.float64).ravel()
    return float(np.linalg.norm(g - m) / max(np.linalg.norm(m), 1e-30))


def summary(r: np.ndarray) -> dict:
    return {"median": float(np.median(r)), "p99": float(np.quantile(r, 0.99)), "max": float(r.max()),
            "min": float(r.min()), "n": int(r.size)}


def block_match(g: np.ndarray, m: np.ndarray, B: int) -> dict:
    """GGUF block i (B rows) against every MLX block j: argmin_j rel(g_i, m_j)."""
    gb = g.reshape(-1, B * g.shape[1]).astype(np.float64)
    mb = m.reshape(-1, B * m.shape[1]).astype(np.float64)
    gg = (gb * gb).sum(1)[:, None]
    mm = (mb * mb).sum(1)[None, :]
    d2 = np.maximum(gg + mm - 2 * gb @ mb.T, 0)
    rel = np.sqrt(d2) / np.sqrt(np.maximum(mm, 1e-30))
    arg = rel.argmin(1)
    srt = np.sort(rel, axis=1)
    return {"argmin": arg.tolist(), "best": srt[:, 0].tolist(), "second": srt[:, 1].tolist() if srt.shape[1] > 1 else []}


def vperm(nheads_v=NV, nk=NK) -> np.ndarray:
    """llama.cpp's tiled V-head order: GGUF value head n holds HF/MLX head (n % nk) * r + n // nk."""
    r = nheads_v // nk
    return np.array([(n % nk) * r + n // nk for n in range(nheads_v)])


def expand(perm: np.ndarray, width: int) -> np.ndarray:
    return (perm[:, None] * width + np.arange(width)[None, :]).ravel()


# ----------------------------------------------------------------------------------------------

class Report:
    def __init__(self):
        self.rows = []

    def add(self, family, layer, gname, gg: GG, mname, transform, g, m_pred, m_ident=None, match=None,
            expected_map=None, note=""):
        typ, dims = gg.info(gname)
        row = {"family": family, "layer": layer, "gguf": gname, "type": typ, "gguf_dims": dims,
               "mlx": mname, "transform": transform, "note": note}
        if g.ndim == 1:
            row["rel_pred"] = rel_all(g, m_pred)
            row["maxabs_pred"] = float(np.abs(g - m_pred).max())
            if m_ident is not None:
                row["rel_identity"] = rel_all(g, m_ident)
        else:
            row["rel_pred_rows"] = summary(rel_rows(g, m_pred))
            if m_ident is not None:
                row["rel_identity_rows"] = summary(rel_rows(g, m_ident))
        lz = gg.low16_zero(gname)
        if lz is not None:
            row["f32_low16_all_zero"] = lz
        if match is not None:
            arg = match["argmin"]
            row["block_match"] = {
                "blocks": len(arg),
                "argmin_equals_expected": int(sum(int(a == e) for a, e in zip(arg, expected_map))),
                "argmin_equals_identity": int(sum(int(a == i) for i, a in enumerate(arg))),
                "best_median": float(np.median(match["best"])),
                "second_median": float(np.median(match["second"])) if match["second"] else None,
                "first_mismatches": [(i, a, int(e)) for i, (a, e) in enumerate(zip(arg, expected_map)) if a != e][:8],
            }
        self.rows.append(row)
        brief = row.get("rel_pred_rows", {}).get("median", row.get("rel_pred"))
        ident = row.get("rel_identity_rows", {}).get("median", row.get("rel_identity"))
        bm = row.get("block_match")
        print(f"[{family} L{layer}] {gname} {typ} {dims}: pred {brief:.4g}"
              + (f", identity {ident:.4g}" if ident is not None else "")
              + (f", blocks {bm['argmin_equals_expected']}/{bm['blocks']} as predicted"
                 f" ({bm['argmin_equals_identity']} identity), best {bm['best_median']:.3g}"
                 f" second {bm['second_median']:.3g}" if bm else "")
              + (f", F32 low16 zero={lz}" if lz is not None else ""), flush=True)


def linear_layer(L, gg: GG, mx: MLX, rep: Report):
    p, b = f"model.layers.{L}.linear_attn.", f"blk.{L}."
    vp = vperm()
    # attn_qkv_gate: [q 2048 | k 2048 | v 4096 (tiled) | z 4096 (tiled)]
    qkv, z = mx.dense(p + "in_proj_qkv.weight"), mx.dense(p + "in_proj_z.weight")
    ident = np.concatenate([qkv, z])
    vrows = expand(vp, DV)
    pred = np.concatenate([qkv[:4096], qkv[4096:][vrows], z[vrows]])
    g = gg.dense(b + "attn_qkv_gate.weight")
    exp_blocks = list(range(32)) + [32 + int(v) for v in vp] + [64 + int(v) for v in vp]
    rep.add("attn_qkv_gate", L, b + "attn_qkv_gate.weight", gg, "in_proj_qkv ++ in_proj_z",
            "rows: q, k as is; v and z value heads in tiled order (head n <- MLX head (n%16)*2 + n//16)",
            g, pred, ident, block_match(g, ident, 128), exp_blocks)
    # ssm_beta_alpha: [b 32 (tiled) | a 32 (tiled)]
    bb, aa = mx.dense(p + "in_proj_b.weight"), mx.dense(p + "in_proj_a.weight")
    ident = np.concatenate([bb, aa])
    pred = np.concatenate([bb[vp], aa[vp]])
    g = gg.dense(b + "ssm_beta_alpha.weight")
    rep.add("ssm_beta_alpha", L, b + "ssm_beta_alpha.weight", gg, "in_proj_b ++ in_proj_a",
            "rows: b (beta) then a (alpha), each in tiled value-head order", g, pred, ident,
            block_match(g, ident, 1), [int(v) for v in vp] + [32 + int(v) for v in vp])
    # ssm_out: columns in tiled order
    o = mx.dense(p + "out_proj.weight")
    pred = o[:, expand(vp, DV)]
    g = gg.dense(b + "ssm_out.weight")
    rep.add("ssm_out", L, b + "ssm_out.weight", gg, "out_proj",
            "columns (input) in tiled value-head order, 128 per head", g, pred, o,
            block_match(np.ascontiguousarray(g.T), np.ascontiguousarray(o.T), 128), [int(v) for v in vp])
    # ssm_a = -exp(A_log), tiled
    alog = mx.dense(p + "A_log")
    g = gg.dense(b + "ssm_a")
    rep.add("ssm_a", L, b + "ssm_a", gg, "A_log", "-exp(A_log), tiled value-head order", g,
            -np.exp(alog.astype(np.float64))[vp], -np.exp(alog.astype(np.float64)),
            note=f"identity column is -exp(A_log) untiled; A_log as stored: rel {rel_all(g, alog):.3g}")
    dtb = mx.dense(p + "dt_bias")
    g = gg.dense(b + "ssm_dt.bias")
    rep.add("ssm_dt.bias", L, b + "ssm_dt.bias", gg, "dt_bias", "tiled value-head order", g, dtb[vp], dtb)
    # conv1d: MLX [8192, 4, 1]; GGUF dims [4, 8192] = numpy [8192, 4]; v channels tiled
    c = mx.dense(p + "conv1d.weight").reshape(8192, 4)
    pred = np.concatenate([c[:4096], c[4096:][expand(vp, DV)]])
    g = gg.dense(b + "ssm_conv1d.weight")
    rep.add("ssm_conv1d", L, b + "ssm_conv1d.weight", gg, "conv1d.weight [8192,4,1]",
            "[channel, tap] as MLX; q/k channels as is, v channels tiled", g, pred, c,
            block_match(g, c, 128), list(range(32)) + [32 + int(v) for v in vp])
    nw = mx.dense(p + "norm.weight")
    g = gg.dense(b + "ssm_norm.weight")
    rep.add("ssm_norm", L, b + "ssm_norm.weight", gg, "linear_attn.norm.weight",
            "as is (shared over value heads, never 1+w)", g, nw, note=f"1+MLX would give rel {rel_all(g, nw + 1):.3g}")


def full_layer(L, gg: GG, mx: MLX, rep: Report):
    p, b = f"model.layers.{L}.self_attn.", f"blk.{L}."
    q = mx.dense(p + "q_proj.weight")
    g = gg.dense(b + "attn_q.weight")
    rep.add("attn_q", L, b + "attn_q.weight", gg, "q_proj", "as is: 16 heads x [query 256 | gate 256]",
            g, q, match=block_match(g, q, 256), expected_map=list(range(32)))
    for gn, mn in (("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
        m = mx.dense(p + mn + ".weight")
        g = gg.dense(b + gn + ".weight")
        rep.add(gn, L, b + gn + ".weight", gg, mn, "as is", g, m)
    for gn, mn in (("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")):
        m = mx.dense(p + mn + ".weight")
        g = gg.dense(b + gn + ".weight")
        rep.add(gn, L, b + gn + ".weight", gg, mn, "as is: both store 1+w", g, m,
                note=f"MLX-1 would give rel {rel_all(g, m - 1):.3g}")
    qk = mx.dense(p + "indexer.index_qk_proj.weight")
    for gn, rows in (("indexer.q_proj", slice(0, 512)), ("indexer.k_proj", slice(512, 640))):
        g = gg.dense(b + gn + ".weight")
        rep.add(gn, L, b + gn + ".weight", gg, f"index_qk_proj[{rows.start}:{rows.stop}]",
                "rows of the fused MLX projection", g, qk[rows])
    for gn, mn in (("indexer.q_norm", "q_layernorm"), ("indexer.k_norm", "k_layernorm")):
        m = mx.dense(p + "indexer." + mn + ".weight")
        g = gg.dense(b + gn + ".weight")
        rep.add(gn, L, b + gn + ".weight", gg, "indexer." + mn, "as is: both store 1+w", g, m)


def every_layer(L, gg: GG, mx: MLX, rep: Report):
    b = f"blk.{L}."
    for hc, gh in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        p = f"model.layers.{L}.{hc}."
        m = mx.dense(p + "input_mix_weight_down.weight")
        g = gg.dense(b + gh + "_down_inject.weight")
        rep.add(gh + "_down_inject", L, b + gh + "_down_inject.weight", gg, hc + ".input_mix_weight_down",
                "as is: rows 0-255 mix-down, 256-259 inject (MLX already merged them)", g, m)
        m = mx.dense(p + "input_mix_weight_up.weight")
        g = gg.dense(b + gh + "_up.weight")
        rep.add(gh + "_up", L, b + gh + "_up.weight", gg, hc + ".input_mix_weight_up", "as is", g, m)
        m = mx.dense(p + "hc_norm.weight")
        g = gg.dense(b + gh + "_norm.weight")
        rep.add(gh + "_norm", L, b + gh + "_norm.weight", gg, hc + ".hc_norm", "as is: both store 1+w", g, m)
    p = f"model.layers.{L}.mlp."
    m = mx.dense(p + "gate.weight")
    g = gg.dense(b + "ffn_gate_inp.weight")
    rep.add("ffn_gate_inp", L, b + "ffn_gate_inp.weight", gg, "mlp.gate (router, BF16)",
            "as is; F32 holding BF16 values", g, m, note=f"bit-exact: {bool(np.array_equal(g, m))}")
    m = mx.dense(p + "shared_expert_gate.weight").reshape(-1)
    g = gg.dense(b + "ffn_gate_inp_shexp.weight")
    rep.add("ffn_gate_inp_shexp", L, b + "ffn_gate_inp_shexp.weight", gg, "mlp.shared_expert_gate [1,2048]",
            "as is (one row)", g, m)
    for gn, mn in (("ffn_gate_shexp", "gate_proj"), ("ffn_up_shexp", "up_proj"), ("ffn_down_shexp", "down_proj")):
        m = mx.dense(p + "shared_expert." + mn + ".weight")
        g = gg.dense(b + gn + ".weight")
        rep.add(gn, L, b + gn + ".weight", gg, "shared_expert." + mn, "as is", g, m)


def ple_layer(L, gg: GG, mx: MLX, rep: Report):
    p, b = f"model.layers.{L}.ple.", f"blk.{L}."
    for gn, mn in (("ple_key", "key_proj"), ("ple_value", "value_proj")):
        m = mx.dense(p + mn + ".weight")
        g = gg.dense(b + gn + ".weight")
        rep.add(gn, L, b + gn + ".weight", gg, "ple." + mn, "as is", g, m)
    m = mx.dense(p + "conv1d.weight")
    mshape = list(m.shape)
    m = m.reshape(8192, -1)
    g = gg.dense(b + "ple_conv1d.weight")
    rep.add("ple_conv1d", L, b + "ple_conv1d.weight", gg, f"ple.conv1d.weight {mshape}",
            "[channel, tap] as MLX", g, m)
    for n in ("norm_key", "norm_query", "norm_conv"):
        m = mx.dense(p + n + ".weight")
        g = gg.dense(b + "ple_" + n + ".weight")
        rep.add("ple_" + n, L, b + "ple_" + n + ".weight", gg, "ple." + n, "as is: both store 1+w", g, m)


def globals_(gg: GG, mx: MLX, rep: Report, rng):
    rows = np.sort(np.concatenate([np.arange(0, 64), rng.choice(248320, 448, replace=False),
                                   np.arange(248320 - 64, 248320)]))
    rows = np.unique(rows)
    for gn, mn in (("output.weight", "lm_head.weight"), ("token_embd.weight", "model.embed_tokens.weight")):
        g = gg.dense(gn, rows)
        m = mx.dense(mn, rows)
        rep.add(gn.split(".")[0], -1, gn, gg, mn, f"as is; {len(rows)} sampled rows incl. the first and last 64",
                g, m)
    p = "model.hyper_connection_mixer."
    for gn, mn in (("output_hc_down.weight", "input_mix_weight_down.weight"),
                   ("output_hc_up.weight", "input_mix_weight_up.weight"),
                   ("output_hc_norm.weight", "hc_norm.weight")):
        g = gg.dense(gn)
        m = mx.dense(p + mn)
        rep.add(gn.split(".")[0], -1, gn, gg, "hyper_connection_mixer." + mn.split(".")[0],
                "as is" + (": both store 1+w" if "norm" in gn else ""), g, m)


def ngram(path, mx: MLX, gmeta: GG, rep: Report, rng):
    ng = GG(path)
    name = "per_layer_token_embd.weight"
    typ, dims = ng.info(name)
    meta = read_header(gmeta.path).meta
    offsets, sizes = meta["qwen4exp.ple.head_offsets"], meta["qwen4exp.ple.head_vocab_sizes"]
    per_head = []
    worst = 0.0
    for h in range(16):
        local = np.unique(np.concatenate([[0, 1, 2, sizes[h] - 2, sizes[h] - 1],
                                          rng.choice(sizes[h], 59, replace=False)]))
        g = ng.dense(name, local + offsets[h])
        m = mx.dense(f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight", local.tolist())
        r = rel_rows(g, m)
        # the same rows against the neighbouring head's table: the wrong-table baseline
        other = (h + 1) % 16
        lo = local[local < sizes[other]]
        wrong = rel_rows(ng.dense(name, lo + offsets[h]),
                         mx.dense(f"model.layers.1.ple.ple_embedding.ngram_embedding.{other}.weight", lo.tolist()))
        per_head.append({"head": h, "offset": offsets[h], "size": sizes[h], "rows": int(local.size),
                         "rel_median": float(np.median(r)), "rel_max": float(r.max()),
                         "wrong_table_rel_median": float(np.median(wrong))})
        worst = max(worst, float(r.max()))
        print(f"[ngram] head {h:2d} offset {offsets[h]:>11,} size {sizes[h]:,}: rel median {np.median(r):.4f}"
              f" max {r.max():.4f}; neighbour table {np.median(wrong):.3f}", flush=True)
    total = sum(sizes)
    pad = ng.dense(name, np.arange(total, dims[1]))
    rep.rows.append({"family": "per_layer_token_embd", "layer": 1, "gguf": name, "type": typ, "gguf_dims": dims,
                     "mlx": "ple.ple_embedding.ngram_embedding.{0..15}",
                     "transform": "head h, local row i -> GGUF row head_offsets[h] + i; rows past sum(sizes) are padding",
                     "per_head": per_head, "worst_rel": worst, "pad_rows": int(dims[1] - total),
                     "pad_rows_all_zero": bool((pad == 0).all())})
    print(f"[ngram] {dims[1] - total} pad rows after {total:,}: all zero = {bool((pad == 0).all())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mlx", required=True, type=Path)
    ap.add_argument("--ngram")
    ap.add_argument("--linear", default="0,1,38")
    ap.add_argument("--full", default="3,39")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(20261218)
    gg, mx, rep = GG(args.gguf), MLX(args.mlx), Report()
    lin = [int(x) for x in args.linear.split(",")]
    full = [int(x) for x in args.full.split(",")]
    for L in lin:
        linear_layer(L, gg, mx, rep)
    for L in full:
        full_layer(L, gg, mx, rep)
    for L in sorted(set(lin + full)):
        every_layer(L, gg, mx, rep)
    ple_layer(1, gg, mx, rep)
    globals_(gg, mx, rep, rng)
    if args.ngram:
        ngram(args.ngram, mx, gg, rep, rng)
    args.out.write_text(json.dumps({"rows": rep.rows, "seconds": time.time() - t0}, indent=1))
    print(f"done in {time.time() - t0:.0f} s, {len(rep.rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
