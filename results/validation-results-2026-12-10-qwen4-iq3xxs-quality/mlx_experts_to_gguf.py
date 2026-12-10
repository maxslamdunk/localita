#!/usr/bin/env python3
"""Write the phone's routed experts, exactly, as a GGUF of expert tensors only.

The phone runs `unsloth/Qwen4-35B-A3B-MLX-4bit`: routed gate/up at 4-bit and
down at 5-bit, MLX affine, group 64, BF16 scale and bias. llama.cpp's Q4_1 and
Q5_1 are affine too (`w = d*q + m`, FP16 d and m, blocks of 32), so each MLX
group of 64 becomes two blocks with the same d and m, and no value changes as
long as the BF16 scale and bias are representable in FP16. The script counts
the groups where they are not.

The file holds only `blk.L.ffn_{gate,up,down}_exps.weight` for L in 0..39. The
eval harness takes those tensors as-is (`@alias` source) into a model whose
other tensors are Q8_0, so the comparison against ISTA's experts changes the
routed experts and nothing else.

Checks, all printed:
  - round trip: the written blocks, dequantized by gguf-py, against the MLX
    dequantization in FP32, for sampled experts (expect 0 differing values
    outside the FP16-inexact groups);
  - layout: sampled experts against the BF16 GGUF's experts. Relative RMS
    near the 4/5-bit rounding error (~0.05-0.1) means the tensors line up; a
    transposed or misnamed tensor gives ~1.4.

Usage:
    python mlx_experts_to_gguf.py --mlx DIR --out experts.gguf [--bf16 BF16.gguf] [--layers 0-39]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import gguf

GROUP = 64
PROJS = ("gate", "up", "down")


def load_mlx(mlx: Path):
    wm = json.loads((mlx / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def get(name: str) -> torch.Tensor:
        shard = wm[name]
        if shard not in handles:
            handles[shard] = safe_open(str(mlx / shard), framework="pt")
        return handles[shard].get_tensor(name)

    return wm, get


def unpack(words: np.ndarray, bits: int) -> np.ndarray:
    """MLX packed uint32 [..., W] -> uint8 values [..., W*32/bits], little-endian bitstream, low bits first."""
    b = np.ascontiguousarray(words).view(np.uint8)
    if bits == 4:
        out = np.empty(b.shape[:-1] + (b.shape[-1] * 2,), np.uint8)
        out[..., 0::2] = b & 0x0F
        out[..., 1::2] = b >> 4
        return out
    if bits == 5:
        g = b.reshape(b.shape[:-1] + (-1, 5)).astype(np.uint64)
        word = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16) | (g[..., 3] << 24) | (g[..., 4] << 32)
        shifts = np.arange(8, dtype=np.uint64) * 5
        vals = (word[..., None] >> shifts) & 0x1F
        return vals.reshape(b.shape[:-1] + (-1,)).astype(np.uint8)
    raise ValueError(f"{bits}-bit experts: only 4 and 5 map exactly onto Q4_1 / Q5_1")


def bf16_to_f32(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.float32).numpy()


def to_blocks(q: np.ndarray, s: np.ndarray, b: np.ndarray, bits: int) -> tuple[np.ndarray, int]:
    """q uint8 [R, C], s/b float32 [R, C/64] -> Q4_1/Q5_1 bytes [R, C/32 * block]; returns (bytes, inexact groups)."""
    R, C = q.shape
    nb = C // 32
    d16 = s.astype(np.float16)
    m16 = b.astype(np.float16)
    inexact = int(np.count_nonzero((d16.astype(np.float32) != s) | (m16.astype(np.float32) != b)))
    d = np.repeat(d16, 2, axis=1)  # [R, nb]: both 32-blocks of a 64-group share d and m
    m = np.repeat(m16, 2, axis=1)
    qb = q.reshape(R, nb, 32)
    lo, hi = qb[..., :16], qb[..., 16:]
    nib = (lo & 0x0F) | ((hi & 0x0F) << 4)
    if bits == 4:
        out = np.empty((R, nb, 20), np.uint8)
        out[..., 0:2] = d.view(np.uint8).reshape(R, nb, 2)
        out[..., 2:4] = m.view(np.uint8).reshape(R, nb, 2)
        out[..., 4:20] = nib
    else:
        high = ((qb >> 4) & 1).astype(np.uint32)
        qh = (high << np.arange(32, dtype=np.uint32)).sum(axis=-1, dtype=np.uint32)  # bit j = 5th bit of value j
        out = np.empty((R, nb, 24), np.uint8)
        out[..., 0:2] = d.view(np.uint8).reshape(R, nb, 2)
        out[..., 2:4] = m.view(np.uint8).reshape(R, nb, 2)
        out[..., 4:8] = qh.astype("<u4").view(np.uint8).reshape(R, nb, 4)
        out[..., 8:24] = nib
    return out.reshape(R, nb * out.shape[-1]), inexact


class Streamed:
    """A tensor whose bytes are made at write time, one expert batch at a time (GGUFWriter calls tofile)."""

    def __init__(self, shape, chunks):
        self.shape = tuple(shape)
        self.dtype = np.dtype(np.uint8)
        self.nbytes = int(np.prod(shape))
        self._chunks = chunks

    def tofile(self, fout):
        n = 0
        for c in self._chunks():
            c = np.ascontiguousarray(c, np.uint8)
            c.tofile(fout)
            n += c.nbytes
        if n != self.nbytes:
            raise ValueError(f"wrote {n} bytes, expected {self.nbytes}")

    def byteswap(self, inplace=False):
        raise NotImplementedError


def parse_layers(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bf16", type=Path, help="BF16 GGUF for the layout check")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--batch", type=int, default=32, help="experts per write batch")
    ap.add_argument("--stats", type=Path, help="write the check results as JSON here")
    args = ap.parse_args()

    wm, get = load_mlx(args.mlx)
    layers = parse_layers(args.layers)
    stats = {"inexact_groups": {}, "groups": {}, "roundtrip": [], "layout": []}

    w = gguf.GGUFWriter(str(args.out), "qwen4exp")
    w.add_string("qwen4iq.source", "unsloth/Qwen4-35B-A3B-MLX-4bit routed experts, exact (MLX affine g64 -> Q4_1/Q5_1)")
    plan = []
    for L in layers:
        for p in PROJS:
            base = f"model.layers.{L}.mlp.switch_mlp.{p}_proj"
            for k in (".weight", ".scales", ".biases"):
                if base + k not in wm:
                    sys.exit(f"missing {base + k}")
            sh = get(base + ".scales").shape  # [E, rows, C/64]
            E, R, G = sh
            C = G * GROUP
            words = get(base + ".weight").shape[-1]
            bits = words * 32 // C
            qt = gguf.GGMLQuantizationType.Q4_1 if bits == 4 else gguf.GGMLQuantizationType.Q5_1
            blk = 20 if bits == 4 else 24
            name = f"blk.{L}.ffn_{p}_exps.weight"

            def chunks(base=base, bits=bits, name=name, E=E):
                W, S, B = get(base + ".weight"), get(base + ".scales"), get(base + ".biases")
                for e0 in range(0, E, args.batch):
                    e1 = min(E, e0 + args.batch)
                    q = unpack(W[e0:e1].view(torch.int32).numpy(), bits)
                    s = bf16_to_f32(S[e0:e1])
                    b = bf16_to_f32(B[e0:e1])
                    n = e1 - e0
                    out, inexact = to_blocks(q.reshape(n * q.shape[1], -1), s.reshape(n * s.shape[1], -1),
                                             b.reshape(n * b.shape[1], -1), bits)
                    stats["inexact_groups"][name] = stats["inexact_groups"].get(name, 0) + inexact
                    stats["groups"][name] = stats["groups"].get(name, 0) + s.size
                    yield out

            w.add_tensor(name, Streamed((E, R, C // 32 * blk), chunks), raw_dtype=qt)
            plan.append((L, p, base, bits, E, R, C, qt))
            print(f"{name}: {E}x{R}x{C} {bits}-bit -> {qt.name}", flush=True)

    t0 = time.time()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"wrote {args.out} in {time.time() - t0:.0f} s", flush=True)
    tot_inexact = sum(stats["inexact_groups"].values())
    tot_groups = sum(stats["groups"].values())
    print(f"FP16-inexact scale/bias groups: {tot_inexact} of {tot_groups}", flush=True)

    # Round trip and layout checks on sampled experts
    rd = gguf.GGUFReader(str(args.out))
    out_t = {t.name: t for t in rd.tensors}
    bf = None
    if args.bf16:
        bf = {t.name: t for t in gguf.GGUFReader(str(args.bf16)).tensors}
    rng = np.random.default_rng(0)
    for (L, p, base, bits, E, R, C, qt) in plan:
        if L % 5 != 0 and L != layers[-1]:
            continue
        for e in rng.choice(E, 2, replace=False).tolist():
            q = unpack(get(base + ".weight")[e].view(torch.int32).numpy(), bits).astype(np.float32)
            s = bf16_to_f32(get(base + ".scales")[e])
            b = bf16_to_f32(get(base + ".biases")[e])
            ref = (q.reshape(R, -1, GROUP) * s[..., None] + b[..., None]).reshape(R, C)
            name = f"blk.{L}.ffn_{p}_exps.weight"
            t = out_t[name]
            raw = np.asarray(t.data[e])  # [R, bytes]
            got = gguf.quants.dequantize(raw, qt).reshape(R, C)
            diff = int(np.count_nonzero(got != ref))
            stats["roundtrip"].append({"tensor": name, "expert": e, "differing": diff,
                                       "max_abs": float(np.abs(got - ref).max())})
            line = f"{name} e{e}: round-trip differing values {diff}"
            if bf is not None:
                bt = bf[name]
                ref_bf = np.asarray(bt.data[e]).view(np.uint16).astype(np.uint32) << 16
                ref_bf = ref_bf.view(np.float32).reshape(R, C)
                rel = float(np.sqrt(((ref - ref_bf) ** 2).mean() / (ref_bf ** 2).mean()))
                stats["layout"].append({"tensor": name, "expert": e, "rel_rms_vs_bf16": rel})
                line += f", rel RMS vs BF16 {rel:.4f}"
            print(line, flush=True)
    if args.stats:
        args.stats.write_text(json.dumps({**stats, "inexact_total": tot_inexact, "groups_total": tot_groups}, indent=1))


if __name__ == "__main__":
    main()
