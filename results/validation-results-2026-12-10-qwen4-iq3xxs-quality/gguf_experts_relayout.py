#!/usr/bin/env python3
"""Relayout a GGUF's routed experts into per-layer expert files for the Qwen4 runtime,
byte for byte (no dequantization).

Per layer L, packed_experts_iq/layer_LL.bin holds 256 expert blobs at e * stride:
    gate [F, D] | pad to 16 | up [F, D] | pad to 16 | down [D, F] | pad to 16384
each part one expert's contiguous slice of blk.L.ffn_{gate,up,down}_exps.weight
(ggml stacks experts outermost). iq_layout.json records per-layer types, offsets,
stride and SHA-256; Qwen4IQExpertBlob in the runtime computes the same offsets.

    python gguf_experts_relayout.py --gguf A-00001-of-00002.gguf A-00002-of-00002.gguf \
        --out DIR [--layers 0-39] [--source "repo@rev file"]
"""
import argparse, hashlib, json, os, sys
import numpy as np
from gguf import GGUFReader

IQ = {16: ("IQ2_XXS", 66), 17: ("IQ2_XS", 74), 18: ("IQ3_XXS", 98), 21: ("IQ3_S", 110),
      22: ("IQ2_S", 82), 29: ("IQ1_M", 56)}
ALIGN, PART_ALIGN = 16384, 16

def align(v, a): return (v + a - 1) // a * a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0-39", help="text layers; ISTA's blk.40 is the MTP layer (Q4_K)")
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    tensors = {}
    for path in a.gguf:
        for t in GGUFReader(path, "r").tensors:
            if "_exps." in t.name: tensors[t.name] = t
    lo, hi = map(int, a.layers.split("-"))
    layers = range(lo, hi + 1)
    n_layers = hi + 1
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "iq_layout.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"layers": {}}
    for L in layers:
        parts = {}
        for p in ("gate", "up", "down"):
            t = tensors[f"blk.{L}.ffn_{p}_exps.weight"]
            ttype = int(t.tensor_type)
            if ttype not in IQ: sys.exit(f"blk.{L}.ffn_{p}_exps: type {t.tensor_type.name} is not an i-quant")
            cols, rows, experts = (int(x) for x in t.shape)   # ggml ne order: [cols, rows, experts]
            name, blk = IQ[ttype]
            row_bytes = cols // 256 * blk
            data = np.asarray(t.data).reshape(-1).view(np.uint8)
            assert data.size == experts * rows * row_bytes, (t.name, data.size)
            parts[p] = dict(type=ttype, name=name, rows=rows, cols=cols, experts=experts,
                            bytes=rows * row_bytes, data=data)
        g, u, d = parts["gate"], parts["up"], parts["down"]
        assert g["type"] == u["type"] and g["bytes"] == u["bytes"]
        assert g["experts"] == u["experts"] == d["experts"]
        hidden, inter, E = g["cols"], g["rows"], g["experts"]
        assert d["rows"] == hidden and d["cols"] == inter
        up_off = align(g["bytes"], PART_ALIGN)
        down_off = align(up_off + g["bytes"], PART_ALIGN)
        payload = down_off + d["bytes"]
        stride = align(payload, ALIGN)
        fname = f"layer_{L:02d}.bin"
        h = hashlib.sha256()
        with open(os.path.join(a.out, fname + ".part"), "wb") as f:
            for e in range(E):
                blob = bytearray(stride)
                for off, p in ((0, g), (up_off, u), (down_off, d)):
                    blob[off:off + p["bytes"]] = p["data"][e * p["bytes"]:(e + 1) * p["bytes"]].tobytes()
                f.write(blob); h.update(blob)
        os.replace(os.path.join(a.out, fname + ".part"), os.path.join(a.out, fname))
        meta["layers"][str(L)] = dict(file=fname, gate_up_type=g["name"], gate_up_type_id=g["type"],
                                      down_type=d["name"], down_type_id=d["type"], gate_offset=0,
                                      up_offset=up_off, down_offset=down_off, payload_bytes=payload,
                                      stride=stride, file_bytes=E * stride, sha256=h.hexdigest())
        meta.update(format="qwen4-iq-experts", version=1, source=a.source, hidden_size=hidden,
                    intermediate_size=inter, experts=E, num_layers=n_layers,
                    alignment=ALIGN, part_alignment=PART_ALIGN)
        json.dump(meta, open(meta_path + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(meta_path + ".tmp", meta_path)
        print(f"layer {L:2d}: {g['name']}/{d['name']} stride {stride} file {E * stride / 2**20:.1f} MiB", flush=True)
    total = sum(v["file_bytes"] for v in meta["layers"].values())
    print(f"{len(meta['layers'])} layers, {total / 2**30:.2f} GiB")

if __name__ == "__main__":
    main()
