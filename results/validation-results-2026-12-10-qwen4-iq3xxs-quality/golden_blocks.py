#!/usr/bin/env python3
"""Sample real expert blocks from ISTA's IQ3_XXS GGUF, of every block type in it,
and record ggml's own dequantization of each as test data for the Swift CPU reference.

For each of the six IQ types the routed experts use, take N blocks spread over
the tensors of that type (seeded), dequantize them with `golden_dequant` (ggml's
to_float), and write a JSON fixture:

    {"source": ..., "types": {"IQ3_S": {"type_id": 21, "block_bytes": 110,
        "blocks": [{"tensor": ..., "block": i, "hex": ..., "sha256": ..., "head": [8 floats]}]}}}

`sha256` is over the 256 little-endian float32 results, so a bit-exact port must
match it. `head` is there to make a mismatch readable.

Usage:
    python golden_blocks.py --gguf ISTA-IQ3_XXS-00001-of-00002.gguf --dequant ./golden_dequant \
        --out iq-golden-blocks.json [--per-type 48]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import gguf

TYPES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 21: "IQ3_S", 22: "IQ2_S", 29: "IQ1_M"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--dequant", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-type", type=int, default=48)
    ap.add_argument("--source", default="")
    args = ap.parse_args()

    rd = gguf.GGUFReader(str(args.gguf))
    rng = np.random.default_rng(20261210)
    fixture = {"source": args.source, "dequant": "ggml type_traits to_float (CPU)", "types": {}}
    by_type: dict[int, list] = {}
    for t in rd.tensors:
        if "_exps." in t.name and int(t.tensor_type) in TYPES:
            by_type.setdefault(int(t.tensor_type), []).append(t)
    missing = sorted(set(TYPES) - set(by_type))
    if missing:
        print("types absent from the file:", [TYPES[m] for m in missing])
    for tid, tensors in sorted(by_type.items()):
        bs = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(tid)][1]
        picks = []
        for i in range(args.per_type):
            t = tensors[i % len(tensors)]
            raw = np.asarray(t.data).reshape(-1)
            nblk = raw.size // bs
            # the first and last block of a tensor once each, the rest at random
            j = 0 if i == 0 else nblk - 1 if i == 1 else int(rng.integers(nblk))
            picks.append((t.name, j, bytes(raw[j * bs:(j + 1) * bs])))
        with tempfile.TemporaryDirectory() as d:
            fin, fout = Path(d) / "in.bin", Path(d) / "out.bin"
            fin.write_bytes(b"".join(p[2] for p in picks))
            subprocess.run([str(args.dequant), str(tid), str(fin), str(fout)], check=True)
            vals = np.fromfile(fout, dtype="<f4").reshape(len(picks), 256)
        blocks = []
        for (name, j, b), v in zip(picks, vals):
            blocks.append({"tensor": name, "block": j, "hex": b.hex(),
                           "sha256": hashlib.sha256(v.astype("<f4").tobytes()).hexdigest(),
                           "head": [float(x) for x in v[:8]]})
        fixture["types"][TYPES[tid]] = {"type_id": tid, "block_bytes": bs, "tensors": len(tensors),
                                        "blocks": blocks}
        print(f"{TYPES[tid]}: {len(blocks)} blocks from {len(tensors)} tensors")
    args.out.write_text(json.dumps(fixture, indent=1) + "\n")


if __name__ == "__main__":
    main()
