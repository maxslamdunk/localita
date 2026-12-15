#!/usr/bin/env python3
"""A text-only BF16 Qwen4 checkpoint whose routed experts are the app's.

The app runs Qwen4 with ISTA-DASLab's GSQ-RCO IQ3_XXS routed experts (2- and
3-bit IQ types, mixed per layer; `iq_layout.json` in the install) and 8-bit
resident weights. This writes the official BF16 checkpoint's text model with
each layer's `mlp.experts` replaced by those experts, dequantized (gguf-py's
reference dequantizers) and rounded to BF16. Everything else stays the
official BF16: the resident 8-bit copy is close to it, and the experts carry
nearly all of the app's quantization loss.

Layout: GGUF `ffn_{gate,up}_exps` dequantize to [E, I, H] and `ffn_down_exps`
to [E, H, I]; HF's `gate_up_proj` is [E, 2I, H] with gate first, `down_proj`
[E, H, I]. Each layer's result is checked against the BF16 original by
cosine similarity; a wrong order or transpose gives about 0.

Output: `config.json` (the text config, `Qwen4MoeForCausalLM`), one
safetensors file per layer plus one for the rest, an index, and the app's
tokenizer files copied from `--tokenizer-dir`.

    python3 convert_app_experts.py --hf <snapshot> --gguf <IQ3_XXS part 1> \
        --tokenizer-dir <unsloth MLX dir> --out <dir> [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_PREFIX = "model.language_model."
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                   "generation_config.json")
MIN_COSINE = 0.85


def load_index(hf):
    return json.load(open(hf / "model.safetensors.index.json"))["weight_map"]


def read(hf, index, key):
    with safe_open(str(hf / index[key]), "pt") as f:
        return f.get_tensor(key)


def cosine(a, b):
    a = a.double().flatten()
    b = b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm()))


def dequant(reader_tensors, name):
    from gguf.quants import dequantize
    t = reader_tensors[name]
    return torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type))), t.tensor_type.name


def convert_layer(args):
    hf, gguf_path, out, layer = args
    from gguf import GGUFReader
    t0 = time.time()
    index = load_index(hf)
    tensors = {t.name: t for t in GGUFReader(gguf_path).tensors}
    gate, gate_type = dequant(tensors, f"blk.{layer}.ffn_gate_exps.weight")
    up, up_type = dequant(tensors, f"blk.{layer}.ffn_up_exps.weight")
    down, down_type = dequant(tensors, f"blk.{layer}.ffn_down_exps.weight")
    gate_up = torch.cat([gate, up], dim=1).to(torch.bfloat16)
    down = down.to(torch.bfloat16)
    del gate, up

    src = f"{SRC_PREFIX}layers.{layer}."
    state = {}
    checks = {}
    for key in index:
        if not key.startswith(src):
            continue
        name = "model." + key[len(SRC_PREFIX):]
        value = read(hf, index, key)
        if key.endswith("mlp.experts.gate_up_proj"):
            if value.shape != gate_up.shape:
                raise ValueError(f"{key}: {tuple(value.shape)} vs GGUF {tuple(gate_up.shape)}")
            half = value.shape[1] // 2
            checks["gate"] = cosine(value[:, :half], gate_up[:, :half])
            checks["up"] = cosine(value[:, half:], gate_up[:, half:])
            value = gate_up
        elif key.endswith("mlp.experts.down_proj"):
            if value.shape != down.shape:
                raise ValueError(f"{key}: {tuple(value.shape)} vs GGUF {tuple(down.shape)}")
            checks["down"] = cosine(value, down)
            value = down
        state[name] = value.contiguous()
    if set(checks) != {"gate", "up", "down"}:
        raise RuntimeError(f"layer {layer}: experts not found ({sorted(checks)})")
    bad = {k: v for k, v in checks.items() if v < MIN_COSINE}
    if bad:
        raise RuntimeError(f"layer {layer}: cosine against BF16 too low: {bad}")
    fname = f"model-layer{layer:02d}.safetensors"
    save_file(state, str(out / fname), metadata={"format": "pt"})
    return layer, fname, sorted(state), {"gate_up": gate_type, "up": up_type, "down": down_type}, \
        checks, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--layers", type=int, default=40)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = load_index(a.hf)

    config = json.load(open(a.hf / "config.json"))
    text = dict(config["text_config"])
    text["architectures"] = ["Qwen4MoeForCausalLM"]
    text["tie_word_embeddings"] = False
    text["dtype"] = "bfloat16"
    json.dump(text, open(a.out / "config.json", "w"), indent=1)
    for name in TOKENIZER_FILES:
        if (a.tokenizer_dir / name).exists():
            shutil.copy(a.tokenizer_dir / name, a.out / name)

    weight_map = {}
    rest = {}
    for key in index:
        if key.startswith(SRC_PREFIX) and not key.startswith(SRC_PREFIX + "layers."):
            rest["model." + key[len(SRC_PREFIX):]] = read(a.hf, index, key).contiguous()
    rest["lm_head.weight"] = read(a.hf, index, "lm_head.weight").contiguous()
    save_file(rest, str(a.out / "model-rest.safetensors"), metadata={"format": "pt"})
    for k in rest:
        weight_map[k] = "model-rest.safetensors"
    print(f"rest: {len(rest)} tensors", flush=True)
    del rest

    report = {}
    jobs = [(a.hf, a.gguf, a.out, layer) for layer in range(a.layers)]
    with ProcessPoolExecutor(a.workers) as pool:
        for layer, fname, keys, types, checks, dt in pool.map(convert_layer, jobs):
            for k in keys:
                weight_map[k] = fname
            report[layer] = {"types": types, "cosine": checks}
            print(f"layer {layer:2d}: {types} cos gate {checks['gate']:.4f} up {checks['up']:.4f} "
                  f"down {checks['down']:.4f} ({dt:.0f} s)", flush=True)

    json.dump({"metadata": {}, "weight_map": dict(sorted(weight_map.items()))},
              open(a.out / "model.safetensors.index.json", "w"), indent=1)
    json.dump({"source_hf": str(a.hf.name), "source_gguf": os.path.basename(a.gguf), "layers": report},
              open(a.out / "conversion.json", "w"), indent=1)
    print(f"wrote {len(weight_map)} tensors to {a.out}")


if __name__ == "__main__":
    sys.exit(main())
