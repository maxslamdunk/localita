#!/usr/bin/env python3
"""Reference activations for the Qwen4 port, from the official transformers code.

Loads `unsloth/Qwen4-35B-A3B-MLX-4bit` (the build the phone runs) into
transformers' own `Qwen4MoeForCausalLM`, dequantized to FP32, and records what
each layer produces for a few fixed prompts. The runtime's layer check compares
against these files, so a mismatch points at one layer and one sub-block.

Undoing mlx-lm's conversion (`mlx_lm/models/qwen4_exp/checkpoint.py`):

- folded norms (`q_norm`, `k_norm`, `q_layernorm`, `k_layernorm`, `hc_norm`,
  `norm_key`, `norm_query`, `norm_conv`) store `1 + w`: subtract 1;
- `conv1d.weight` is `[C, K, 1]`: transpose back to `[C, 1, K]`;
- each layer's `input_mix_weight_down` has 260 rows: rows 256-259 are
  `block_inject_weight`;
- routed `switch_mlp.{gate,up,down}_proj` and the 16 n-gram tables stay
  quantized in memory and are dequantized only for the experts and rows a
  forward touches (FP32 copies would be about 215 GB).

Packing is MLX's affine group-64 format: little-endian bitstream, low bits
first, `w = q * scale + bias` with BF16 scale and bias per group.

Outputs, per prompt, in `<out>/<prompt>/`: raw little-endian arrays plus
`manifest.json` naming each file's dtype and shape.

Usage:
    python3 reference_dump.py --model <unsloth dir> --out <dir> [--prompts prompts.json]
        [--decode-steps 24] [--threads N]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
GROUP = 64

# Default prompts: token ids from the official tokenizer (`tiktoken.model`
# plus `encoding_qwen4.py`), so this script needs no tokenizer. The ids are in
# `prompts.json` beside this script when it is run with --prompts.
DEFAULT_PROMPTS = {
    "text_ascii": {
        "ids": [9419, 11, 1814, 0, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13],
        "layers": True,
    },
}


# --------------------------------------------------------------------------
# Dequantization
# --------------------------------------------------------------------------

def as_bytes(packed: torch.Tensor) -> torch.Tensor:
    """uint32 [..., W] -> uint8 [..., 4W], little-endian."""
    t = packed.contiguous()
    try:
        return t.view(torch.uint8)
    except (RuntimeError, TypeError):
        return t.view(torch.int32).view(torch.uint8)


def unpack(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """MLX packed values -> int64 [..., cols]."""
    b = as_bytes(packed).to(torch.int64)
    if bits == 8:
        return b
    if bits == 4:
        lo = b & 0x0F
        hi = b >> 4
        return torch.stack([lo, hi], dim=-1).flatten(-2)
    if bits == 5:
        lead = b.shape[:-1]
        g = b.reshape(*lead, -1, 5)
        word = (g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
                | (g[..., 3] << 24) | (g[..., 4] << 32))
        shifts = torch.arange(8, dtype=torch.int64) * 5
        vals = (word.unsqueeze(-1) >> shifts) & 0x1F
        return vals.flatten(-2)
    # General little-endian bitstream.
    lead = b.shape[:-1]
    bitsarr = ((b.unsqueeze(-1) >> torch.arange(8, dtype=torch.int64)) & 1).flatten(-2)
    bitsarr = bitsarr.reshape(*lead, -1, bits)
    return (bitsarr << torch.arange(bits, dtype=torch.int64)).sum(-1)


def dequant(packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int) -> torch.Tensor:
    q = unpack(packed, bits).to(torch.float32)
    cols = q.shape[-1]
    assert cols == scales.shape[-1] * GROUP, (q.shape, scales.shape, bits)
    q = q.reshape(*q.shape[:-1], -1, GROUP)
    w = q * scales.to(torch.float32).unsqueeze(-1) + biases.to(torch.float32).unsqueeze(-1)
    return w.reshape(*w.shape[:-2], cols)


def infer_bits(packed: torch.Tensor, scales: torch.Tensor) -> int:
    cols = scales.shape[-1] * GROUP
    words = packed.shape[-1]
    bits = words * 32 // cols
    assert bits * cols == words * 32, (packed.shape, scales.shape)
    return bits


# --------------------------------------------------------------------------
# Checkpoint access
# --------------------------------------------------------------------------

class Checkpoint:
    def __init__(self, model_dir: Path):
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]
        self.dir = model_dir
        self.handles: dict[str, object] = {}

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def raw(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        h = self.handles.get(shard)
        if h is None:
            h = safe_open(str(self.dir / shard), framework="pt")
            self.handles[shard] = h
        return h.get_tensor(name)

    def quantized(self, base: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        if not self.has(base + ".scales"):
            return None
        w = self.raw(base + ".weight")
        if w.dtype != torch.int32:
            # torch's uint32 supports few ops (no advanced indexing); the bits
            # are the same.
            w = w.view(torch.int32)
        s = self.raw(base + ".scales")
        b = self.raw(base + ".biases")
        return w, s, b, infer_bits(w, s)

    def dense(self, name: str) -> torch.Tensor:
        """A tensor as FP32, dequantized when quantized (`name` ends in .weight)."""
        if name.endswith(".weight"):
            q = self.quantized(name[: -len(".weight")])
            if q is not None:
                w, s, b, bits = q
                return dequant(w, s, b, bits)
        return self.raw(name).to(torch.float32)


# --------------------------------------------------------------------------
# Lazy modules
# --------------------------------------------------------------------------

class LazyExperts(nn.Module):
    """Replaces `Qwen4MoeTextExperts`: same math, weights kept quantized."""

    def __init__(self, ckpt: Checkpoint, prefix: str, act_fn):
        super().__init__()
        self.gate = ckpt.quantized(prefix + "switch_mlp.gate_proj")
        self.up = ckpt.quantized(prefix + "switch_mlp.up_proj")
        self.down = ckpt.quantized(prefix + "switch_mlp.down_proj")
        assert self.gate and self.up and self.down, prefix
        self.num_experts = self.gate[0].shape[0]
        self.act_fn = act_fn

    @staticmethod
    def _one(q, e: int) -> torch.Tensor:
        w, s, b, bits = q
        return dequant(w[e], s[e], b[e], bits)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in torch.unique(top_k_index).tolist():
            token_idx, pos = torch.where(top_k_index == e)
            x = hidden_states[token_idx]
            g = x @ self._one(self.gate, e).T
            u = x @ self._one(self.up, e).T
            y = (self.act_fn(g) * u) @ self._one(self.down, e).T
            y = y * top_k_weights[token_idx, pos, None]
            out.index_add_(0, token_idx, y.to(out.dtype))
        return out


class LazyNGramTable(nn.Module):
    """Replaces the padded `ngram_embedding` (an `nn.Embedding` over all heads).

    The caller passes global row ids `[B, T, heads]` (local id + head offset);
    head h is the last axis index, as in `Qwen4MoeTextNGramEmbedding.forward`.
    """

    def __init__(self, ckpt: Checkpoint, prefix: str, offsets: list[int], sizes: list[int]):
        super().__init__()
        self.tables = [ckpt.quantized(f"{prefix}{h}") for h in range(len(sizes))]
        assert all(self.tables), prefix
        for (w, _, _, _), size in zip(self.tables, sizes):
            assert w.shape[0] == size, (w.shape, size)
        self.offsets = offsets

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        heads = []
        for h, (w, s, b, bits) in enumerate(self.tables):
            local = ids[..., h] - self.offsets[h]
            flat = local.reshape(-1)
            rows = dequant(w[flat], s[flat], b[flat], bits)
            heads.append(rows.reshape(*local.shape, -1))
        return torch.stack(heads, dim=-2)

    @property
    def weight(self):  # `forward` reads `.weight.device`
        return self.tables[0][1]


# --------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------

@contextlib.contextmanager
def params_on_meta():
    """Parameters go to `meta` as they are registered; buffers stay real."""
    old = nn.Module.register_parameter

    def register(self, name, param):
        old(self, name, param)
        if param is not None:
            p = self._parameters[name]
            self._parameters[name] = nn.Parameter(p.to("meta"), requires_grad=False)

    nn.Module.register_parameter = register
    try:
        yield
    finally:
        nn.Module.register_parameter = old


def set_param(module: nn.Module, dotted: str, value: torch.Tensor) -> None:
    *path, leaf = dotted.split(".")
    m = module
    for p in path:
        m = getattr(m, p)
    current = m._parameters[leaf]
    if tuple(current.shape) != tuple(value.shape):
        raise ValueError(f"{dotted}: checkpoint {tuple(value.shape)} vs model {tuple(current.shape)}")
    m._parameters[leaf] = nn.Parameter(value.contiguous(), requires_grad=False)


def build_model(model_dir: Path):
    import transformers
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = getattr(cfg, "text_config", cfg)
    text_cfg._attn_implementation = "eager"
    text_cfg.tie_word_embeddings = False
    text_cfg.torch_dtype = torch.float32
    print(f"transformers {transformers.__version__}, torch {torch.__version__}", flush=True)

    with params_on_meta():
        model = mq.Qwen4MoeForCausalLM(text_cfg)
    model.eval()

    ckpt = Checkpoint(model_dir)
    lm = model.model
    replaced = []
    for i, layer in enumerate(lm.layers):
        prefix = f"model.layers.{i}.mlp."
        layer.mlp.experts = LazyExperts(ckpt, prefix, layer.mlp.experts.act_fn)
        replaced.append(f"model.layers.{i}.mlp.experts.")
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            emb.ngram_embedding = LazyNGramTable(
                ckpt, f"model.layers.{i}.ple.ple_embedding.ngram_embedding.",
                list(emb.head_offsets), list(emb.head_vocab_sizes))

    loaded = 0
    for name, param in list(model.named_parameters()):
        src = name
        value = None
        if name.endswith("block_inject_weight.weight"):
            down = name.replace("block_inject_weight.weight", "input_mix_weight_down.weight")
            value = ckpt.dense(down)[-param.shape[0]:]
        elif name.endswith("input_mix_weight_down.weight") and ".layers." in name:
            value = ckpt.dense(name)[: param.shape[0]]
        else:
            if not ckpt.has(src):
                raise KeyError(f"no checkpoint tensor for {name}")
            value = ckpt.dense(src)
            if name.endswith("conv1d.weight") and value.ndim == 3 and value.shape[-1] == 1:
                value = value.transpose(1, 2)
            if name.endswith(FOLD_ONE):
                value = value - 1.0
        set_param(model, name, value)
        loaded += 1
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"parameters left on meta: {leftover[:10]}")
    print(f"loaded {loaded} parameters", flush=True)
    return model, text_cfg


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.enabled = False
        self.data: dict[str, list[torch.Tensor]] = {}

    def put(self, key: str, t: torch.Tensor) -> None:
        if self.enabled:
            self.data.setdefault(key, []).append(t.detach().to(torch.float32).cpu())

    def clear(self):
        self.data = {}


def install_hooks(model, rec: Recorder):
    lm = model.model
    for i, layer in enumerate(lm.layers):
        def layer_out(_m, _a, out, i=i):
            rec.put(f"layer_out.{i}", out[0] if isinstance(out, tuple) else out)
        layer.register_forward_hook(layer_out)

        def attn_hc(_m, _a, out, i=i):
            rec.put(f"attn_mix.{i}", out[0])
            rec.put(f"attn_inject.{i}", out[2])
        layer.attn_hyper_connection.register_forward_hook(attn_hc)

        def mlp_hc(_m, _a, out, i=i):
            rec.put(f"mlp_mix.{i}", out[0])
            rec.put(f"mlp_inject.{i}", out[2])
        layer.mlp_hyper_connection.register_forward_hook(mlp_hc)

        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn

        def mixer_out(_m, _a, out, i=i):
            rec.put(f"mixer_out.{i}", out[0] if isinstance(out, tuple) else out)
        mixer.register_forward_hook(mixer_out)

        def mlp_out(_m, _a, out, i=i):
            rec.put(f"mlp_out.{i}", out)
        layer.mlp.register_forward_hook(mlp_out)

        def router(_m, _a, out, i=i):
            _, scores, idx = out
            rec.put(f"router_idx.{i}", idx.to(torch.float32))
            rec.put(f"router_w.{i}", scores)
        layer.mlp.gate.register_forward_hook(router)

        if layer.ple is not None:
            def ple_out(_m, _a, out, i=i):
                rec.put(f"ple_out.{i}", out)
            layer.ple.register_forward_hook(ple_out)

    def final(_m, _a, out):
        rec.put("final_hidden", out)
    lm.hyper_connection_mixer.register_forward_hook(final)


def squeeze_batch(t: torch.Tensor) -> torch.Tensor:
    return t[0] if t.dim() >= 2 and t.shape[0] == 1 else t


class Writer:
    def __init__(self, directory: Path):
        self.dir = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.manifest: dict[str, dict] = {}

    def write(self, name: str, t: torch.Tensor, dtype: str = "f32") -> None:
        t = t.detach().cpu().contiguous()
        if dtype == "f32":
            arr = t.to(torch.float32).numpy()
        elif dtype == "i32":
            arr = t.to(torch.int32).numpy()
        else:
            raise ValueError(dtype)
        fname = name + "." + dtype
        arr.tofile(self.dir / fname)
        self.manifest[name] = {"file": fname, "dtype": dtype, "shape": list(arr.shape)}

    def close(self, extra: dict) -> None:
        body = {"arrays": self.manifest, **extra}
        (self.dir / "manifest.json").write_text(json.dumps(body, indent=1, sort_keys=True))


def cache_of(out):
    for key in ("cache", "past_key_values"):
        c = getattr(out, key, None)
        if c is not None:
            return c
    raise RuntimeError("model output carries no cache")


def run_prompt(model, rec: Recorder, name: str, ids: list[int], want_layers: bool,
               decode_steps: int, out_dir: Path, num_layers: int) -> list[int]:
    w = Writer(out_dir / name)
    w.write("input_ids", torch.tensor(ids), "i32")
    x = torch.tensor([ids], dtype=torch.long)

    rec.clear()
    rec.enabled = want_layers
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=x, use_cache=True)
    print(f"[{name}] prefill {len(ids)} tokens in {time.time() - t0:.1f} s", flush=True)
    rec.enabled = False
    logits = squeeze_batch(out.logits).to(torch.float32)  # [T, V]
    if want_layers:
        for key, chunks in sorted(rec.data.items()):
            w.write(f"prefill.{key}", squeeze_batch(chunks[0]))
        stacked = torch.stack([squeeze_batch(rec.data[f"layer_out.{i}"][0]) for i in range(num_layers)])
        w.write("prefill.layer_out_all", stacked)
    w.write("prefill.logits_last", logits[-1])
    top = torch.topk(logits, 20, dim=-1)
    w.write("prefill.top20_ids", top.indices, "i32")
    w.write("prefill.top20_logits", top.values)

    cache = cache_of(out)
    generated: list[int] = []
    step_ids, step_vals, step_router = [], [], []
    nxt = int(torch.argmax(logits[-1]))
    for step in range(decode_steps):
        generated.append(nxt)
        rec.clear()
        rec.enabled = True
        with torch.no_grad():
            out = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
        rec.enabled = False
        cache = cache_of(out)
        lg = squeeze_batch(out.logits).to(torch.float32)[-1]
        top = torch.topk(lg, 20)
        step_ids.append(top.indices)
        step_vals.append(top.values)
        step_router.append(torch.stack([squeeze_batch(rec.data[f"router_idx.{i}"][0]).reshape(-1)
                                        for i in range(num_layers)]))
        if step < 2 and want_layers:
            for key, chunks in sorted(rec.data.items()):
                w.write(f"decode{step}.{key}", squeeze_batch(chunks[0]))
            w.write(f"decode{step}.logits", lg)
        nxt = int(torch.argmax(lg))
    if decode_steps:
        w.write("decode.generated_ids", torch.tensor(generated), "i32")
        w.write("decode.top20_ids", torch.stack(step_ids), "i32")
        w.write("decode.top20_logits", torch.stack(step_vals))
        w.write("decode.router_idx", torch.stack(step_router), "i32")
    w.close({"prompt": name, "prompt_tokens": len(ids), "decode_steps": decode_steps,
             "greedy": True, "dtype": "float32", "source": "unsloth/Qwen4-35B-A3B-MLX-4bit"})
    return generated


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompts", type=Path)
    ap.add_argument("--decode-steps", type=int, default=24)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    print(f"threads {torch.get_num_threads()}", flush=True)

    prompts = json.loads(args.prompts.read_text()) if args.prompts else DEFAULT_PROMPTS
    t0 = time.time()
    model, cfg = build_model(args.model)
    print(f"model built in {time.time() - t0:.1f} s", flush=True)
    rec = Recorder()
    install_hooks(model, rec)

    decoder = None
    tok_path = args.model / "tokenizer.json"
    try:
        from tokenizers import Tokenizer
        decoder = Tokenizer.from_file(str(tok_path))
    except Exception as exc:  # noqa: BLE001 - decoding is only for the log
        print(f"no tokenizer for the log: {exc}", flush=True)

    summary = {}
    for name, spec in prompts.items():
        gen = run_prompt(model, rec, name, spec["ids"], bool(spec.get("layers", False)),
                         args.decode_steps, args.out, cfg.num_hidden_layers)
        text = decoder.decode(gen, skip_special_tokens=False) if decoder else None
        summary[name] = {"generated_ids": gen, "generated_text": text}
        print(f"[{name}] greedy: {text!r}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
