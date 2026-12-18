#!/usr/bin/env python3
"""Decision 1d: ISTA's GGUF tokenizer and hyperparameters against the pinned
unsloth files the runtime reads.

    python3 -I check_tokenizer_config.py --gguf <split 1 path or URL> --hf <dir>

`--hf` holds `tokenizer.json`, `tokenizer_config.json`, `config.json` and
`generation_config.json` from unsloth/Qwen4-35B-A3B-MLX-4bit at the pinned
revision (`Qwen4SupportedSource.unslothRevision`). Every check prints `ok` or
`MISMATCH`; the exit status is the number of mismatches. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_header import read_header  # noqa: E402

RUNTIME_STOP_IDS = [248046, 248044]   # Qwen4Engine.defaultStopIDs
RUNTIME_PLE_SEED = 1234               # docs/QWEN4_PORT.md, n-gram PLE
VOCAB = 248320

failures = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global failures
    if not ok:
        failures += 1
    print(f"{'ok      ' if ok else 'MISMATCH'} {label}{': ' + detail if detail else ''}")


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def primes_after(start: int, count: int) -> list[int]:
    out, n = [], start + 1
    while len(out) < count:
        if is_prime(n):
            out.append(n)
        n += 1
    return out


def splitmix64(x: int) -> int:
    m = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & m
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    return x ^ (x >> 31)


def runtime_multipliers() -> list[int]:
    # docs/QWEN4_PORT.md: m_i = 2 * (splitmix64(seed + golden * (i + 1)) % half) + 1, all mod 2^64
    m = (1 << 64) - 1
    half = ((2 ** 63 - 1) // VOCAB) // 2
    return [2 * (splitmix64((RUNTIME_PLE_SEED + 0x9E3779B97F4A7C15 * (i + 1)) & m) % half) + 1
            for i in range(3)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf", type=Path, required=True)
    args = ap.parse_args()

    h = read_header(args.gguf)
    meta = h.meta
    tj = json.loads((args.hf / "tokenizer.json").read_text())
    tc = json.loads((args.hf / "tokenizer_config.json").read_text())
    cfg = json.loads((args.hf / "config.json").read_text())
    gen = json.loads((args.hf / "generation_config.json").read_text())
    text = cfg.get("text_config", cfg)

    print("== tokenizer")
    tokens = meta["tokenizer.ggml.tokens"]
    types = meta["tokenizer.ggml.token_type"]
    merges = meta["tokenizer.ggml.merges"]
    check("GGUF tokenizer model is gpt2 (byte-level BPE)", meta["tokenizer.ggml.model"] == "gpt2",
          meta["tokenizer.ggml.model"])
    check("GGUF pre-tokenizer is qwen4", meta["tokenizer.ggml.pre"] == "qwen4", meta["tokenizer.ggml.pre"])
    check("token count is the model's vocabulary (248,320)", len(tokens) == VOCAB == text["vocab_size"],
          f"{len(tokens)} tokens, config vocab_size {text['vocab_size']}")
    check("token_type count", len(types) == len(tokens), str(len(types)))

    vocab = tj["model"]["vocab"]
    by_id = {i: s for s, i in vocab.items()}
    check("tokenizer.json base vocabulary is ids 0..248,043, dense",
          len(by_id) == len(vocab) == 248044 and min(by_id) == 0 and max(by_id) == 248043,
          f"{len(vocab)} entries")
    diff = [i for i in range(len(vocab)) if tokens[i] != by_id.get(i)]
    check("base vocabulary: GGUF token string == tokenizer.json vocab, entry by entry",
          not diff, f"{len(vocab) - len(diff)}/{len(vocab)} equal" + (f", first differing ids {diff[:10]}" if diff else ""))

    added = {a["id"]: a for a in tj["added_tokens"]}
    diff = [i for i, a in added.items() if tokens[i] != a["content"]]
    check("added tokens: GGUF token string == tokenizer.json added_tokens content", not diff,
          f"{len(added) - len(diff)}/{len(added)} equal (ids {min(added)}..{max(added)})"
          + (f", differing {[(i, tokens[i], added[i]['content']) for i in diff[:5]]}" if diff else ""))
    rest = [i for i in range(248044, VOCAB) if i not in added]
    print(f"         ids 248,044..248,319 not in tokenizer.json added_tokens: {len(rest)}; "
          f"GGUF names them e.g. {[tokens[i] for i in rest[:3]]} … {tokens[rest[-1]] if rest else ''}; "
          f"types {sorted(set(types[i] for i in rest))}")

    # llama.cpp token types: 1 normal, 3 control, 4 user-defined, 5 unused
    bad = [i for i in range(len(vocab)) if types[i] != 1]
    check("base vocabulary token_type is 1 (normal)", not bad, f"{len(bad)} not normal" + (f": {bad[:10]}" if bad else ""))
    want = {i: (3 if a["special"] else 4) for i, a in added.items()}
    bad = [(i, types[i], want[i]) for i in added if types[i] != want[i]]
    check("added tokens: token_type 3 (control) where special, 4 (user-defined) otherwise", not bad,
          f"{len(added) - len(bad)}/{len(added)}" + (f", differing (id, gguf, expected) {bad[:8]}" if bad else ""))

    hf_merges = [" ".join(m) if isinstance(m, list) else m for m in tj["model"]["merges"]]
    n = min(len(merges), len(hf_merges))
    first = next((i for i in range(n) if merges[i] != hf_merges[i]), None)
    check("merges: same count and order, entry by entry",
          len(merges) == len(hf_merges) and first is None,
          f"GGUF {len(merges)}, tokenizer.json {len(hf_merges)}" + (f", first difference at {first}" if first is not None else ""))
    check("tokenizer.json ignore_merges (tiktoken whole-piece lookup); GGUF pre 'qwen4' carries it in llama.cpp",
          tj["model"].get("ignore_merges") is True, str(tj["model"].get("ignore_merges")))

    print("== special ids and stopping")
    eos = meta["tokenizer.ggml.eos_token_id"]
    check("GGUF eos is <|im_end|> 248046", eos == 248046 and tokens[eos] == "<|im_end|>", f"{eos} {tokens[eos]!r}")
    check("tokenizer_config eos_token is <|im_end|>", tc.get("eos_token") == "<|im_end|>", str(tc.get("eos_token")))
    check("runtime stop ids == generation_config eos list",
          sorted(RUNTIME_STOP_IDS) == sorted(gen["eos_token_id"]), f"runtime {RUNTIME_STOP_IDS}, generation_config {gen['eos_token_id']}")
    check("GGUF eos is among the runtime stop ids", eos in RUNTIME_STOP_IDS)
    pad = meta.get("tokenizer.ggml.padding_token_id")
    check("GGUF padding id == config pad (<|endoftext|> 248044)", pad == gen.get("pad_token_id") == 248044, str(pad))
    check("GGUF adds neither BOS nor EOS (runtime prepends nothing)",
          meta.get("tokenizer.ggml.add_bos_token") is False and meta.get("tokenizer.ggml.add_eos_token") is False)
    check("PLE eos (n-gram history reset) == config eos 248044",
          meta["qwen4exp.ple.eos_token_id"] == text["eos_token_id"] == 248044, str(meta["qwen4exp.ple.eos_token_id"]))
    check("PLE image token == config image_token_id", meta.get("qwen4exp.ple.image_token_id") == cfg.get("image_token_id"),
          f"{meta.get('qwen4exp.ple.image_token_id')} vs {cfg.get('image_token_id')}")

    print("== hyperparameters (qwen4exp.* against config.json text_config)")
    a = "qwen4exp."
    rope = text.get("rope_parameters", {})
    n_layer = text["num_hidden_layers"]
    pairs = [
        ("block_count (40 + 1 MTP)", meta[a + "block_count"], n_layer + text["mtp_num_hidden_layers"]),
        ("nextn_predict_layers", meta[a + "nextn_predict_layers"], text["mtp_num_hidden_layers"]),
        ("embedding_length", meta[a + "embedding_length"], text["hidden_size"]),
        ("attention.head_count", meta[a + "attention.head_count"], text["num_attention_heads"]),
        ("attention.head_count_kv", meta[a + "attention.head_count_kv"], text["num_key_value_heads"]),
        ("attention.key_length", meta[a + "attention.key_length"], text["head_dim"]),
        ("attention.value_length", meta[a + "attention.value_length"], text["head_dim"]),
        ("rope.dimension_count", meta[a + "rope.dimension_count"], int(text["head_dim"] * rope["partial_rotary_factor"])),
        ("rope.freq_base", meta[a + "rope.freq_base"], float(rope["rope_theta"])),
        ("rope.dimension_sections", meta[a + "rope.dimension_sections"][:3], rope["mrope_section"]),
        ("rms eps", round(meta[a + "attention.layer_norm_rms_epsilon"], 12), text["rms_norm_eps"]),
        ("expert_count", meta[a + "expert_count"], text["num_experts"]),
        ("expert_used_count", meta[a + "expert_used_count"], text["num_experts_per_tok"]),
        ("expert_feed_forward_length", meta[a + "expert_feed_forward_length"], text["moe_intermediate_size"]),
        ("expert_shared_feed_forward_length", meta[a + "expert_shared_feed_forward_length"], text["shared_expert_intermediate_size"]),
        ("ssm.conv_kernel", meta[a + "ssm.conv_kernel"], text["linear_conv_kernel_dim"]),
        ("ssm.state_size (key head dim)", meta[a + "ssm.state_size"], text["linear_key_head_dim"]),
        ("ssm.group_count (key heads)", meta[a + "ssm.group_count"], text["linear_num_key_heads"]),
        ("ssm.time_step_rank (value heads)", meta[a + "ssm.time_step_rank"], text["linear_num_value_heads"]),
        ("ssm.inner_size", meta[a + "ssm.inner_size"], text["linear_value_head_dim"] * text["linear_num_value_heads"]),
        ("full_attention_interval", meta[a + "full_attention_interval"], text["full_attention_interval"]),
        ("recurrent_layers[0:40]", meta[a + "attention.recurrent_layers"][:n_layer],
         [t == "linear_attention" for t in text["layer_types"]]),
        ("compress_ratios[0:40]", meta[a + "attention.compress_ratios"][:n_layer],
         [0 if t == "linear_attention" else text["indexer_compress_ratio"] for t in text["layer_types"]]),
        ("hyper_connection.count", meta[a + "hyper_connection.count"], text["hc_count"]),
        ("hyper_connection.low_rank", meta[a + "hyper_connection.low_rank"], text["hc_lowrank"]),
        ("attention.indexer.head_count", meta[a + "attention.indexer.head_count"], text["indexer_n_heads"]),
        ("attention.indexer.key_length", meta[a + "attention.indexer.key_length"], text["indexer_head_dim"]),
        ("attention.indexer.top_k (budget)", meta[a + "attention.indexer.top_k"], text["indexer_budget"]),
        ("ple.layers (0-based)", meta[a + "ple.layers"], [i - 1 for i in text["ple_layer_ids"]]),
        ("ple.ngram_size", meta[a + "ple.ngram_size"], text["ngram_size"]),
        ("ple.heads_per_ngram", meta[a + "ple.heads_per_ngram"], text["heads_per_ngram"]),
        ("ple.conv_kernel", meta[a + "ple.conv_kernel"], text["ple_conv_kernel_size"]),
        ("embedding_length_per_layer_input (n-gram row)", meta[a + "embedding_length_per_layer_input"],
         text["ple_embed_dim"] // (text["heads_per_ngram"] * (text["ngram_size"] - 1))),
        ("context_length", meta[a + "context_length"], text["max_position_embeddings"]),
    ]
    for label, got, want in pairs:
        check(label, got == want, f"GGUF {got!r}, config {want!r}")

    print("== n-gram hash constants (against the runtime's derivation in docs/QWEN4_PORT.md)")
    mult = meta[a + "ple.layer_multipliers"]
    check("ple.layer_multipliers == runtime m_0..m_2 (seed 1234)", mult == runtime_multipliers(),
          f"GGUF {mult}, runtime {runtime_multipliers()}")
    sizes = meta[a + "ple.head_vocab_sizes"]
    want_sizes = primes_after(text["ngram_vocab_size_base"] - 1, 16)
    check("ple.head_vocab_sizes == the 16 primes after 9,999,999", sizes == want_sizes,
          f"{sizes[:3]}… sum {sum(sizes):,}")
    offsets = meta[a + "ple.head_offsets"]
    cum = [sum(sizes[:i]) for i in range(16)]
    check("ple.head_offsets == cumulative head sizes (no per-head padding)", offsets == cum, f"{offsets[:4]}…")
    print(f"         total rows of the 16 heads {sum(sizes):,}; the split-2 tensor has 160,003,584 rows "
          f"({160003584 - sum(sizes):,} trailing pad rows; 160,003,584 = 512 x {160003584 // 512:,})")

    print("== chat template")
    tmpl = meta.get("tokenizer.chat_template", "")
    hf_tmpl = (args.hf / "chat_template.jinja").read_text() if (args.hf / "chat_template.jinja").exists() else ""
    print(f"         GGUF template {len(tmpl)} chars, first line {tmpl.splitlines()[0]!r}; "
          f"unsloth chat_template.jinja {len(hf_tmpl)} chars; identical: {tmpl == hf_tmpl}. "
          "Not used: the runtime renders turns with Qwen4ChatEncoder, and the references are fed token ids.")

    print(f"== {failures} mismatch(es)")
    return failures


if __name__ == "__main__":
    sys.exit(main())
