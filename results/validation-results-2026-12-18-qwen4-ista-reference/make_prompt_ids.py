#!/usr/bin/env python3
"""Token ids of the real-generation-v1 prompts, as the iOS harness builds them.

The harness (`Qwen4Harness.generate`, `--case <id>`) loads
`docs/benchmark-prompts/real-generation-v1/<id>.json` and calls
`Qwen4Tokenizer.encodeChat(messages, enableThinking: false)`. That Swift
encoder reproduces the official path (tiktoken over `tiktoken.model`, chat
turns rendered by `encoding_qwen4.py`'s `Qwen4ChatEncoder`), pinned by the
goldens in `Qwen4TokenizerTests`. This script runs the official path itself,
with the classes of `results/benchmark-results-2026-12-04-qwen4-port/tokenizer_goldens.py`.

    python3 -I make_prompt_ids.py --official <dir with tiktoken.model,
        tokenizer_config.json, encoding_qwen4.py> --out prompts.json

Writes `prompts.json` in the format `reference_dump.py --prompts` reads
({name: {"ids": [...], "layers": true}}), plus each case file's SHA-256 (the
one the harness logs) and the rendered text.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASES = ("short-explanation", "medium-review")


def load_goldens_module():
    path = REPO / "results/benchmark-results-2026-12-04-qwen4-port/tokenizer_goldens.py"
    spec = importlib.util.spec_from_file_location("tokenizer_goldens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    goldens = load_goldens_module()
    tok = goldens.OfficialTokenizer(args.official)
    encoder = goldens.load_encoder_module(args.official).Qwen4ChatEncoder(tok)

    out = {}
    for case in CASES:
        raw = (REPO / f"docs/benchmark-prompts/real-generation-v1/{case}.json").read_bytes()
        messages = json.loads(raw)
        segments = encoder.encode(messages, add_generation_prompt=True, enable_thinking=False)
        ids = encoder.to_tokens(segments)
        out[case] = {
            "ids": ids,
            "layers": True,
            "case_sha256": hashlib.sha256(raw).hexdigest(),
            "rendered": "".join(s.text for s in segments),
        }
        print(f"{case}: {len(ids)} tokens, case sha256 {out[case]['case_sha256'][:16]}…, "
              f"first {ids[:6]}, last {ids[-6:]}", file=sys.stderr)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
