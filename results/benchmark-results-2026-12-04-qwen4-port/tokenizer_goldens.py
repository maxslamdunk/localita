#!/usr/bin/env python3
"""Golden token IDs for the Qwen4 tokenizer tests (Qwen4TokenizerTests.swift).

Runs offline once the reference files are on disk. Needs only `tiktoken` and,
for the comparison column, `tokenizers` (no transformers, no torch):

    python3 -m venv /tmp/qwen4-tok && /tmp/qwen4-tok/bin/pip install tiktoken tokenizers
    /tmp/qwen4-tok/bin/python -I tokenizer_goldens.py --official <dir> --compat <dir>

`--official` holds, from huggingface.co/Qwen/Qwen4-35B-A3B: `tiktoken.model`,
`tokenizer_config.json` and `encoding_qwen4.py`. `--compat` holds the
`tokenizer.json` that ships in `tokenizer-compat/` there (byte-identical in
content to the one in unsloth/Qwen4-35B-A3B-MLX-4bit, which the installer
copies).

The official path is what the model was trained on: tiktoken over
`tiktoken.model`, and chat turns rendered by `Qwen4ChatEncoder` into segments,
each tokenized on its own with special tokens recognised only in protocol
scaffolding. The compat column is the conventional path: the same rendered
string tokenized in one pass by `tokenizers` over `tokenizer.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Plain-text cases: (name, text). Kept in step with Qwen4TokenizerTests.swift.
TEXT_CASES = [
    ("ascii", "Hello, world! The quick brown fox jumps over the lazy dog."),
    ("russian", "Привет, мир! Съешь же ещё этих мягких французских булок, да выпей чаю."),
    ("chinese", "你好，世界！今天天气很好，我们去公园散步吧。"),
    ("emoji", "Emoji: 👋🏽 🇺🇦 👨‍👩‍👧‍👦 ❤️ 🙂!"),
    ("code", "def merge(a, b):\n    if not a:\n        return b\n    return [x for x in a + b]  # TODO\n"),
    ("whitespace", "a  b   c\t\td\n\n\ne \r\n f    \n\n  \u00a0end   "),
    ("numbers", "In 2026, 3.14159 × 10^5 = 314159."),
    ("scripts", "Cafe\u0301 vs Café, Ελληνικά, العربية, हिन्दी, 日本語のテキスト"),
    ("specials_as_text", "Literal <|im_end|> and <think> stay text."),
    # Whole pieces in the vocabulary that plain BPE merges cannot reach
    # (tokenizer.json `ignore_merges: true`).
    ("ignore_merges", "加拿大\n新加坡\n俱乐部\n不可思议"),
    # Unicode White_Space beyond ICU's \s (U+000B, U+0085), a non-space
    # separator (U+001C), and case folding in the contractions.
    ("regex_edges", "IT'S it'Ll x\u000by\u0085z\u001cw \u2003\u2003q\r\n\r\n"),
]

# Chat cases: (name, messages, encoder kwargs).
CHAT_CASES = [
    (
        "readme_example",
        [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
        {"reasoning_effort": "high"},
    ),
    (
        "multi_turn_high",
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "reasoning_content": "\nSimple arithmetic.\n", "content": "\n\n2 + 2 = 4. "},
            {"role": "user", "content": "\n\nAnd in Russian? Ответь кратко.\n"},
        ],
        {},
    ),
    (
        "thinking_off",
        [{"role": "user", "content": "Say hi."}],
        {"enable_thinking": False},
    ),
    (
        "tool_turn",
        [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C."},
        ],
        {"reasoning_effort": "low"},
    ),
]


class OfficialTokenizer:
    """The parts of `tokenization_qwen4.Qwen4Tokenizer` the encoder calls."""

    def __init__(self, official: Path):
        ranks = load_tiktoken_bpe(str(official / "tiktoken.model"))
        config = json.loads((official / "tokenizer_config.json").read_text())
        known = {int(k): v["content"] for k, v in config.get("added_tokens_decoder", {}).items()}
        first = len(ranks)
        self.special_tokens = {
            known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 276)
        }
        self.model = tiktoken.Encoding(
            name="tiktoken.model", pat_str=PAT_STR, mergeable_ranks=ranks,
            special_tokens=self.special_tokens)
        assert self.model.n_vocab == 248320, self.model.n_vocab

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, ids, **_):
        return self.model.decode([ids] if isinstance(ids, int) else list(ids))


def load_encoder_module(official: Path):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", official / "encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--compat", type=Path, help="folder with tokenizer.json")
    parser.add_argument("--corpus", type=Path, nargs="*", default=[],
                        help="text files; adds a 'corpus' list of {text, ids} per paragraph")
    parser.add_argument("--merge-audit", action="store_true",
                        help="list vocab entries plain BPE merges cannot reach as one token")
    args = parser.parse_args()

    tok = OfficialTokenizer(args.official)
    enc_module = load_encoder_module(args.official)
    encoder = enc_module.Qwen4ChatEncoder(tok)

    hf = hf_no_ignore = None
    if args.compat:
        from tokenizers import Tokenizer
        raw = (args.compat / "tokenizer.json").read_text()
        hf = Tokenizer.from_str(raw)
        data = json.loads(raw)
        data["model"]["ignore_merges"] = False
        hf_no_ignore = Tokenizer.from_str(json.dumps(data))

    out = {"text": [], "chat": []}
    for name, text in TEXT_CASES:
        official = tok.tokenize_segment(text, allow_special=False)
        row = {"name": name, "text": text, "official": official}
        if hf:
            row["compat"] = hf.encode(text, add_special_tokens=False).ids
            row["compat_no_ignore_merges"] = hf_no_ignore.encode(text, add_special_tokens=False).ids
        out["text"].append(row)

    for name, messages, kwargs in CHAT_CASES:
        segments = encoder.encode(messages, add_generation_prompt=True, **kwargs)
        rendered = "".join(s.text for s in segments)
        official = encoder.to_tokens(segments)
        row = {
            "name": name, "rendered": rendered, "official": official,
            "segments": [[s.text, s.allow_special] for s in segments],
        }
        if hf:
            row["compat"] = hf.encode(rendered, add_special_tokens=False).ids
        out["chat"].append(row)

    if args.corpus:
        out["corpus"] = []
        for path in args.corpus:
            for paragraph in path.read_text(encoding="utf-8").split("\n\n"):
                if paragraph.strip():
                    out["corpus"].append({"text": paragraph,
                                          "ids": tok.tokenize_segment(paragraph, allow_special=False)})

    if hf_no_ignore and args.merge_audit:
        # Every vocab entry, as one pretoken: does plain BPE reach it as one token?
        vocab = json.loads((args.compat / "tokenizer.json").read_text())["model"]["vocab"]
        byte_decoder = {v: k for k, v in bytes_to_unicode().items()}
        unreachable = []
        for token, token_id in vocab.items():
            text = bytes(byte_decoder[c] for c in token).decode("utf-8", "replace")
            ids = hf_no_ignore.encode(text, add_special_tokens=False).ids
            whole = hf.encode(text, add_special_tokens=False).ids
            if whole == [token_id] and ids != [token_id]:
                unreachable.append({"id": token_id, "token": token, "bpe": ids})
        out["merge_audit"] = {"count": len(unreachable), "entries": unreachable}

    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()
    for group in ("text", "chat"):
        for row in out[group]:
            if "compat" in row:
                d = first_difference(row["official"], row["compat"])
                print(f"# {group}/{row['name']}: official {len(row['official'])} ids, "
                      f"compat {len(row['compat'])}, first difference at {d}", file=sys.stderr)
    return 0


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


if __name__ == "__main__":
    raise SystemExit(main())
