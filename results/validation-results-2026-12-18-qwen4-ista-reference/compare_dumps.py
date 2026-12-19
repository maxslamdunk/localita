#!/usr/bin/env python3
"""Compare activation dumps in reference_dump.py's format, layer by layer.

Each dump is a folder of prompt folders (`<dump>/<case>/manifest.json` + raw arrays), as written by
`reference_dump.py` (transformers, FP32), `llama_dump.cpp` (llama.cpp on ISTA's GGUF) and the
proposed harness mode `--qwen4-dump` (see results.md). Every pair named is compared:

    python3 -I compare_dumps.py --dump ours=<dir> --dump llama=<dir> --dump hf=<dir> [--case NAME]
        [--pairs ours:llama,ours:hf,llama:hf] [--json out.json]

The first dump of each pair is the candidate, the second the reference. Per prompt it prints:

- per layer, rel = ||a - b|| / ||b|| over all prefill tokens, for every activation both carry
  (ple_out, attn_mix, mixer_out, mlp_mix, mlp_out, layer_out), plus the router's expert-set overlap;
- the decode steps both carry (decode0, decode1), the same way;
- logits: top-1 agreement at every prefill position (top20_ids), KL(ref || cand) and top-20 overlap
  at every position where both carry a full row (logits_last, logits_rows, decode0/1.logits), and
  the first position where the greedy continuations part.

Decode step N feeds generated token N, so it is compared only while both dumps fed the same tokens:
N below the length of the common greedy prefix. A dump teacher-forced with the reference's
generated ids (as the harness's `--qwen4-check` does) compares at every step.

layer_out is compared both as stored (4 HC streams, stream-major) and as the mean of the streams,
which does not depend on stream order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ("ple_out", "attn_mix", "mixer_out", "mlp_mix", "mlp_out", "layer_out")


class Dump:
    def __init__(self, folder: Path):
        self.dir = folder
        self.m = json.loads((folder / "manifest.json").read_text())
        self.arrays = self.m["arrays"]

    def has(self, k):
        return k in self.arrays

    def get(self, k) -> np.ndarray:
        a = self.arrays[k]
        dt = {"f32": np.float32, "i32": np.int32}[a["dtype"]]
        return np.fromfile(self.dir / a["file"], dtype=dt).reshape(a["shape"])


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def tokens2d(x: np.ndarray, T: int) -> np.ndarray:
    return x.reshape(T, -1) if x.size % T == 0 else x.reshape(1, -1)


def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl(ref_logits, cand_logits) -> float:
    lp, lq = log_softmax(ref_logits), log_softmax(cand_logits)
    return float((np.exp(lp) * (lp - lq)).sum())


def full_rows(d: Dump, n_decode: int) -> dict:
    """Prefill position (or 'dN' for decode step N < n_decode) -> full logit row."""
    out = {}
    T = int(d.get("input_ids").size)
    if d.has("prefill.logits_rows"):
        for p, row in zip(d.get("prefill.logits_rows_pos"), d.get("prefill.logits_rows")):
            out[int(p)] = row
    if d.has("prefill.logits_last"):
        out[T - 1] = d.get("prefill.logits_last")
    for s in range(min(8, n_decode)):
        if d.has(f"decode{s}.logits"):
            out[f"d{s}"] = d.get(f"decode{s}.logits")
    return out


def compare_phase(c: Dump, r: Dump, phase: str, T: int, n_layer: int) -> list[dict]:
    rows = []
    for L in range(n_layer):
        row = {"layer": L}
        for k in KEYS:
            ka = f"{phase}.{k}.{L}"
            if c.has(ka) and r.has(ka):
                a, b = c.get(ka), r.get(ka)
                if a.size != b.size:
                    row[k] = f"size {a.size} vs {b.size}"
                    continue
                row[k] = rel(a, b)
                if k == "layer_out":
                    a2, b2 = tokens2d(a, T), tokens2d(b, T)
                    n = a2.shape[1] // 2048
                    row["layer_out_mean"] = rel(a2.reshape(-1, n, 2048).mean(1), b2.reshape(-1, n, 2048).mean(1))
                    row["layer_out_last"] = rel(a2[-1], b2[-1])
        kr = f"{phase}.router_idx.{L}"
        if c.has(kr) and r.has(kr):
            a, b = c.get(kr).reshape(-1, 8).astype(int), r.get(kr).reshape(-1, 8).astype(int)
            same = sum(len(set(x) & set(y)) for x, y in zip(a, b))
            row["router"] = same / a.size
        if len(row) > 1:
            rows.append(row)
    if c.has(f"{phase}.final_hidden") and r.has(f"{phase}.final_hidden"):
        a, b = c.get(f"{phase}.final_hidden").ravel(), r.get(f"{phase}.final_hidden").ravel()
        n = min(a.size, b.size)  # the runtime records the last token only
        rows.append({"layer": "final", "final_hidden_last": rel(a[-n:][-2048:], b[-n:][-2048:])})
    return rows


def fmt(v):
    return f"{v:.2e}" if isinstance(v, float) else str(v)


def compare(c: Dump, r: Dump, label: str) -> dict:
    ids_c, ids_r = c.get("input_ids"), r.get("input_ids")
    if not np.array_equal(ids_c, ids_r):
        print(f"  {label}: input ids differ ({ids_c.size} vs {ids_r.size} tokens); skipped")
        return {"error": "input ids differ"}
    T = int(ids_c.size)
    n_layer = 1 + max([int(k.split(".")[-1]) for k in c.arrays if k.startswith("prefill.layer_out.")] + [-1])
    res = {"tokens": T}
    # decode step N is comparable only while both fed the same tokens (see the module docstring)
    n_decode = 8
    if c.has("decode.generated_ids") and r.has("decode.generated_ids"):
        a, b = c.get("decode.generated_ids"), r.get("decode.generated_ids")
        n = min(a.size, b.size)
        diff = [i for i in range(n) if a[i] != b[i]]
        n_decode = diff[0] if diff else n
        res["greedy_same_prefix"], res["greedy_compared"] = n_decode, n
    for phase in ("prefill", "decode0", "decode1"):
        if phase != "prefill" and int(phase[-1]) >= n_decode:
            if c.has(f"{phase}.layer_out.0") and r.has(f"{phase}.layer_out.0"):
                print(f"  {label} {phase}: skipped, the greedy continuations part at token {n_decode}")
            continue
        rows = compare_phase(c, r, phase, T if phase == "prefill" else 1, max(n_layer, 1))
        if not rows:
            continue
        res[phase] = rows
        print(f"  {label} {phase}:")
        cols = [k for k in ("ple_out", "attn_mix", "mixer_out", "mlp_mix", "mlp_out", "layer_out", "layer_out_mean",
                            "layer_out_last", "router") if any(k in x for x in rows)]
        print("    layer " + " ".join(f"{k:>14}" for k in cols))
        for x in rows:
            if x["layer"] == "final":
                print(f"    final hidden (last token) rel {fmt(x['final_hidden_last'])}")
                continue
            print(f"    {x['layer']:>5} " + " ".join(f"{fmt(x[k]) if k in x else '':>14}" for k in cols))
    # logits
    lg = {}
    if c.has("prefill.top20_ids") and r.has("prefill.top20_ids"):
        a, b = c.get("prefill.top20_ids").reshape(-1, 20), r.get("prefill.top20_ids").reshape(-1, 20)
        if a.shape == b.shape:
            lg["prefill_top1"] = float((a[:, 0] == b[:, 0]).mean())
            lg["prefill_top1_n"] = int(a.shape[0])
            lg["prefill_top20_overlap"] = float(np.mean([len(set(x) & set(y)) / 20 for x, y in zip(a, b)]))
        else:  # the runtime keeps the last position only
            lg["last_top1"] = bool(a[-1, 0] == b[-1, 0])
    fc, fr = full_rows(c, n_decode), full_rows(r, n_decode)
    both = [k for k in fr if k in fc]
    if both:
        kls = {str(k): kl(fr[k], fc[k]) for k in both}
        lg["kl_positions"] = len(both)
        lg["kl_mean"] = float(np.mean(list(kls.values())))
        lg["kl_max"] = float(np.max(list(kls.values())))
        lg["kl_by_position"] = kls
        lg["full_row_top1"] = float(np.mean([int(np.argmax(fr[k]) == np.argmax(fc[k])) for k in both]))
        lg["logit_rel_last"] = rel(fc[T - 1], fr[T - 1]) if (T - 1) in both else None
    if "greedy_same_prefix" in res:
        lg["greedy_same_prefix"], lg["greedy_compared"] = res["greedy_same_prefix"], res["greedy_compared"]
    if c.has("decode.top20_ids") and r.has("decode.top20_ids"):
        a, b = c.get("decode.top20_ids").reshape(-1, 20), r.get("decode.top20_ids").reshape(-1, 20)
        # step N's top-1 predicts token N + 1; steps below the common prefix were fed the same tokens
        k = min(len(a), len(b), n_decode)
        if k:
            lg["decode_top1_until_split"] = float((a[:k, 0] == b[:k, 0]).mean())
            lg["decode_top1_until_split_n"] = int(k)
    res["logits"] = lg
    show = {k: v for k, v in lg.items() if k != "kl_by_position"}
    print(f"  {label} logits: " + ", ".join(f"{k} {fmt(v)}" for k, v in show.items()))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="append", required=True, help="name=folder")
    ap.add_argument("--pairs", help="cand:ref,... (default: every pair, in the order given)")
    ap.add_argument("--case", action="append")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    dumps = dict(x.split("=", 1) for x in args.dump)
    names = list(dumps)
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")] if args.pairs else \
        [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    cases = args.case or sorted(p.name for p in Path(dumps[names[0]]).iterdir() if (p / "manifest.json").exists())
    out = {}
    for case in cases:
        print(f"== {case}")
        out[case] = {}
        for cn, rn in pairs:
            cp, rp = Path(dumps[cn]) / case, Path(dumps[rn]) / case
            if not (cp / "manifest.json").exists() or not (rp / "manifest.json").exists():
                print(f"  {cn} vs {rn}: missing")
                continue
            out[case][f"{cn}:{rn}"] = compare(Dump(cp), Dump(rp), f"{cn} vs {rn}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
