"""Replays recorded router traces through the app's expert cache.

A trace (`trace.py`) holds, for one prompt, every layer application's top-8
expert IDs and weights for every token: prefill rows first, then one row per
decode step. Applications are in execution order, so for Inkling 2 Mini (24
stored layers, layers 6-17 run three times) there are 48; for Gemma 4, 30.

The cache is `ReferenceLayer` from the skip study's `skipsim.py`, the scalar
port of `PreadExpertStreamer`'s plan (LFU, counts x0.97 per plan, empty slots
first, then count, then last use), which matched the phone's hit rate to 0.13
points. No early read and no skipping here. Prefill is layer at a time over
the whole prompt, per application, in tiles of 8 that avoid the previous
tile's slots, as `PrefillMoEGrouping` does. Each prompt starts from empty
slots and zero counts, as the phone benchmark does (a fresh process).

`cache_of[a]` says which cache application `a` uses: the stored layer (shared
across passes, the natural port) or the application itself (one cache per
pass). `slots[c]` is cache c's slot count; `nbytes[c]` its expert size.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from skipsim import TILE, ReferenceLayer  # noqa: E402  (the validated cache)

INKLING_NVFP4 = 4_478_976    # 3 x 2304 x 1152 at 4 bits + an E4M3 scale per 16
INKLING_MXFP8 = 8_211_456    # 3 x 2304 x 1152 at 8 bits + an E8M0 scale per 32
GEMMA_SLOT = 3_358_720
GEMMA_24_BUDGET = 30 * 24 * GEMMA_SLOT   # 2,418,278,400 B
GEMMA_32_BUDGET = 30 * 32 * GEMMA_SLOT
STORAGE_BPS = 1.65e9                     # iPhone 17 random read, AGENTS.md


def load(path):
    z = np.load(path)
    t = {k: z[k] for k in z.files}
    t["meta"] = json.loads(str(t["meta"]))
    return t


def layer_bytes(model, n_layers):
    if model == "gemma":
        return [GEMMA_SLOT] * n_layers
    return [INKLING_NVFP4 if l < 20 else INKLING_MXFP8 for l in range(n_layers)]


def replay(trace, cache_of, slots, nbytes, n_experts=128, avoid_prev_tile=True):
    """Returns per-prompt counts. cache_of: [A] cache index per application;
    slots, nbytes: per cache. avoid_prev_tile=False plans prefill tiles
    without reserving the previous tile's slots (needed below 16 slots)."""
    ids = trace["ids"]                       # [A, T, 8] uint8
    n_prompt = int(trace["meta"]["n_prompt"])
    A, T, _ = ids.shape
    caches = [ReferenceLayer(s, n_experts) for s in slots]
    pre_reads = pre_bytes = 0
    for a in range(A):                       # layer at a time over the prompt
        c = cache_of[a]
        distinct = sorted({int(e) for e in ids[a, :n_prompt].reshape(-1)})
        prev = ()
        for i in range(0, len(distinct), TILE):
            hits, assigned = caches[c].plan(distinct[i:i + TILE], avoid=prev)
            m = sum(1 for h in hits if not h)
            pre_reads += m
            pre_bytes += m * nbytes[c]
            prev = tuple(assigned) if avoid_prev_tile else ()
    req = hits_n = miss_bytes = 0
    per_app_miss = np.zeros(A, dtype=np.int64)
    for t in range(n_prompt, T):
        for a in range(A):
            c = cache_of[a]
            row = [int(e) for e in ids[a, t]]
            hits, _ = caches[c].plan(row)
            m = sum(1 for h in hits if not h)
            req += len(row)
            hits_n += len(row) - m
            miss_bytes += m * nbytes[c]
            per_app_miss[a] += m
    steps = T - n_prompt
    return dict(decode_steps=steps, req=req, hits=hits_n,
                hit_rate=hits_n / req if req else float("nan"),
                miss_bytes_per_token=miss_bytes / steps if steps else float("nan"),
                miss_mib_per_token=miss_bytes / steps / 2**20 if steps else float("nan"),
                io_ms_per_token=miss_bytes / steps / STORAGE_BPS * 1e3 if steps else float("nan"),
                prefill_reads=pre_reads, prefill_mib=pre_bytes / 2**20,
                per_app_miss=per_app_miss.tolist())


def per_layer_misses(traces, app_layer, layer, slot_range, nbytes):
    """Decode misses of one stored layer's cache, alone, for each slot count.
    The caches are independent, so the whole model's misses are the sum."""
    out = {}
    for s in slot_range:
        total = 0
        for tr in traces:
            apps = [a for a in range(len(app_layer)) if app_layer[a] == layer]
            sub = {"ids": tr["ids"][apps], "meta": tr["meta"]}
            r = replay(sub, [0] * len(apps), [s], [nbytes])
            total += r["req"] - r["hits"]
        out[s] = total
    return out


def allocate(curves, nbytes, budget, floor=16):
    """Greedy: start every cache at `floor` slots, then give the next slot to
    the cache whose next slot saves the most miss bytes per byte of slot
    memory, until the budget is spent. curves[c][s] = misses at s slots."""
    alloc = [floor] * len(curves)
    spent = sum(floor * b for b in nbytes)
    assert spent <= budget, "the floor alone is over budget"
    while True:
        best, gain = None, 0.0
        for c, cur in enumerate(curves):
            s = alloc[c]
            if s + 1 not in cur or spent + nbytes[c] > budget:
                continue
            g = (cur[s] - cur[s + 1])  # miss bytes saved / slot bytes = misses saved
            if g > gain:
                best, gain = c, g
        if best is None:
            return alloc
        alloc[best] += 1
        spent += nbytes[best]


def reuse(trace):
    """Cross-pass reuse per stored layer that runs more than once, over decode
    rows: r2 = |S2 & S1| / 8, r3 = |S3 & (S1 | S2)| / 8, and the router-weight
    share of each pass's mass on reused experts. Also adjacent-token overlap
    |S_t & S_t-1| / 8 per application."""
    ids, w = trace["ids"], trace["w"].astype(np.float64)
    app_layer = trace["app_layer"]
    n_prompt = int(trace["meta"]["n_prompt"])
    A, T, K = ids.shape
    rows = range(n_prompt, T)
    out = {"layers": {}, "adjacent": []}
    for layer in sorted(set(int(l) for l in app_layer)):
        apps = [a for a in range(A) if app_layer[a] == layer]
        if len(apps) < 2:
            continue
        r = {f"r{p + 1}": [] for p in range(1, len(apps))}
        rw = {f"r{p + 1}w": [] for p in range(1, len(apps))}
        for t in rows:
            seen = set()
            for p, a in enumerate(apps):
                cur = [int(e) for e in ids[a, t]]
                if p:
                    inter = [i for i, e in enumerate(cur) if e in seen]
                    r[f"r{p + 1}"].append(len(inter) / K)
                    tot = w[a, t].sum()
                    rw[f"r{p + 1}w"].append(w[a, t, inter].sum() / tot if tot else 0.0)
                seen.update(cur)
        out["layers"][layer] = {k: float(np.mean(v)) for k, v in {**r, **rw}.items()}
    for a in range(A):
        ov = [len(set(ids[a, t].tolist()) & set(ids[a, t - 1].tolist())) / K
              for t in range(n_prompt + 1, T)]
        out["adjacent"].append(float(np.mean(ov)) if ov else float("nan"))
    return out


def main(trace_dir, out_path):
    paths = sorted(Path(trace_dir).glob("*.npz"))
    traces = {p.stem: load(p) for p in paths}
    print(json.dumps({k: {"A": int(v["ids"].shape[0]), "T": int(v["ids"].shape[1]),
                          "n_prompt": int(v["meta"]["n_prompt"])} for k, v in traces.items()}),
          flush=True)
    json.dump({k: reuse(v) for k, v in traces.items()}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
