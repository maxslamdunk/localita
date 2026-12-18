#!/usr/bin/env python3
"""Our GPU-resident Qwen4 weights (unsloth MLX, 8-bit affine group 64) against
the same tensors as ISTA's GGUF stores them, from gguf_tensors.json.

Ours is derived from each tensor's shape: an MLX 8-bit matrix is 8 bits per
value plus a BF16 scale and bias per 64 values (8.5 bpw); the router, norms,
conv weights, A_log and dt_bias are BF16, unquantized (docs/QWEN4_PORT.md).
Excluded on both sides: routed experts, token_embd (ours is read by pread,
not wired), the MTP layer (blk.40, nextn), and the n-gram tables (not in this
GGUF; ISTA ships them apart, at Q8_0 or BF16).

    python3 -I resident_compare.py
"""
import collections, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "gguf_tensors.json")))
ALIGN = 16384

def ours(name, dims, values):
    if len(dims) == 1 or "ffn_gate_inp.weight" in name or "ssm_conv1d" in name:
        return values * 2                      # BF16
    return values * 17 // 16                   # 8-bit + BF16 scale/bias per 64

rows = []
for r in d["tensors"]:
    n = r["name"]
    if "_exps" in n or n.startswith("token_embd") or n.startswith("blk.40.") or ".nextn." in n:
        continue
    g = re.sub(r"blk\.\d+\.", "", n)
    if n.startswith("output"):
        g = n
    rows.append((g, r["type"], r["bytes"], ours(n, r["dims"], r["values"])))

agg = collections.OrderedDict()
for g, t, ib, ob in sorted(rows, key=lambda x: -x[3]):
    a = agg.setdefault(g, [collections.Counter(), 0, 0, 0])
    a[0][t] += 1; a[1] += ib; a[2] += ob; a[3] += 1
tot_i = tot_o = tot_min = 0
print(f"{'tensor':32s} {'n':>3s} {'ISTA type(s)':24s} {'ours MB':>9s} {'ISTA MB':>9s} {'min MB':>9s}")
for g, (types, ib, ob, n) in agg.items():
    tot_i += ib; tot_o += ob; tot_min += min(ib, ob)
    ts = ",".join(f"{t}x{c}" if len(types) > 1 else t for t, c in types.most_common())
    print(f"{g:32s} {n:3d} {ts:24s} {ob/1e6:9.1f} {ib/1e6:9.1f} {min(ib,ob)/1e6:9.1f}")
pad = len(rows) * ALIGN // 2
print(f"{'total (no alignment)':32s}     {'':24s} {tot_o/1e6:9.1f} {tot_i/1e6:9.1f} {tot_min/1e6:9.1f}")
print(f"tensors: {len(rows)}; 16 KB alignment adds about {pad/1e6:.1f} MB to ours")
print(f"saving, ISTA as is: {(tot_o-tot_i)/1e9:.3f} GB; taking the smaller per tensor (keep our BF16 router and 8-bit K/V/indexer/PLE): {(tot_o-tot_min)/1e9:.3f} GB")
