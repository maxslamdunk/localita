import sys, struct, hashlib
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research-results-2026-12-18-qwen4-inherited-assumptions"))
import gguf_tensor_census as g
h = g.Header(); v, meta, ts = h.read()
align = meta.get("general.alignment", 32)
data0 = (h.pos + align - 1) // align * align
print("alignment", align, "data offset", data0)
bad = 0; total = 0
for name, dims, t, off in ts:
    if not (name.endswith("ffn_gate_inp.weight") or name.endswith("ssm_conv1d.weight") or name.endswith("ffn_gate_inp_shexp.weight")): continue
    if name.startswith("blk.40"): continue
    n = 1
    for d in dims: n *= d
    raw, _ = g.fetch(data0 + off, n * 4)
    assert len(raw) == n * 4
    u = struct.unpack(f"<{n}I", raw)
    nz = sum(1 for x in u if x & 0xFFFF)
    total += 1
    if nz: bad += 1
    print(f"{name:34s} {g.TYPES[t][0]} n={n:7d} nonzero-low16={nz}")
print("tensors", total, "with non-zero low bits", bad)
