#!/usr/bin/env python3
"""Every tensor in ISTA's pinned Qwen4 GGUF: name, shape, ggml type, bytes.

Reads only the file's header, with HTTP range requests (16 MiB at a time, a
few requests in all); never downloads the tensors. Writes `gguf_tensors.json`
beside this script and prints a summary by category.

    python3 -I results/research-results-2026-12-18-qwen4-inherited-assumptions/gguf_tensor_census.py

Standard library only. The header reader is the one in
Scripts/generate_qwen4_iq_install_table.py.
"""
import collections, json, os, struct, sys, urllib.request

REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REV = "44ffdcf79f095f919c39039aec829d7591813fe9"
FILE = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/{FILE}"

# ggml type id -> (name, bytes per block, values per block)
TYPES = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256), 16: ("IQ2_XXS", 66, 256), 17: ("IQ2_XS", 74, 256),
    18: ("IQ3_XXS", 98, 256), 19: ("IQ1_S", 50, 256), 20: ("IQ4_NL", 18, 32), 21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1), 25: ("I16", 2, 1),
    26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1), 29: ("IQ1_M", 56, 256), 30: ("BF16", 2, 1),
}


def fetch(start, length):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206:
            sys.exit(f"HTTP {r.status}, wanted 206")
        return r.read(), int(r.headers["Content-Range"].split("/")[1])


class Header:
    SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self):
        self.buf, self.pos, self.size, self.requests = b"", 0, 0, 0

    def need(self, n):
        while self.pos + n > len(self.buf):
            data, self.size = fetch(len(self.buf), 16 << 20)
            self.requests += 1
            self.buf += data

    def take(self, fmt):
        n = struct.calcsize(fmt); self.need(n)
        v = struct.unpack_from("<" + fmt, self.buf, self.pos); self.pos += n
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("Q"); self.need(n)
        s = self.buf[self.pos:self.pos + n]; self.pos += n
        return s.decode("utf-8", "replace")

    def value(self, t):
        if t in self.SCALAR:
            return self.take(self.SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("I"), self.take("Q")
            if et in self.SCALAR:
                size = struct.calcsize(self.SCALAR[et]) * n; self.need(size); self.pos += size
                return None
            return [self.value(et) for _ in range(n)] if n < 64 else [self.value(et) for _ in range(n)][:0]
        sys.exit(f"GGUF value type {t}")

    def read(self):
        if self.take("4s") != b"GGUF":
            sys.exit("not a GGUF file")
        version, n_tensors, n_kv = self.take("I"), self.take("Q"), self.take("Q")
        meta = {}
        for _ in range(n_kv):
            key, t = self.string(), self.take("I")
            v = self.value(t)
            if not isinstance(v, list) or len(v) < 64:
                meta[key] = v
        tensors = []
        for _ in range(n_tensors):
            name, nd = self.string(), self.take("I")
            dims = [self.take("Q") for _ in range(nd)]
            ttype, off = self.take("I"), self.take("Q")
            tensors.append((name, dims, ttype, off))
        return version, meta, tensors


def category(name):
    if name.startswith("token_embd"):
        return "token_embd"
    if name.startswith("output.") or name == "output.weight":
        return "output head"
    if "_exps" in name:
        return "routed experts"
    if "_shexp" in name:
        return "shared expert"
    if "ffn_gate_inp" in name:
        return "router"
    if any(k in name for k in ("attn_q.", "attn_k.", "attn_v.", "attn_output", "attn_qkv", "attn_gate")):
        return "attention / deltanet proj"
    if "ssm" in name:
        return "deltanet (ssm_*)"
    if "norm" in name:
        return "norms"
    return "other: " + name.split(".")[-2] if name.count(".") >= 2 else "other: " + name


def main():
    h = Header()
    version, meta, tensors = h.read()
    rows = []
    for name, dims, ttype, off in tensors:
        tname, bpb, vpb = TYPES[ttype]
        n = 1
        for d in dims:
            n *= d
        assert n % vpb == 0, (name, dims, tname)
        rows.append({"name": name, "dims": dims, "type": tname, "bytes": n // vpb * bpb, "values": n})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_tensors.json")
    with open(out, "w") as f:
        json.dump({"url": URL, "file_bytes": h.size, "gguf_version": version,
                   "header_requests": h.requests, "tensors": rows}, f, indent=0)
    by_cat = collections.defaultdict(lambda: collections.Counter())
    by_cat_bytes = collections.Counter()
    for r in rows:
        c = category(r["name"])
        by_cat[c][r["type"]] += r["bytes"]
        by_cat_bytes[c] += r["bytes"]
    print(f"{FILE}: {h.size:,} B, GGUF v{version}, {len(rows)} tensors, header read in {h.requests} range requests")
    total = 0
    for c, b in sorted(by_cat_bytes.items(), key=lambda kv: -kv[1]):
        total += b
        mix = ", ".join(f"{t} {v / 1e9:.3f}" for t, v in by_cat[c].most_common())
        print(f"{c:30s} {b / 1e9:8.3f} GB   {mix}")
    print(f"{'total':30s} {total / 1e9:8.3f} GB")


if __name__ == "__main__":
    main()
