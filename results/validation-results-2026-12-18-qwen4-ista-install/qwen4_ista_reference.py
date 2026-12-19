#!/usr/bin/env python3
"""Independent reference for the Qwen4 `.gturbo` 2.0 files built from ISTA's
GGUF: the layout, and the SHA-256 of every output file, computed by streaming
the source ranges through a hash. Nothing is stored: the outputs exist only as
the bytes going through `hashlib`.

Written from the spec (the results.md beside it), not from the Swift
installer, so that the two agree only if both follow it.

    python3 -I qwen4_ista_reference.py layout            # layout.json beside this script
    python3 -I qwen4_ista_reference.py hash model_weights.bin token_embd.bin
    python3 -I qwen4_ista_reference.py hash ngram.bin    # 21.76 GB streamed
    python3 -I qwen4_ista_reference.py small             # the tokenizer/config files
    python3 -I qwen4_ista_reference.py ngram-check       # head offsets against unsloth's tables

Each `hash` run writes hash-<file>.json beside this script. Standard library
only.
"""
import concurrent.futures, hashlib, json, os, struct, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REV = "44ffdcf79f095f919c39039aec829d7591813fe9"
SPLIT1 = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
SPLIT2 = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
SIZES = {SPLIT1: 15_537_914_144, SPLIT2: 21_760_487_616}
SMALL_REPO = "unsloth/Qwen4-35B-A3B-MLX-4bit"
SMALL_REV = "f8a506500fc92edbc677b9155bf561745b85d942"
SMALL_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json",
               "generation_config.json"]

NUM_LAYERS = 40           # text layers; blk.40 is the MTP layer
ALIGN = 16384
NGRAM_VOCAB_BASE = 10_000_000
NGRAM_HEADS = 16
NGRAM_TENSOR_ROW_MULTIPLE = 512   # tables packed from row 0; tensor rows rounded up to this
NARROWED = (".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight", ".ssm_conv1d.weight")

# ggml type id -> (name, bytes per block, values per block); the seven a 2.0
# resident index may hold, plus the expert i-quants (skipped, never copied).
TYPES = {0: ("F32", 4, 1), 30: ("BF16", 2, 1), 8: ("Q8_0", 34, 32), 12: ("Q4_K", 144, 256),
         13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 23: ("IQ4_XS", 136, 256)}
EXPERT_TYPES = {16, 17, 18, 21, 22, 29}


def url(file, repo=REPO, rev=REV):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{file}"


def small_get(file, start=None, length=None, tries=6):
    """A read from the unsloth repo, whole or by range, retried."""
    for attempt in range(tries):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{start + length - 1}"}
            req = urllib.request.Request(url(file, SMALL_REPO, SMALL_REV), headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if length is not None and len(data) != length:
                raise RuntimeError(f"short read {len(data)} of {length}")
            return data
        except Exception as error:  # noqa: BLE001 (network: retry anything)
            if attempt + 1 == tries:
                raise
            time.sleep(2 * (attempt + 1))
            print(f"  retry {file} @{start}: {error}", file=sys.stderr)


def fetch(file, start, length, tries=6):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url(file), headers={"Range": f"bytes={start}-{start + length - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"HTTP {r.status}, wanted 206")
                total = int(r.headers["Content-Range"].split("/")[1])
                if total != SIZES[file]:
                    sys.exit(f"{file}: {total} bytes, pinned {SIZES[file]}")
                data = r.read()
                if len(data) != length:
                    raise RuntimeError(f"short read {len(data)} of {length}")
                return data
        except Exception as error:  # noqa: BLE001 (network: retry anything)
            if attempt + 1 == tries:
                raise
            time.sleep(2 * (attempt + 1))
            print(f"  retry {file} @{start}: {error}", file=sys.stderr)


class Header:
    """A GGUF header, read from the file's start by range."""
    SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, file):
        self.file, self.buf, self.pos = file, b"", 0

    def need(self, n):
        while self.pos + n > len(self.buf):
            want = min(16 << 20, SIZES[self.file] - len(self.buf))
            self.buf += fetch(self.file, len(self.buf), want)

    def take(self, fmt):
        n = struct.calcsize("<" + fmt)
        self.need(n)
        v = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += n
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("Q")
        self.need(n)
        s = self.buf[self.pos:self.pos + n]
        self.pos += n
        return s.decode("utf-8")

    def value(self, t):
        if t in self.SCALAR:
            return self.take(self.SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("I"), self.take("Q")
            values = [self.value(et) for _ in range(n)]
            return values if n <= 16 else None
        sys.exit(f"GGUF value type {t}")

    def read(self):
        if self.take("4s") != b"GGUF":
            sys.exit("not a GGUF file")
        version, n_tensors, n_kv = self.take("I"), self.take("Q"), self.take("Q")
        if version != 3:
            sys.exit(f"GGUF version {version}")
        meta = {}
        for _ in range(n_kv):
            key, t = self.string(), self.take("I")
            meta[key] = self.value(t)
        tensors = []
        for _ in range(n_tensors):
            name, nd = self.string(), self.take("I")
            dims = [self.take("Q") for _ in range(nd)]
            ttype, off = self.take("I"), self.take("Q")
            tensors.append({"name": name, "dims": dims, "type_id": ttype, "rel": off})
        align = meta.get("general.alignment", 32)
        data = (self.pos + align - 1) // align * align
        for t in tensors:
            t["offset"] = data + t["rel"]
        return meta, tensors, data


def tensor_bytes(t):
    if t["type_id"] not in TYPES:
        return None
    _, bpb, vpb = TYPES[t["type_id"]]
    ne0 = t["dims"][0]
    assert ne0 % vpb == 0, t
    rows = 1
    for d in t["dims"][1:]:
        rows *= d
    return rows * (ne0 // vpb) * bpb


def resident(name):
    if name == "token_embd.weight" or "_exps." in name or name.startswith("nextn."):
        return False
    if name.startswith("blk."):
        return int(name.split(".")[1]) < NUM_LAYERS
    return True


def primes_after(base, count):
    def is_prime(n):
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        d = 3
        while d * d <= n:
            if n % d == 0:
                return False
            d += 2
        return True
    out, p = [], base - 1
    while len(out) < count:
        p += 1
        if is_prime(p):
            out.append(p)
    return out


def layout():
    meta1, t1, data1 = Header(SPLIT1).read()
    meta2, t2, data2 = Header(SPLIT2).read()
    header = fetch(SPLIT1, 0, data1)
    out = {"split1": {"file": SPLIT1, "data_offset": data1, "tensors": len(t1),
                      "header_sha256": hashlib.sha256(header).hexdigest()},
           "split2": {"file": SPLIT2, "data_offset": data2, "tensors": len(t2)}}

    # model_weights.bin: resident tensors in ascending source offset, each at
    # the next 16 KB boundary.
    cursor, entries, segments = 0, [], []
    for t in sorted((t for t in t1 if resident(t["name"])), key=lambda t: t["offset"]):
        name, tid = t["name"], t["type_id"]
        if tid not in TYPES:
            sys.exit(f"{name}: type {tid} is not a resident type")
        src = tensor_bytes(t)
        narrowed = tid == 0 and name.endswith(NARROWED)
        start = (cursor + ALIGN - 1) // ALIGN * ALIGN
        if start > cursor:
            segments.append(("zero", start - cursor))
        size = src // 2 if narrowed else src
        segments.append(("narrow" if narrowed else "copy", SPLIT1, t["offset"], src))
        entries.append({"name": name, "type": "BF16" if narrowed else TYPES[tid][0],
                        "sourceType": "F32" if narrowed else None,
                        "shape": list(reversed(t["dims"])), "offset": start, "size": size,
                        "source_offset": t["offset"]})
        cursor = start + size
    end = (cursor + ALIGN - 1) // ALIGN * ALIGN
    if end > cursor:
        segments.append(("zero", end - cursor))
    out["model_weights.bin"] = {"size": end, "tensors": entries, "segments": segments}

    emb = next(t for t in t1 if t["name"] == "token_embd.weight")
    assert TYPES[emb["type_id"]][0] == "BF16"
    out["token_embd.bin"] = {"size": tensor_bytes(emb), "shape": list(reversed(emb["dims"])),
                             "segments": [("copy", SPLIT1, emb["offset"], tensor_bytes(emb))]}

    assert len(t2) == 1 and t2[0]["name"] == "per_layer_token_embd.weight"
    ng = t2[0]
    assert TYPES[ng["type_id"]][0] == "Q8_0" and ng["dims"][0] == 128
    rows = ng["dims"][1]
    primes = primes_after(NGRAM_VOCAB_BASE, NGRAM_HEADS)
    rounded = (sum(primes) + NGRAM_TENSOR_ROW_MULTIPLE - 1) // NGRAM_TENSOR_ROW_MULTIPLE * NGRAM_TENSOR_ROW_MULTIPLE
    if rounded != rows:
        sys.exit(f"n-gram rows {rows} != primes {sum(primes)} rounded up to {NGRAM_TENSOR_ROW_MULTIPLE}")
    heads, row = [], 0
    for h, p in enumerate(primes):
        heads.append({"head": h, "rows": p, "rowOffset": row, "fileOffset": row * 136, "size": p * 136})
        row += p
    out["ngram.bin"] = {"size": tensor_bytes(ng), "rows": rows, "heads": heads,
                        "segments": [("copy", SPLIT2, ng["offset"], tensor_bytes(ng))]}
    out["split2"]["data_end"] = ng["offset"] + tensor_bytes(ng)
    return out


def chunks(segments, piece=16 << 20):
    """(kind, file, offset, length) pieces in output order."""
    for seg in segments:
        if seg[0] == "zero":
            yield ("zero", None, 0, seg[1])
        elif seg[0] == "narrow":
            yield seg
        else:
            _, file, offset, length = seg
            done = 0
            while done < length:
                n = min(piece, length - done)
                yield ("copy", file, offset + done, n)
                done += n


def narrow(raw, label):
    """F32 little-endian -> BF16: keep the high half of each value. Every
    low half must be zero, or this is not lossless."""
    if raw[0::4].count(0) != len(raw) // 4 or raw[1::4].count(0) != len(raw) // 4:
        sys.exit(f"{label}: an F32 value has non-zero low 16 bits")
    out = bytearray(len(raw) // 2)
    out[0::2] = raw[2::4]
    out[1::2] = raw[3::4]
    return bytes(out)


def stream_hash(name, spec, workers=12):
    pieces = list(chunks(spec["segments"]))
    total = spec["size"]
    h = hashlib.sha256()
    done, t0, lock = 0, time.time(), threading.Lock()

    def get(p):
        kind, file, offset, length = p
        if kind == "zero":
            return bytes(length)
        raw = fetch(file, offset, length)
        return narrow(raw, f"{file}@{offset}") if kind == "narrow" else raw

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        window, it = [], iter(pieces)
        for p in it:
            window.append(pool.submit(get, p))
            if len(window) >= workers * 2:
                break
        while window:
            data = window.pop(0).result()
            h.update(data)
            done += len(data)
            nxt = next(it, None)
            if nxt is not None:
                window.append(pool.submit(get, nxt))
            if done % (1 << 30) < len(data):
                rate = done / max(time.time() - t0, 1e-9) / 1e6
                print(f"  {name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB, {rate:.0f} MB/s", file=sys.stderr)
    assert done == total, (name, done, total)
    return h.hexdigest()


def cmd_layout():
    lay = layout()
    with open(os.path.join(HERE, "layout.json"), "w") as f:
        json.dump(lay, f, indent=1, sort_keys=True)
    mw = lay["model_weights.bin"]
    print(f"split 1 data offset {lay['split1']['data_offset']}, header sha256 {lay['split1']['header_sha256']}")
    print(f"split 2 data offset {lay['split2']['data_offset']}, tensor end {lay['split2']['data_end']}")
    print(f"model_weights.bin {mw['size']} B, {len(mw['tensors'])} tensors, "
          f"{sum(1 for t in mw['tensors'] if t['sourceType'])} narrowed")
    print(f"token_embd.bin {lay['token_embd.bin']['size']} B, shape {lay['token_embd.bin']['shape']}")
    print(f"ngram.bin {lay['ngram.bin']['size']} B, {lay['ngram.bin']['rows']} rows")
    return lay


def cmd_hash(names):
    lay = layout()
    for name in names:
        t0 = time.time()
        digest = stream_hash(name, lay[name])
        rec = {"file": name, "size": lay[name]["size"], "sha256": digest,
               "seconds": round(time.time() - t0, 1), "source": f"{REPO}@{REV}"}
        with open(os.path.join(HERE, f"hash-{name}.json"), "w") as f:
            json.dump(rec, f, indent=1)
        print(json.dumps(rec))


def cmd_small():
    out = {}
    for name in SMALL_FILES:
        with urllib.request.urlopen(url(name, SMALL_REPO, SMALL_REV), timeout=120) as r:
            data = r.read()
        out[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    with open(os.path.join(HERE, "hash-small-files.json"), "w") as f:
        json.dump({"source": f"{SMALL_REPO}@{SMALL_REV}", "files": out}, f, indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))


def cmd_ngram_check():
    """Rows of ISTA's Q8_0 tables at the head offsets above, against the same
    rows of unsloth's 4-bit tables (pinned), by relative RMS. Aligned rows
    differ by 4-bit rounding (about 0.05-0.12); unrelated rows by about 1.4.
    Also reports whether the rows past the last table hold zero."""
    lay = layout()
    ng = lay["ngram.bin"]
    base = lay["split2"]["data_offset"]

    def q8_row(r):
        raw = fetch(SPLIT2, base + r * 136, 136)
        vals = []
        for b in range(4):
            blk = raw[b * 34:(b + 1) * 34]
            d = struct.unpack("<e", blk[:2])[0]
            vals += [d * q for q in struct.unpack("<32b", blk[2:])]
        return vals, raw

    # unsloth: shard header -> the three tensors of each head.
    idx = json.loads(small_get("model.safetensors.index.json"))
    headers = {}

    def st_tensor(name):
        shard = idx["weight_map"][name]
        if shard not in headers:
            n = struct.unpack("<Q", small_get(shard, 0, 8))[0]
            headers[shard] = (8 + n, json.loads(small_get(shard, 8, n)))
        start, h = headers[shard]
        return shard, start, h[name]

    def st_read(shard, offset, length):
        return small_get(shard, offset, length)

    prefix = next(k for k in idx["weight_map"] if ".ngram_embedding.0.weight" in k).rsplit(".0.weight", 1)[0]

    def mlx_row(head, r):
        out = {}
        for comp in ("weight", "scales", "biases"):
            shard, start, info = st_tensor(f"{prefix}.{head}.{comp}")
            rows, cols = info["shape"]
            width = cols * (4 if comp == "weight" else 2)
            out[comp] = (rows, st_read(shard, start + info["data_offsets"][0] + r * width, width))
        rows = out["weight"][0]
        words = struct.unpack(f"<{len(out['weight'][1]) // 4}I", out["weight"][1])
        q = [(w >> (4 * i)) & 15 for w in words for i in range(8)]
        bf = lambda b: [struct.unpack("<f", b"\0\0" + b[i:i + 2])[0] for i in range(0, len(b), 2)]
        s, z = bf(out["scales"][1]), bf(out["biases"][1])
        group = len(q) // len(s)
        return rows, [s[i // group] * q[i] + z[i // group] for i in range(len(q))]

    report = []
    for head in ng["heads"]:
        h, start = head["head"], head["rowOffset"]
        rows_mlx = None
        for r in (0, 1, head["rows"] // 2, head["rows"] - 1):
            a, _ = q8_row(start + r)
            rows_mlx, b = mlx_row(h, r)
            num = sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
            den = sum(y * y for y in b) ** 0.5 or 1.0
            report.append((h, r, num / den))
        print(f"head {h:2d}: rows {head['rows']} (unsloth {rows_mlx}), offset {start}, "
              f"rel RMS {', '.join(f'{x[2]:.3f}' for x in report[-4:])}")
        assert rows_mlx == head["rows"], (h, rows_mlx, head["rows"])
    end = ng["heads"][-1]["rowOffset"] + ng["heads"][-1]["rows"]
    tail = fetch(SPLIT2, base + end * 136, (ng["rows"] - end) * 136)
    print(f"rows {end}..<{ng['rows']} ({ng['rows'] - end}) past the last table: "
          f"{'all zero' if tail == bytes(len(tail)) else 'not zero'}")
    worst = max(x[2] for x in report)
    print(f"worst rel RMS over {len(report)} rows: {worst:.3f}")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("layout", [])
    {"layout": lambda: cmd_layout(), "hash": lambda: cmd_hash(args), "small": cmd_small,
     "ngram-check": cmd_ngram_check}[cmd]()
