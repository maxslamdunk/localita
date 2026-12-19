#!/usr/bin/env python3
"""A GGUF v3 header reader that keeps every key, arrays included.

Reads from a local path or an HTTP(S) URL; a URL is read by range requests
(16 MiB at a time), so nothing past the header is downloaded. Standard library
only. Used by `check_tokenizer_config.py` and `mapping_check.py`.

    from gguf_header import read_header
    h = read_header(path_or_url)
    h.meta["qwen4exp.block_count"], h.tensors["blk.0.ssm_a"], h.data_offset
"""
from __future__ import annotations

import struct
import sys
import urllib.request
from dataclasses import dataclass, field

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
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


@dataclass
class Tensor:
    name: str
    dims: list[int]          # ggml order: dims[0] is the contiguous (input) axis
    type_id: int
    offset: int              # relative to the data section

    @property
    def type(self) -> str:
        return TYPES[self.type_id][0]

    @property
    def nbytes(self) -> int:
        _, bpb, vpb = TYPES[self.type_id]
        n = 1
        for d in self.dims:
            n *= d
        return n // vpb * bpb

    @property
    def row_bytes(self) -> int:
        _, bpb, vpb = TYPES[self.type_id]
        return self.dims[0] // vpb * bpb


@dataclass
class Header:
    version: int = 0
    meta: dict = field(default_factory=dict)
    tensors: dict = field(default_factory=dict)
    data_offset: int = 0
    file_size: int = 0


class Source:
    """Byte access to a local file or a URL."""

    def __init__(self, where: str):
        self.where = where
        self.remote = where.startswith(("http://", "https://"))
        self.size = None
        if not self.remote:
            self.f = open(where, "rb")
            self.f.seek(0, 2)
            self.size = self.f.tell()

    def read(self, start: int, length: int) -> bytes:
        if not self.remote:
            self.f.seek(start)
            return self.f.read(length)
        req = urllib.request.Request(self.where, headers={"Range": f"bytes={start}-{start + length - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                sys.exit(f"HTTP {r.status}, wanted 206")
            self.size = int(r.headers["Content-Range"].split("/")[1])
            return r.read()


class _Reader:
    def __init__(self, src: Source):
        self.src, self.buf, self.pos = src, b"", 0

    def need(self, n):
        while self.pos + n > len(self.buf):
            chunk = self.src.read(len(self.buf), 16 << 20)
            if not chunk:
                raise EOFError("GGUF header runs past the end of the file")
            self.buf += chunk

    def take(self, fmt):
        n = struct.calcsize(fmt)
        self.need(n)
        v = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += n
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("Q")
        self.need(n)
        s = self.buf[self.pos:self.pos + n]
        self.pos += n
        return s.decode("utf-8", "surrogateescape")

    def value(self, t):
        if t in SCALAR:
            return self.take(SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("I"), self.take("Q")
            if et in SCALAR:
                size = struct.calcsize(SCALAR[et])
                self.need(size * n)
                out = list(struct.unpack_from(f"<{n}{SCALAR[et]}", self.buf, self.pos))
                self.pos += size * n
                return out
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")


def read_header(where: str) -> Header:
    src = Source(where)
    r = _Reader(src)
    if r.take("4s") != b"GGUF":
        raise ValueError(f"{where}: not a GGUF file")
    h = Header()
    h.version = r.take("I")
    n_tensors, n_kv = r.take("Q"), r.take("Q")
    for _ in range(n_kv):
        key, t = r.string(), r.take("I")
        h.meta[key] = r.value(t)
    for _ in range(n_tensors):
        name, nd = r.string(), r.take("I")
        dims = [r.take("Q") for _ in range(nd)]
        ttype, off = r.take("I"), r.take("Q")
        h.tensors[name] = Tensor(name, dims, ttype, off)
    align = h.meta.get("general.alignment", 32)
    h.data_offset = (r.pos + align - 1) // align * align
    h.file_size = src.size or 0
    h.source = src
    return h


def tensor_bytes(h: Header, name: str, row_start: int = 0, rows: int | None = None) -> bytes:
    """Raw bytes of rows [row_start, row_start + rows) of a tensor, rows along dims[1:] flattened."""
    t = h.tensors[name]
    total_rows = t.nbytes // t.row_bytes
    rows = total_rows - row_start if rows is None else rows
    start = h.data_offset + t.offset + row_start * t.row_bytes
    return h.source.read(start, rows * t.row_bytes)


if __name__ == "__main__":
    hdr = read_header(sys.argv[1])
    print(f"GGUF v{hdr.version}, {len(hdr.meta)} keys, {len(hdr.tensors)} tensors, data at {hdr.data_offset:,}")
    for k, v in hdr.meta.items():
        if isinstance(v, list):
            print(f"{k}: array[{len(v)}] {v[:8]!r}{'…' if len(v) > 8 else ''}")
        elif isinstance(v, str) and len(v) > 200:
            print(f"{k}: str[{len(v)}] {v[:120]!r}…")
        else:
            print(f"{k}: {v!r}")
