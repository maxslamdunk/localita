#!/usr/bin/env python3
"""Builds IQ expert layer files straight from ISTA's GGUF on Hugging Face, with
HTTP range requests for only the layers' expert tensors, and sends each to the
phone. The bytes and layout are gguf_experts_relayout.py's (in
results/validation-results-2026-12-10-qwen4-iq3xxs-quality/): each file must
match the SHA-256 that script recorded in iq_layout.json, or nothing is sent.
One layer at a time: the Mac holds at most one layer's tensors and its file.

    python3 -I hf_experts_to_phone.py --layout iq_layout.json --work DIR --layers 20-39 [--no-send]

Resumes from DIR/sent.txt (shared with copy-to-phone.sh). Standard library only.
"""
import argparse, hashlib, json, os, struct, subprocess, sys, time, urllib.request

REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REV = "44ffdcf79f095f919c39039aec829d7591813fe9"
FILE = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/{FILE}"
BLOCK = {16: 66, 17: 74, 18: 98, 21: 110, 22: 82, 29: 56}   # ggml i-quant id -> bytes per 256 values
ALIGN, PART_ALIGN = 16384, 16
DEVICE = os.environ.get("DEVICE", "42F93595-A5B1-5E99-94A2-DF741A8D78F0")
BID = "io.github.maxslamdunk.Localita"
DEST = "Library/Application Support/TurboFieldfare/qwen4.gturbo/packed_experts_iq"


def align(v, a): return (v + a - 1) // a * a


def fetch(start, length, out=None, tries=6):
    """Bytes [start, start+length) of the file, into memory or appended to `out`."""
    got = b"" if out is None else None
    done = 0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start + done}-{start + length - 1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206: raise IOError(f"HTTP {r.status}, wanted 206")
                while done < length:
                    t = time.time()
                    chunk = r.read(min(1 << 20, length - done))
                    if not chunk: break
                    # A connection that trickles never times out: drop one
                    # slower than 1 MiB a minute and resume on a new one.
                    if time.time() - t > 60: raise IOError("stalled under 1 MiB/min")
                    if out is None: got += chunk
                    else: out.write(chunk)
                    done += len(chunk)
            if done == length: return got
        except Exception as e:  # network: retry from where it stopped
            print(f"  retry {attempt + 1} at {done}/{length}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    sys.exit(f"FAIL: range {start}+{length} incomplete after {tries} tries")


class Header:
    """Tensor table of a GGUF v3 file, read with range requests."""
    def __init__(self):
        self.buf = b""
        self.pos = 0

    def need(self, n):
        while self.pos + n > len(self.buf):
            self.buf += fetch(len(self.buf), 16 << 20)

    def take(self, fmt):
        n = struct.calcsize(fmt); self.need(n)
        v = struct.unpack_from("<" + fmt, self.buf, self.pos); self.pos += n
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("Q"); self.need(n)
        s = self.buf[self.pos:self.pos + n]; self.pos += n
        return s.decode("utf-8", "replace")

    SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(self, t):
        if t in self.SCALAR: return self.take(self.SCALAR[t])
        if t == 8: return self.string()
        if t == 9:
            et, n = self.take("I"), self.take("Q")
            if et in self.SCALAR:   # skip numeric arrays without decoding them
                size = struct.calcsize(self.SCALAR[et]) * n; self.need(size); self.pos += size
                return None
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")

    def read(self):
        if self.take("4s") != b"GGUF": sys.exit("not a GGUF file")
        version, n_tensors, n_kv = self.take("I"), self.take("Q"), self.take("Q")
        assert version == 3, version
        alignment = 32
        for _ in range(n_kv):
            key, t = self.string(), self.take("I")
            v = self.value(t)
            if key == "general.alignment": alignment = v
        tensors = {}
        for _ in range(n_tensors):
            name, nd = self.string(), self.take("I")
            dims = [self.take("Q") for _ in range(nd)]
            ttype, off = self.take("I"), self.take("Q")
            tensors[name] = (dims, ttype, off)
        data_start = align(self.pos, alignment)
        return {k: (d, t, data_start + o) for k, (d, t, o) in tensors.items()}


def build(layer, tensors, entry, work):
    parts = {}
    for p in ("gate", "up", "down"):
        dims, ttype, off = tensors[f"blk.{layer}.ffn_{p}_exps.weight"]
        cols, rows, experts = dims
        if ttype not in BLOCK: sys.exit(f"blk.{layer}.ffn_{p}_exps: type {ttype} is not an i-quant")
        nbytes = experts * rows * (cols // 256 * BLOCK[ttype])
        path = os.path.join(work, f"tensor_{p}.part")
        t0 = time.time()
        with open(path, "wb") as f: fetch(off, nbytes, out=f)
        print(f"  {p}: {nbytes / 2**20:.0f} MiB in {time.time() - t0:.0f} s", flush=True)
        parts[p] = (ttype, rows, experts, nbytes // experts, path)
    (gt, _, E, gb, gp), (ut, _, _, ub, up), (dt, _, _, db, dp) = parts["gate"], parts["up"], parts["down"]
    assert gt == ut == entry["gate_up_type_id"] and dt == entry["down_type_id"] and gb == ub
    up_off = align(gb, PART_ALIGN); down_off = align(up_off + gb, PART_ALIGN)
    stride = align(down_off + db, ALIGN)
    assert (0, up_off, down_off, stride) == (entry["gate_offset"], entry["up_offset"], entry["down_offset"], entry["stride"])
    out = os.path.join(work, entry["file"])
    h = hashlib.sha256()
    with open(gp, "rb") as g, open(up, "rb") as u, open(dp, "rb") as d, open(out + ".part", "wb") as o:
        for _ in range(E):
            blob = bytearray(stride)
            blob[0:gb] = g.read(gb)
            blob[up_off:up_off + gb] = u.read(gb)
            blob[down_off:down_off + db] = d.read(db)
            h.update(blob); o.write(blob)
    for _, _, _, _, path in parts.values(): os.remove(path)
    if h.hexdigest() != entry["sha256"]:
        os.remove(out + ".part")
        sys.exit(f"FAIL {entry['file']}: sha256 {h.hexdigest()} is not the cluster's {entry['sha256']}")
    os.replace(out + ".part", out)
    open(out + ".ok", "w").close()
    return out


def send(path, name, tries=4):
    """Sends one whole file. A locked phone refuses writes into the container,
    so a failure waits and tries again before giving up."""
    for attempt in range(tries):
        r = subprocess.run(["xcrun", "devicectl", "device", "copy", "to", "--device", DEVICE,
                            "--domain-type", "appDataContainer", "--domain-identifier", BID,
                            "--source", path, "--destination", f"{DEST}/{name}", "--quiet"])
        if r.returncode == 0: return
        print(f"  send {name} failed (attempt {attempt + 1}); is the phone unlocked?", flush=True)
        time.sleep(30)
    sys.exit(f"FAIL: could not send {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--layers", default="20-39")
    ap.add_argument("--no-send", action="store_true")
    a = ap.parse_args()
    layout = json.load(open(a.layout))
    os.makedirs(a.work, exist_ok=True)
    sent_path = os.path.join(a.work, "sent.txt")
    sent = set(open(sent_path).read().split()) if os.path.exists(sent_path) else set()
    t0 = time.time()
    tensors = Header().read()
    print(f"header: {len(tensors)} tensors in {time.time() - t0:.0f} s", flush=True)
    lo, hi = map(int, a.layers.split("-"))
    for layer in range(lo, hi + 1):
        entry = layout["layers"][str(layer)]
        if entry["file"] in sent: print(f"skip {entry['file']} (sent)"); continue
        path = os.path.join(a.work, entry["file"])
        if os.path.exists(path) and os.path.exists(path + ".ok"):
            print(f"built {entry['file']} earlier, sha256 matched", flush=True)
        else:
            t0 = time.time()
            path = build(layer, tensors, entry, a.work)
            print(f"built {entry['file']}, sha256 matches, {time.time() - t0:.0f} s", flush=True)
        if a.no_send: continue
        send(path, entry["file"])
        os.remove(path); os.remove(path + ".ok")
        with open(sent_path, "a") as f: f.write(entry["file"] + "\n")
        print(f"sent {entry['file']}", flush=True)
    if not a.no_send and all(e["file"] in set(open(sent_path).read().split()) for e in layout["layers"].values()):
        send(a.layout, "iq_layout.json")
        print("sent iq_layout.json; all layers on the phone", flush=True)


if __name__ == "__main__":
    main()
