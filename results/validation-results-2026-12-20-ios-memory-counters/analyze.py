"""Reads app-memory.log lines from one fill and tests the predictions:
gpu-alloc against phone-wide wired, spikes and their neighbours, per-turn
figures, and paging rates.
Usage: python3 -I analyze.py <app-memory.log> <from ISO> <to ISO> [--rows]"""
import re, sys, statistics
from datetime import datetime

path, lo, hi = sys.argv[1:4]
rows = []
for line in open(path):
    stamp = line.split(" ", 1)[0]
    if not (lo <= stamp <= hi) or "gpu-alloc=" not in line:
        continue
    kv = dict(re.findall(r"(\S+?)=(\S+)", line))
    ev = line.split()[1]
    def n(k):
        v = kv.get(k, "")
        try: return float(v)
        except ValueError: return None
    rows.append(dict(t=datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"), ev=ev, kv=kv, n=n,
                     wired=n("sys-wired"), free=n("sys-free"), gpu=n("gpu-alloc"),
                     gfx=n("gfx"), nofp=n("gfx-nofp"), internal=n("internal"),
                     comp=n("compressed"), sysc=n("sys-compressor"),
                     foot=(n("footprint") or 0) / 1e6, dt=n("dt"),
                     pin=n("d-pageins"), pout=n("d-pageouts"), cmp=n("d-compressions"),
                     dcmp=n("d-decompressions"), gen=n("generated")))
if not rows:
    sys.exit("no rows with counters in the window")

def rate(r, k):
    return r[k] / r["dt"] if r[k] is not None and r["dt"] else None

if "--rows" in sys.argv:
    print("time      event          gen  wired free  gpu  gfx nofp intern comp sysc foot  pin/s cmp/s dcmp/s")
    for r in rows:
        f = lambda v, w=5: (f"{v:{w}.0f}" if v is not None else " " * (w - 1) + "-")
        print(f"{r['t']:%H:%M:%S} {r['ev'][:14]:14} {f(r['gen'])} {f(r['wired'])} {f(r['free'],4)}"
              f" {f(r['gpu'])} {f(r['gfx'],4)} {f(r['nofp'],4)} {f(r['internal'],6)} {f(r['comp'],4)}"
              f" {f(r['sysc'],4)} {f(r['foot'])} {f(rate(r,'pin'),6)} {f(rate(r,'cmp'),5)} {f(rate(r,'dcmp'),6)}")

gen = [r for r in rows if r["ev"].startswith(("generate", "tick")) and r["ev"] not in ("generate-start",)]
idle = [r for r in rows if r["ev"] in ("turn-start", "generate-start", "turn-end", "model-ready")]
gpu = [r["gpu"] for r in gen if r["gpu"] is not None]
wired = [r["wired"] for r in gen]
print(f"\nsamples {len(rows)} ({len(gen)} while generating), {rows[0]['t']:%H:%M:%S}–{rows[-1]['t']:%H:%M:%S}")
print(f"gpu-alloc while generating: min {min(gpu):.0f} median {statistics.median(gpu):.0f} max {max(gpu):.0f} MB")
print(f"wired while generating: median {statistics.median(wired):.0f} max {max(wired):.0f};"
      f" > 5600: {sum(w > 5600 for w in wired)}; free min {min(r['free'] for r in rows):.0f},"
      f" < 100: {sum(r['free'] < 100 for r in rows)}")
if idle:
    iw = [r["wired"] for r in idle]
    print(f"wired at turn boundaries: {min(iw):.0f}–{max(iw):.0f} MB; generating median − boundary median"
          f" = {statistics.median(wired) - statistics.median(iw):.0f} MB vs gpu-alloc median {statistics.median(gpu):.0f}")
for k in ("gfx", "nofp", "internal", "comp", "foot"):
    v = [r[k] for r in gen if r[k] is not None]
    if v: print(f"{k}: {min(v):.0f}–{max(v):.0f} MB")

# Spikes: wired >= 600 MB over the median of the surrounding 15 generating samples.
print("\nspikes (wired >= local median + 600 MB):")
found = 0
for i, r in enumerate(gen):
    window = [g["wired"] for g in gen[max(0, i - 7): i + 8]]
    base = statistics.median(window)
    if r["wired"] >= base + 600:
        found += 1
        nb = [g["gpu"] for g in gen[max(0, i - 2): i + 3] if g is not r and g["gpu"] is not None]
        print(f"  {r['t']:%H:%M:%S} {r['ev'][:10]} gen={r['gen']:.0f} wired {r['wired']:.0f} (local {base:.0f})"
              f" gpu-alloc {r['gpu']:.0f} (neighbours {min(nb):.0f}–{max(nb):.0f}) gfx {r['gfx']} nofp {r['nofp']}"
              f" free {r['free']:.0f} pin/s {rate(r,'pin') or 0:.0f} cmp/s {rate(r,'cmp') or 0:.0f}")
print(f"  {found} spike samples")

# Per turn
print("\nturns:")
start = None
for r in rows:
    if r["ev"] == "generate-start":
        start = r
    elif r["ev"] in ("generate-end", "generate-failed", "generate-cancelled") and start:
        seg = [g for g in gen if start["t"] <= g["t"] <= r["t"]]
        sg = [g["gpu"] for g in seg if g["gpu"] is not None]
        print(f"  {start['t']:%H:%M:%S}–{r['t']:%H:%M:%S} ctx {start['kv'].get('ctx')} -> {r['kv'].get('ctx')}"
              f" gen {r['kv'].get('generated')} wired max {max((g['wired'] for g in seg), default=0):.0f}"
              f" gpu-alloc {min(sg, default=0):.0f}–{max(sg, default=0):.0f} {r['ev']}"
              f" wall tok/s {float(r['kv'].get('generated', 0)) / max(1, (r['t'] - start['t']).total_seconds()):.2f}")
        start = None
