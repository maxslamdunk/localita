"""Summarise app-memory.log lines in a UTC window: phone-wide wired and free,
footprint, and per-turn context and wall tok/s (generate-start to
generate-end, which counts any wait on a locked phone).
Usage: python3 -I analyze.py <app-memory.log> <from ISO> <to ISO>"""
import re, sys, statistics
from datetime import datetime

path, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
for line in open(path):
    stamp = line.split(" ", 1)[0]
    if not (lo <= stamp <= hi) or "battery=" not in line:
        continue
    kv = dict(re.findall(r"(\S+?)=(\S+)", line))
    rows.append((stamp, line.split()[1], kv))

def num(kv, k):
    v = kv.get(k)
    return int(v) if v and v.isdigit() else None

wired = [num(kv, "sys-wired") for _, _, kv in rows if num(kv, "sys-wired") is not None]
free = [num(kv, "sys-free") for _, _, kv in rows if num(kv, "sys-free") is not None]
foot = [num(kv, "footprint") for _, _, kv in rows if num(kv, "footprint")]
gen = [num(kv, "sys-wired") for _, ev, kv in rows if ev.startswith("generate") and ev != "generate-failed"]
idle = [num(kv, "sys-wired") for _, ev, kv in rows if ev in ("turn-start",)]
q = statistics.quantiles(wired, n=10)
print(f"samples {len(rows)}; wired median {statistics.median(wired)} p90 {q[8]:.0f} max {max(wired)} MB;"
      f" samples > 5600 MB: {sum(w > 5600 for w in wired)}; free min {min(free)} MB,"
      f" samples < 100 MB: {sum(f < 100 for f in free)}")
print(f"footprint {min(foot)/1e9:.3f}–{max(foot)/1e9:.3f} GB; wired at turn start (GPU idle) "
      f"{min(idle)}–{max(idle)} MB; wired in generate lines median {statistics.median(gen)} MB")
start = None
for stamp, ev, kv in rows:
    t = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    if ev == "generate-start":
        start, ctx0 = t, kv.get("ctx")
    elif ev in ("generate-end", "generate-failed") and start:
        n = int(kv.get("generated", 0) or 0)
        secs = (t - start).total_seconds()
        print(f"turn {start:%H:%M:%S}–{t:%H:%M:%S} ctx {ctx0} -> {kv.get('ctx')} generated {n}"
              f" wall {secs:.0f} s" + (f" ({n/secs:.2f} tok/s incl. prefill)" if secs and n else "")
              + f" {ev}")
        start = None
