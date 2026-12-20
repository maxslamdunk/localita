"""Scores the two fills against predictions.md: footprint slope against KV
tokens (least squares over the per-turn `mem turn=` lines), end footprint,
phone-wide wired at the last turn, tok/s per turn, KV per turn, and each
turn's text by SHA-256."""
import hashlib, re, sys
from pathlib import Path

logs = Path(__file__).parent / "logs"

def parse(arm):
    turns, mem, texts = {}, {}, {}
    for line in (logs / f"fill-{arm}.log").read_text().splitlines():
        if m := re.search(r"\] turn (\d+) reason=\S+ .*?kv=(\d+) .*?tok_s=([\d.]+)", line):
            turns[int(m[1])] = (int(m[2]), float(m[3]))
        elif m := re.search(r"\] mem turn=(\d+) footprint=(\d+) .*?sys-free=(\d+) sys-wired=(\d+)", line):
            mem[int(m[1])] = (int(m[2]), int(m[3]), int(m[4]))
        elif m := re.search(r"\] turn (\d+) text (.*)$", line):
            texts[int(m[1])] = hashlib.sha256(m[2].encode()).hexdigest()[:16]
    return turns, mem, texts

def slope(points):
    n = len(points); mx = sum(x for x, _ in points) / n; my = sum(y for _, y in points) / n
    return sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)

res = {}
for arm in ("pool-on", "pool-off"):
    turns, mem, texts = parse(arm)
    pts = [(turns[t][0], mem[t][0] / 1e9) for t in sorted(mem) if t in turns]
    s = slope(pts) * 1000
    res[arm] = (turns, mem, texts)
    print(f"{arm}: slope {s:.4f} GB per 1K tokens over {len(pts)} turns, "
          f"footprint {pts[0][1]:.3f} -> {pts[-1][1]:.3f} GB (kv {pts[0][0]} -> {pts[-1][0]}), "
          f"last wired {mem[max(mem)][2]} MB free {mem[max(mem)][1]} MB")
on, off = res["pool-on"], res["pool-off"]
print("turn  kv_on kv_off  tok_s_on tok_s_off  diff%  text_same")
for t in sorted(set(on[0]) | set(off[0])):
    a, b = on[0].get(t), off[0].get(t)
    if a and b:
        print(f"{t:4} {a[0]:6} {b[0]:6} {a[1]:9.3f} {b[1]:9.3f} {100*(a[1]-b[1])/b[1]:6.1f}  "
              f"{on[2].get(t) == off[2].get(t)}")
