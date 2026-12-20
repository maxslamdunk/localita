"""Summarize Qwen4 harness logs: one row per log given on the command line."""
import re, statistics, sys
print("| run | slots | tok/s | hit | bytes/tok MiB | io ms/tok | cb1-wait ms/tok | prefill s | peak GB | sys-wired median / max MB | sys-free min MB | available min GB | thermal end | battery |")
print("|" + " --- |" * 14)
for p in sys.argv[1:]:
    t = open(p, errors="replace").read()
    d = re.search(r"done prompt=\d+ prefill_s=([\d.]+) generated=(\d+) decode_s=([\d.]+) tok_s=([\d.]+) io_s=([\d.]+) cb1wait_s=([\d.]+) hit=([\d.]+) peak=(\d+) thermal=(\w+)", t)
    if not d:
        print(f"| {p.split('/')[-1]} | (no done line) |"); continue
    pre, gen, dec, tps, io, cb1, hit, peak, th = d.groups(); gen = int(gen)
    slots = re.search(r"model-loaded slots=(\d+)", t).group(1)
    b = re.search(r"decode_bytes_per_token_mib=([\d.]+)", t).group(1)
    mem = [l for l in t.splitlines() if " mem " in l and " text " not in l][1:]  # skip the pre-load sample
    wired = [int(x) for l in mem for x in re.findall(r"sys-wired=(\d+)", l)]
    free = [int(x) for l in mem for x in re.findall(r"sys-free=(\d+)", l)]
    avail = [int(x) for l in mem for x in re.findall(r"available=(\d+)", l)]
    bat = re.search(r"battery=(\S+)", t).group(1)
    name = p.split("/")[-1].removesuffix(".log")
    print(f"| {name} | {slots} | {float(tps):.3f} | {float(hit)*100:.2f}% | {b} | {float(io)/gen*1000:.1f} | {float(cb1)/gen*1000:.1f} | {float(pre):.2f} | {int(peak)/1e9:.3f} | {statistics.median(wired):.0f} / {max(wired)} | {min(free)} | {min(avail)/1e9:.2f} | {th} | {bat} |")
