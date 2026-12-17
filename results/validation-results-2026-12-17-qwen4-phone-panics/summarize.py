#!/usr/bin/env python3
"""Summarize iOS panic-full and JetsamEvent .ips files without printing device identifiers.

Usage: python3 -I summarize.py <dir with panic-full-*.ips and JetsamEvent-*.ips>
The raw .ips files are not committed: they hold device identifiers.
"""
import collections, datetime, glob, json, os, re, sys

def load(path):
    text = open(path).read()
    i = text.index("\n")
    return json.loads(text[:i]), json.loads(text[i + 1:])

d = sys.argv[1]
for path in sorted(glob.glob(os.path.join(d, "panic-full-*.ips"))):
    _, b = load(path)
    ps = b["panicString"]
    print("==", os.path.basename(path))
    print("  ", ps.split("\n")[0][:200])
    m = re.search(r"Boot\s*:\s*(0x[0-9a-f]+).*?Sleep\s*:\s*(0x[0-9a-f]+).*?Wake\s*:\s*(0x[0-9a-f]+).*?Calendar:\s*(0x[0-9a-f]+)", ps, re.S)
    if m:
        print("   " + "  ".join(f"{n} {datetime.datetime.fromtimestamp(int(v, 16))}" for n, v in zip(["boot", "sleep", "wake", "panic"], m.groups())))
    pt = re.search(r"Panicked task .*?: (pid \d+: \S+)", ps)
    print("   panicked task:", pt.group(1) if pt else "?")
    mem = b["memoryStatus"]["memoryPages"]
    print("   pages free/wired/fileBacked:", mem["free"], mem["wired"], mem["fileBacked"], "processes:", len(b["processByPid"]))
    apps = [p for p in b["processByPid"].values() if "Turbo" in (p.get("procname") or "")]
    if not apps:
        print("   app: not running")
    for p in apps:
        print("   app: threads", len(p.get("threadById", {})), "flags", p.get("flags"), "resident MB", round(p.get("residentMemoryBytes", 0) / 1e6, 2), "user s", p.get("userTimeTask"))
    imgs = b["binaryImages"]
    for p in b["processByPid"].values():
        for t in p.get("threadById", {}).values():
            kf = t.get("kernelFrames", [])
            name = t.get("name") or t.get("dispatch_queue_label") or ""
            if "TH_UNINT" in t.get("state", []) and not t.get("continuation") and len(kf) >= 7 and (p.get("pid") != 0 or name in ("IOPCIConfigurator",) or name.startswith("thread call")):
                kexts = sorted({imgs[f[0]][0][:8] for f in kf} - {imgs[0][0][:8], "00000000"})
                print("   blocked:", p.get("procname"), name, "frames", len(kf), "kexts", kexts)

print()
for path in sorted(glob.glob(os.path.join(d, "JetsamEvent-*.ips"))):
    _, b = load(path)
    procs = b.get("processes", [])
    r = collections.Counter(p.get("reason") for p in procs if p.get("reason"))
    app = [(round(p.get("rpages", 0) * 16384 / 1e9, 2), p.get("reason")) for p in procs if "Turbo" in (p.get("name") or "")]
    print(os.path.basename(path)[12:29], "largest", (b.get("largestProcess") or "")[:18],
          "proc-thrashing", r.get("proc-thrashing", 0), "vm-pageshortage", r.get("vm-pageshortage", 0),
          "app GB/reason", app)
