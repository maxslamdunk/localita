#!/usr/bin/env python3
"""Write the GGUF IQ codebooks into qwen4_moe_iq.metal, between the generated-table markers,
from GGUFIQTables.swift (the CPU reference's tables, so both sides read the same data).
    python3 Scripts/generate_qwen4_iq_metal_tables.py   [--check]
"""
import re, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
swift = (root / "Sources/TurboFieldfareValidation/Support/Reference/MoE/GGUFIQTables.swift").read_text()
metal_path = root / "Sources/TurboFieldfare/Metal/MoE/qwen4_moe_iq.metal"
tables = {}
for name, body in re.findall(r"public static let (\w+): \[UInt(?:64|32)\] = \[(.*?)\]", swift, re.S):
    tables[name] = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", body)]
spec = [("iq2xxsGrid", "qwen4_iq_grid_iq2xxs", 64), ("iq2xsGrid", "qwen4_iq_grid_iq2xs", 64),
        ("iq2sGrid", "qwen4_iq_grid_iq2s", 64), ("iq3xxsGrid", "qwen4_iq_grid_iq3xxs", 32),
        ("iq3sGrid", "qwen4_iq_grid_iq3s", 32), ("iq1sGrid", "qwen4_iq_grid_iq1s", 64)]
out = []
for src, dst, bits in spec:
    v = tables[src]
    if bits == 64:
        items = [f"uint2(0x{x & 0xFFFFFFFF:08x}u,0x{x >> 32:08x}u)" for x in v]
        decl = f"constant uint2 {dst}[{len(v)}] = {{"
    else:
        items = [f"0x{x:08x}u" for x in v]
        decl = f"constant uint {dst}[{len(v)}] = {{"
    rows = [", ".join(items[i:i + 4]) for i in range(0, len(items), 4)]
    out.append(decl + "\n    " + ",\n    ".join(rows) + "\n};")
gen = "\n".join(out)
begin, end = "// ---- generated tables begin ----\n", "// ---- generated tables end ----\n"
text = metal_path.read_text()
i, j = text.index(begin) + len(begin), text.index(end)
new = text[:i] + gen + "\n" + text[j:]
if "--check" in sys.argv:
    sys.exit(0 if new == text else "qwen4_moe_iq.metal tables are stale: run Scripts/generate_qwen4_iq_metal_tables.py")
metal_path.write_text(new)
print(f"wrote {sum(len(tables[s]) for s, _, _ in spec)} entries into {metal_path.relative_to(root)}")
