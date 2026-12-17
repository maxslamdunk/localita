#!/usr/bin/env python3
"""Scores the phone's teacher-forced runs against the reference (predictions.md).

Usage: score.py <teacher.json> <phone-sparse.log> <phone-dense.log> <ref-sparse.json> <ref-dense.json>
Phone logs carry `tf p=<p> top1=<id> nll=<nats>` and `sel p=<p> layer=<k> <blocks>`;
the reference files carry `rows` [{p, top1, nll}] and `selected` {p: {layer: [blocks]}}.
"""
import json
import re
import sys

teacher_path, phone_s, phone_d, ref_s, ref_d = sys.argv[1:6]
teacher = json.load(open(teacher_path))
ids, (dense_region, sparse_region) = teacher["ids"], teacher["regions"]
n, answer_start = len(ids), teacher["answer_start"]


def phone(path):
    rows, sel = {}, {}
    for line in open(path):
        if m := re.search(r"tf p=(\d+) top1=(\d+) nll=([0-9.eE+-]+|nan|inf)", line):
            rows[int(m[1])] = (int(m[2]), float(m[3]))
        elif m := re.search(r"sel p=(\d+) layer=(\d+) ([0-9,]+)", line):
            sel.setdefault(int(m[1]), {})[int(m[2])] = set(map(int, m[3].split(",")))
    return rows, sel


def ref(path):
    d = json.load(open(path))
    rows = {r["p"]: (r["top1"], r["nll"]) for r in d["rows"]}
    sel = {int(p): {int(k): set(v) for k, v in layers.items()} for p, layers in d["selected"].items()}
    return rows, sel


(ps, ps_sel), (pd, _), (rs, rs_sel), (rd, _) = phone(phone_s), phone(phone_d), ref(ref_s), ref(ref_d)
dense_pos = list(range(*dense_region))
sparse_pos = list(range(*sparse_region))
copy_pos = [p for p in sparse_pos if p >= answer_start]


def agree(a, b, pos):
    return 100 * sum(a[p][0] == b[p][0] for p in pos) / len(pos)


def mean_nll(a, pos):
    return sum(a[p][1] for p in pos) / len(pos)


def copied(a, pos):
    return 100 * sum(a[p][0] == ids[p + 1] for p in pos) / len(pos)


for name, rows in (("phone-sparse", ps), ("phone-dense", pd), ("ref-sparse", rs), ("ref-dense", rd)):
    missing = [p for p in dense_pos + sparse_pos if p not in rows]
    assert not missing, f"{name}: {len(missing)} positions missing, first {missing[:3]}"

print(f"tokens {n}; dense region {dense_region}, sparse region {sparse_region}; "
      f"copied solution: {len(copy_pos)} predictions from p={answer_start}")

# 1. Selected blocks.
overlaps = []
for p in sorted(rs_sel):
    for k in sorted(rs_sel[p]):
        a, b = ps_sel.get(p, {}).get(k), rs_sel[p][k]
        if a is None:
            print(f"  sel p={p} layer={k}: missing on the phone")
            continue
        assert len(a) == 512 and len(b) == 512, (p, k, len(a), len(b))
        overlaps.append((len(a & b) / 512, p, k))
vals = [o for o, _, _ in overlaps]
worst = min(overlaps)
print(f"1. overlap: mean {sum(vals) / len(vals):.4f} over {len(vals)} layer-positions, "
      f"min {worst[0]:.4f} (p={worst[1]} layer={worst[2]})")
for p in sorted(rs_sel):
    row = [o for o, q, _ in overlaps if q == p]
    c = (p + 1) // 4
    print(f"   p={p} C={c} random≈{512 / c:.3f}: " + " ".join(f"{o:.3f}" for o in row))

# 2. Top-1 agreement.
base = agree(ps, rs, dense_pos)
print(f"2. top-1 agreement, dense region: phone-sparse vs ref-sparse {base:.2f}%, "
      f"phone-dense vs ref-dense {agree(pd, rd, dense_pos):.2f}%")
print(f"   sparse region: phone-sparse vs ref-sparse {agree(ps, rs, sparse_pos):.2f}%, "
      f"phone-dense vs ref-sparse {agree(pd, rs, sparse_pos):.2f}%, "
      f"phone-dense vs ref-dense {agree(pd, rd, sparse_pos):.2f}%, "
      f"ref-sparse vs ref-dense {agree(rs, rd, sparse_pos):.2f}%, "
      f"phone-sparse vs phone-dense {agree(ps, pd, sparse_pos):.2f}%")

# 3. Mean NLL of the text.
for region, pos in (("dense", dense_pos), ("sparse", sparse_pos)):
    print(f"3. mean NLL, {region} region: " + ", ".join(
        f"{name} {mean_nll(rows, pos):.4f}" for name, rows in
        (("phone-sparse", ps), ("phone-dense", pd), ("ref-sparse", rs), ("ref-dense", rd))))
d_dense = abs(mean_nll(ps, dense_pos) - mean_nll(rs, dense_pos))
d_sparse = abs(mean_nll(ps, sparse_pos) - mean_nll(rs, sparse_pos))
print(f"   |phone-sparse − ref-sparse|: dense region {d_dense:.4f}, sparse region {d_sparse:.4f} "
      f"(bound {d_dense + 0.03:.4f})")

# 4. The copied solution.
print("4. copied solution top-1 = text: " + ", ".join(
    f"{name} {copied(rows, copy_pos):.1f}%" for name, rows in
    (("phone-sparse", ps), ("phone-dense", pd), ("ref-sparse", rs), ("ref-dense", rd))))

# 5. Phone arms identical in the dense region.
same = all(ps[p] == pd[p] for p in dense_pos)
print(f"5. phone arms identical over the dense region (top-1 and NLL as logged): {same}")
