"""Scores the traces: cross-pass reuse, and the cache variants in
predictions.md, against Gemma's phone values and Gemma's own simulated traces.

usage: score.py TRACES_DIR OUT_JSON [PROCS]
TRACES_DIR holds inkling-protocol/, inkling-effort0/, inkling-wide/,
gemma-protocol/, gemma-wide/ (each a set of trace.py .npz files).
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import replay as R

# AGENTS.md, "Where the time goes on the phone": iPhone 17, 24 slots, early
# read off, skipping off. Decode bytes/token (MiB) and hit rate.
PHONE = {"short": (160.71, 0.791), "medium": (187.08, 0.757), "long": (204.59, 0.734)}
SLOT_RANGE = range(16, 65)


def load_dir(d):
    return {p.stem: R.load(p) for p in sorted(Path(d).glob("*.npz"))}


def curve_job(args):
    layer, traces, app_layer, nbytes = args
    return layer, R.per_layer_misses(traces, app_layer, layer, SLOT_RANGE, nbytes)


def curves(traces, procs):
    tr = list(traces.values())
    app_layer = [int(x) for x in tr[0]["app_layer"]]
    nb = R.layer_bytes("inkling", 24)
    with Pool(procs) as pool:
        got = dict(pool.map(curve_job, [(l, tr, app_layer, nb[l]) for l in range(24)]))
    return [got[l] for l in range(24)]


def variants(app_layer, alloc_c, alloc_c32):
    nb = R.layer_bytes("inkling", 24)
    shared = list(app_layer)
    b24 = R.GEMMA_24_BUDGET // sum(nb)
    b32 = R.GEMMA_32_BUDGET // sum(nb)
    b4 = R.GEMMA_24_BUDGET // (24 * R.INKLING_NVFP4)
    per_app_bytes = [nb[l] for l in app_layer]
    e_slots = R.GEMMA_24_BUDGET // sum(per_app_bytes)
    return {
        "A-24": (shared, [24] * 24, nb, True),
        f"B-{b24}": (shared, [b24] * 24, nb, True),
        f"B4-{b4}": (shared, [b4] * 24, [R.INKLING_NVFP4] * 24, True),
        "C": (shared, alloc_c, nb, True),
        f"D-B-{b32}": (shared, [b32] * 24, nb, True),
        "D-C": (shared, alloc_c32, nb, True),
        f"E-{e_slots}": (list(range(len(app_layer))), [e_slots] * len(app_layer), per_app_bytes, False),
    }


def run_variants(traces, app_layer, alloc_c, alloc_c32):
    out = {}
    for vname, (cache_of, slots, nbytes, avoid) in variants(app_layer, alloc_c, alloc_c32).items():
        out[vname] = {}
        for name, tr in traces.items():
            r = R.replay(tr, cache_of, slots, nbytes, avoid_prev_tile=avoid)
            r.pop("per_app_miss")
            out[vname][name] = r
    return out


def gemma_runs(traces, slots):
    out = {}
    for name, tr in traces.items():
        r = R.replay(tr, list(range(30)), [slots] * 30, [R.GEMMA_SLOT] * 30)
        r.pop("per_app_miss")
        out[name] = r
    return out


def reuse_summary(traces):
    per = {n: R.reuse(t) for n, t in traces.items()}
    layers = range(6, 18)
    summ = {}
    for key in ("r2", "r3", "r2w", "r3w"):
        summ[key] = {"mean": float(np.mean([per[n]["layers"][l][key] for n in per for l in layers])),
                     "by_layer": {l: float(np.mean([per[n]["layers"][l][key] for n in per])) for l in layers},
                     "by_prompt": {n: float(np.mean([per[n]["layers"][l][key] for l in layers])) for n in per}}
    adj = np.array([per[n]["adjacent"] for n in per])
    summ["adjacent_by_application"] = adj.mean(0).tolist()
    return summ, per


def main(traces_dir, out_json, procs="16"):
    T = Path(traces_dir)
    ink = {k: load_dir(T / f"inkling-{k}") for k in ("protocol", "effort0", "wide")}
    gem = {k: load_dir(T / f"gemma-{k}") for k in ("protocol", "wide") if (T / f"gemma-{k}").is_dir()}
    app_layer = [int(x) for x in next(iter(ink["protocol"].values()))["app_layer"]]
    nb = R.layer_bytes("inkling", 24)
    # Allocation fitted on the wide set, scored on the protocol prompts; and
    # the reverse, as an in-sample reference.
    cw = curves(ink["wide"], int(procs))
    cp = curves({k: v for k, v in ink["protocol"].items() if k != "p-short-repeat"}, int(procs))
    alloc = {"wide": R.allocate(cw, nb, R.GEMMA_24_BUDGET), "protocol": R.allocate(cp, nb, R.GEMMA_24_BUDGET),
             "wide32": R.allocate(cw, nb, R.GEMMA_32_BUDGET), "protocol32": R.allocate(cp, nb, R.GEMMA_32_BUDGET)}
    res = {"alloc": alloc, "curves_wide": [{int(k): v for k, v in c.items()} for c in cw],
           "reuse": {}, "inkling": {}, "gemma": {}}
    for k, tr in ink.items():
        res["reuse"][k] = reuse_summary(tr)[0]
        a, a32 = (alloc["wide"], alloc["wide32"]) if k != "wide" else (alloc["protocol"], alloc["protocol32"])
        res["inkling"][k] = run_variants(tr, app_layer, a, a32)
    for k, tr in gem.items():
        res["gemma"][k] = {"24": gemma_runs(tr, 24), "32": gemma_runs(tr, 32)}
    # Determinism control
    p = ink["protocol"]
    res["repeat_identical"] = bool(p["p-short"]["meta"]["trace_sha256"] == p["p-short-repeat"]["meta"]["trace_sha256"]
                                   and p["p-short"]["meta"]["text_sha256"] == p["p-short-repeat"]["meta"]["text_sha256"])
    res["meta"] = {k: {n: t["meta"] for n, t in tr.items()} for k, tr in {**{f"inkling-{a}": b for a, b in ink.items()},
                                                                       **{f"gemma-{a}": b for a, b in gem.items()}}.items()}
    json.dump(res, open(out_json, "w"), indent=1, default=float)
    # Headline, prediction 4: variant C against the phone, protocol prompts.
    for case in ("short", "medium", "long"):
        c = res["inkling"]["protocol"]["C"][f"p-{case}"]
        line = (f"{case}: C {c['miss_mib_per_token']:.1f} MiB/tok hit {c['hit_rate']:.3f} | "
                f"x phone {c['miss_mib_per_token'] / PHONE[case][0]:.2f} (phone hit {PHONE[case][1]:.3f})")
        if "protocol" in res["gemma"]:
            g = res["gemma"]["protocol"]["24"][f"p-{case}"]
            line += f" | gemma sim {g['miss_mib_per_token']:.1f} hit {g['hit_rate']:.3f}"
        print(line, flush=True)
    print("r2", res["reuse"]["protocol"]["r2"]["mean"], "r3", res["reuse"]["protocol"]["r3"]["mean"],
          "repeat identical", res["repeat_identical"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
