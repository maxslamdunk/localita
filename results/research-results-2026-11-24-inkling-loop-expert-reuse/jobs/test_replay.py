"""Checks replay.py against the skip study's ReferenceSim and on traces whose
answers are known. Run: python3 test_replay.py (needs skipsim.py on the path)."""
import json

import numpy as np

import replay
from skipsim import ReferenceSim

rng = np.random.default_rng(7)


def random_trace(A, T, n_prompt, app_layer, local=0.0, same_passes=False):
    ids = np.zeros((A, T, 8), dtype=np.uint8)
    for a in range(A):
        for t in range(T):
            if t and rng.random() < local:
                prev = ids[a, t - 1].tolist()
                keep = prev[:6]
                rest = [e for e in rng.permutation(128) if e not in keep][:2]
                ids[a, t] = keep + rest
            else:
                ids[a, t] = rng.choice(128, 8, replace=False)
    if same_passes:
        first = {}
        for a, l in enumerate(app_layer):
            if l in first:
                ids[a] = ids[first[l]]
            else:
                first[l] = a
    w = rng.random((A, T, 8)).astype(np.float16)
    return dict(ids=ids, w=w, app_layer=np.array(app_layer, dtype=np.int16),
                meta=dict(n_prompt=n_prompt))


INKLING = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))


def test_matches_reference_sim():
    """No loops, one cache per layer: replay must equal ReferenceSim with
    skipping off and no early read, counter for counter."""
    A, T, P = 30, 120, 40
    tr = random_trace(A, T, P, list(range(A)), local=0.6)
    got = replay.replay(tr, list(range(A)), [24] * A, [replay.GEMMA_SLOT] * A)
    ref = ReferenceSim(A, 128, 24, 0.0)
    for a in range(A):
        ref.prefill_layer(a, tr["ids"][a, :P].tolist())
    for t in range(P, T):
        for a in range(A):
            ref.decode_layer(a, tr["ids"][a, t].tolist(), [1.0] * 8, [1.0] * 128)
    assert got["prefill_reads"] == ref.stats["prefill_reads"], (got["prefill_reads"], ref.stats)
    assert got["req"] == ref.stats["req"] and got["hits"] == ref.stats["hits"], (got, ref.stats)


def test_identical_passes_hit():
    tr = random_trace(48, 60, 20, INKLING, same_passes=True)
    r = replay.reuse(tr)
    for l in range(6, 18):
        assert r["layers"][l]["r2"] == 1.0 and r["layers"][l]["r3"] == 1.0
    shared = [INKLING[a] for a in range(48)]
    got = replay.replay(tr, shared, [24] * 24, replay.layer_bytes("inkling", 24))
    # passes 2 and 3 never miss: per decode token, misses come from at most
    # 24 first applications
    assert all(got["per_app_miss"][a] == 0 for a in range(18, 42)), got["per_app_miss"]


def test_random_reuse_is_chance():
    tr = random_trace(48, 400, 10, INKLING)
    r = replay.reuse(tr)
    r2 = np.mean([r["layers"][l]["r2"] for l in range(6, 18)])
    r3 = np.mean([r["layers"][l]["r3"] for l in range(6, 18)])
    assert abs(r2 - 8 / 128) < 0.01, r2
    assert abs(r3 - (1 - (1 - 8 / 128) * (1 - 8 / 120))) < 0.03, r3  # ~ |S1 u S2| / 128


def test_allocate_spends_budget_on_steepest():
    curves = [{s: 100 for s in range(16, 40)}, {s: max(0, 400 - 20 * (s - 16)) for s in range(16, 40)}]
    alloc = replay.allocate(curves, [10, 10], budget=10 * (16 + 16 + 5))
    assert alloc == [16, 21], alloc


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print(json.dumps({"tests": "passed"}))
