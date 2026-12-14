"""Fit Qwen4's next-layer guess and write it in the router's own BF16 format.

Usage:
  fit_qwen4_guess.py --dump <dir> --model <unsloth MLX dir> --out <file.bin>
                     [--tokens 300000] [--test-frac 0.1] [--lam 1]

The method is Gemma's fitted guess (results/benchmark-results-2026-10-03-ios-fitted-guess/),
unchanged: per target layer L+1, a ridge correction B so that x_L (W_{L+1} + B)^T
predicts x_{L+1} W_{L+1}^T, layer L+1's own router logits. x_L is layer L's router
input, W_{L+1} layer L+1's router (`mlp.gate.weight`, BF16 [256][2048], the
phone's own weights).

Training data: router inputs of every layer from llama-imatrix with the
activation-dump patch, teacher-forced over a text corpus on a Q8_0 build of the
model. `L<L>.gate_in.bf16` is [tokens][2048] in token order. Before fitting, each
layer pair's token alignment is checked: the plain guess (W_{L+1} over x_L) finds
L+1's experts far more often when the rows line up than when they do not, and
a pair whose rows are shifted (the dump job was cut off by its time limit, so
the files' lengths differ) is read at the shift that lines them up.

The last --test-frac of the tokens are held out and scored: how often the guess's
top 1 and top 2 are among L+1's true top 8, plain against fitted.

Output, little-endian:
  64-byte header: 8-byte magic "TFQ4G1\\0\\0", then UInt32 numLayers, numExperts,
  hidden, firstTargetLayer, targetLayerCount, zero padding.
  Then per target layer 1..numLayers-1: BF16 [numExperts][hidden], row-major,
  the layout `qwen4_router_logits_bf16` reads.
"""
import argparse, hashlib, json, os, struct, sys, time
import numpy as np
import torch
from safetensors import safe_open

LAYERS, EXPERTS, HIDDEN, TOPK = 40, 256, 2048, 8
MAGIC = b"TFQ4G1\0\0"
BASE = 1024  # first row read; leaves room for an offset either way


def routers(model_dir):
    index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for L in range(LAYERS):
        name = f"model.layers.{L}.mlp.gate.weight"
        with safe_open(os.path.join(model_dir, index[name]), "pt") as f:
            w = f.get_tensor(name)
        assert tuple(w.shape) == (EXPERTS, HIDDEN) and w.dtype == torch.bfloat16, (name, w.shape, w.dtype)
        out[L] = w.float()
    return out


def gate_in(dump, L, n, offset=0):
    raw = np.memmap(os.path.join(dump, f"L{L}.gate_in.bf16"), dtype=np.uint16, mode="r")
    raw = raw.reshape(-1, HIDDEN)[offset:offset + n]
    return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32))


def hits(logits, true_top8, k):
    """Mean share of the top-k guesses that are among the true top 8."""
    guess = logits.topk(k, dim=1).indices
    return (guess.unsqueeze(2) == true_top8.unsqueeze(1)).any(2).float().mean().item()


def replay(true8, slots):
    """One layer's LFU cache over the test tokens, as the runtime plans it
    (`shouldEvictSlot`: lowest use count, ties to least recently used; counts
    never age here). Returns, per token, the cache before the plan and the misses."""
    n = true8.shape[0]
    before = np.zeros((n, EXPERTS), dtype=bool)
    misses = np.zeros((n, EXPERTS), dtype=bool)
    count = np.zeros(EXPERTS, dtype=np.int64)
    last = np.zeros(EXPERTS, dtype=np.int64)
    cached = set()
    for t in range(n):
        chosen = [int(e) for e in true8[t]]
        before[t, list(cached)] = True
        m = [e for e in chosen if e not in cached]
        count[chosen] += 1
        last[chosen] = t + 1
        for e in m:
            if len(cached) >= slots:
                victim = min((c for c in cached if c not in chosen), key=lambda c: (count[c], last[c]))
                cached.remove(victim)
            cached.add(e)
        misses[t, m] = True
    return before, misses


def precision(scores, before, misses, budget):
    """The early read's precision: of the `budget` best-scoring experts the
    cache does not hold, the share that turn out to be misses."""
    s = np.where(before, -np.inf, scores.numpy())
    pick = np.argsort(-s, axis=1)[:, :budget]
    return np.take_along_axis(misses, pick, axis=1).sum() / pick.size


def bf16_bits(x):
    u = x.contiguous().view(torch.int32).numpy().view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=300_000)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--lam", type=float, nargs="+", default=[1.0])
    ap.add_argument("--slots", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=512, help="test tokens replayed but not scored")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)

    counts = {L: os.path.getsize(os.path.join(args.dump, f"L{L}.gate_in.bf16")) // (2 * HIDDEN)
              for L in range(LAYERS)}
    print("tokens per layer:", sorted(set(counts.values())))
    n = min(args.tokens, min(counts.values()) - 2 * BASE)
    n_test = int(n * args.test_frac)
    n_train = n - n_test
    print(f"using {n} tokens: train {n_train}, test {n_test}")

    W = routers(args.model)
    out_layers = []
    totals = {"plain1": 0.0, "plain2": 0.0, "hit": 0.0,
              "plainP1": 0.0, "plainP2": 0.0, "fitP1": 0.0, "fitP2": 0.0}
    totals.update({f"fit1@{l:g}": 0.0 for l in args.lam})
    totals.update({f"fit2@{l:g}": 0.0 for l in args.lam})
    chosen_lam = args.lam[0]

    for L in range(LAYERS - 1):
        t0 = time.time()
        Wn = W[L + 1]
        # Alignment: the plain guess on a 4,096-token sample at a few offsets.
        probe = {}
        xs = gate_in(args.dump, L, 4096, 600)
        for off in (-512, -510, -2, -1, 0, 1, 2, 510, 512):
            xn = gate_in(args.dump, L + 1, 4096, 600 + off)
            probe[off] = hits(xs @ Wn.T, (xn @ Wn.T).topk(TOPK, 1).indices, 1)
        best = max(probe, key=probe.get)
        # Neighbouring tokens route alike, so a one-row shift still scores well;
        # a shift is taken only when it clearly beats the rest.
        if best != 0 and probe[best] < 1.5 * sorted(probe.values())[-2]:
            print(f"L{L}->L{L+1}: no clear alignment: {probe}")
            sys.exit(1)
        if best != 0:
            print(f"L{L}->L{L+1}: rows offset by {best}, read that way: {probe}")

        X = gate_in(args.dump, L, n, BASE)
        Y = gate_in(args.dump, L + 1, n, BASE + best) @ Wn.T    # L+1's router logits
        Xtr, Xte = X[:n_train], X[n_train:]
        Ytr, Yte = Y[:n_train], Y[n_train:]
        true8 = Yte.topk(TOPK, 1).indices

        plain = Xte @ Wn.T
        p1, p2 = hits(plain, true8, 1), hits(plain, true8, 2)
        totals["plain1"] += p1; totals["plain2"] += p2

        xtx = Xtr.T @ Xtr
        rhs = Xtr.T @ (Ytr - Xtr @ Wn.T)
        line = f"L{L}->L{L+1}: align {probe[best]:.3f} at {best} (next best {sorted(probe.values())[-2]:.3f}); plain top1 {p1:.3f} top2 {p2:.3f}"
        fits = {}
        for lam in args.lam:
            B = torch.linalg.solve(xtx + lam * torch.eye(HIDDEN), rhs).T   # [256][2048]
            G = Wn + B
            f = Xte @ G.T
            f1, f2 = hits(f, true8, 1), hits(f, true8, 2)
            totals[f"fit1@{lam:g}"] += f1; totals[f"fit2@{lam:g}"] += f2
            fits[lam] = G
            line += f"; fit@{lam:g} top1 {f1:.3f} top2 {f2:.3f}"
        # The stored matrix, rounded to BF16, scored as the phone would run it.
        G = fits[chosen_lam]
        Gq = torch.from_numpy((bf16_bits(G).astype(np.uint32) << 16).view(np.float32))
        q = Xte @ Gq.T
        line += f"; bf16 top1 {hits(q, true8, 1):.3f}"
        # Precision as the phone counts it, at --slots replayed slots.
        before, misses = replay(true8.numpy(), args.slots)
        w = args.warmup
        hit = 1 - misses[w:].sum() / (TOPK * (n_test - w))
        pp = [precision(plain[w:], before[w:], misses[w:], b) for b in (1, 2)]
        fp = [precision(q[w:], before[w:], misses[w:], b) for b in (1, 2)]
        totals["hit"] += hit
        totals["plainP1"] += pp[0]; totals["plainP2"] += pp[1]
        totals["fitP1"] += fp[0]; totals["fitP2"] += fp[1]
        line += (f"; at {args.slots} slots hit {hit:.3f}, precision 1 read {pp[0]:.3f} -> {fp[0]:.3f},"
                 f" 2 reads {pp[1]:.3f} -> {fp[1]:.3f} ({time.time() - t0:.0f}s)")
        print(line, flush=True)
        out_layers.append(bf16_bits(G))

    k = LAYERS - 1
    print("mean over target layers: " + ", ".join(f"{name} {v / k:.3f}" for name, v in totals.items()))

    header = MAGIC + struct.pack("<5I", LAYERS, EXPERTS, HIDDEN, 1, LAYERS - 1)
    header += b"\0" * (64 - len(header))
    with open(args.out, "wb") as fh:
        fh.write(header)
        for m in out_layers:
            fh.write(m.astype("<u2").tobytes())
    digest = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"wrote {args.out}: {os.path.getsize(args.out)} bytes, lambda {chosen_lam:g}, sha256 {digest}")


if __name__ == "__main__":
    main()
