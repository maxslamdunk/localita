"""The app's expert cache, early read and `miss:<t>` expert skipping, simulated
per sequence on the GPU, for HF transformers' Qwen4-35B-A3B
(`Qwen4MoeForCausalLM`). Adapted from Gemma's
(`results/validation-results-2026-11-11-skip-accuracy/jobs/skipsim.py`): the
same Swift code runs both models' caches (`PreadExpertStreamer`), early reads
(`NextLayerExpertPrefetcher`) and skipping (`ExpertSkipPolicy`). What differs
for Qwen4 (`Qwen4ForwardRunner`): 40 layers of 256 experts, 25 slots, **two**
early reads per layer, the guess file `TFQ4G1` (BF16, applied to the layer's
router input as it is), and a per-expert scale of 1.

What it reproduces, from the Swift runtime at the commit named in
`predictions.md`:

- **The cache** (`PreadExpertStreamer.makeExpertCachePlan`): per layer, `slots`
  slots. A plan takes the requested experts; hits reserve their slots, misses
  go to the unreserved slots in eviction order (empty first, then lowest use
  count, then oldest last use, then lower slot index). Every plan first
  multiplies all use counts by 0.97, then adds 1 to each requested expert.
  Counts start at 0 for each question (`contextDidReset`), and the slots start
  empty (a fresh load, as in the phone benchmark).
- **Prefill** (layer at a time, `PrefillMoEGrouping`): per layer, the distinct
  experts the prompt's tokens route to, in ID order (the installed files keep
  experts in ID order), planned in tiles of 8, each tile avoiding the slots of
  the tile before it. No skipping in prefill.
- **The early read** (`NextLayerExpertPrefetcher`), decode only: at layer L,
  the fitted guess scores layer L+1's experts from L's router input (the
  input of `mlp.gate`), and the `reads` best-scoring experts L+1's cache does
  not hold become L+1's pending early reads (ties to the lower ID). They do
  not change what the cache holds; an early read L+1 then misses is "used".
- **Skipping** (`ExpertSkipPolicy.decide`, kind `miss`): with p the softmax
  over the top-8 logits, a rank-2-or-later expert with p < t that is neither
  resident nor a pending early read is dropped. Its place goes to the most
  used resident expert outside the top 8 (count, then lower ID), at weight 0;
  with no such expert left it is not dropped. The kept weights are divided by
  their sum, then multiplied by the router's per-expert scale. The stand-ins
  are planned like any expert, so they count as hits and gain use count.

`ReferenceSim` is a line-by-line scalar port, for tests. `CacheSim` is the
batched version the evaluation runs; `test_skipsim.py` checks the two agree.
"""
from __future__ import annotations

import struct

import numpy as np
import torch

DECAY = 0.97
TOP_K = 8
TILE = 8


# ---------------------------------------------------------------- guess file

def load_guess(path, num_layers=40, num_experts=256, hidden=2048):
    """The fitted next-layer guess (`Qwen4NextLayerGuess`, TFQ4G1), as an
    fp32 tensor [num_layers, E, D]; row 0 is unused (layer 0 has no guess)."""
    raw = open(path, "rb").read()
    assert raw[:8] == b"TFQ4G1\0\0", "not a TFQ4G1 file"
    nl, ne, d, first, count = struct.unpack_from("<5I", raw, 8)
    assert (nl, ne, d, first, count) == (num_layers, num_experts, hidden, 1, num_layers - 1), \
        (nl, ne, d, first, count)
    matrix = ne * d * 2
    assert len(raw) == 64 + count * matrix, len(raw)
    out = torch.zeros((nl, ne, d), dtype=torch.float32)
    for t in range(first, first + count):
        u = np.frombuffer(raw, dtype="<u2", count=ne * d, offset=64 + (t - first) * matrix)
        out[t] = torch.from_numpy((u.astype(np.uint32) << 16).view(np.float32).reshape(ne, d).copy())
    return out


# ------------------------------------------------------- scalar reference

class ReferenceLayer:
    """One layer's `PreadExpertStreamer` cache, LFU with count aging."""

    def __init__(self, slots, num_experts):
        self.slot_expert = [-1] * slots
        self.slot_last = [0] * slots
        self.count = [0.0] * num_experts
        self.clock = 0

    def resident(self):
        return {e for e in self.slot_expert if e >= 0}

    def resident_by_use(self):
        return sorted(self.resident(), key=lambda e: (-self.count[e], e))

    def _evict_key(self, s):
        e = self.slot_expert[s]
        # Empty first; then count, then last use; Swift's sort is stable, so
        # ties keep slot order.
        return (0 if e < 0 else 1, 0.0 if e < 0 else self.count[e],
                0 if e < 0 else self.slot_last[s], s)

    def plan(self, experts, avoid=()):
        """Returns (hit flags, assigned slots)."""
        clock = self.clock + 1
        assigned = [-1] * len(experts)
        reserved = [False] * len(self.slot_expert)
        for i, e in enumerate(experts):
            for s in range(len(self.slot_expert)):
                if not reserved[s] and self.slot_expert[s] == e:
                    assigned[i] = s
                    reserved[s] = True
                    break
        for s in avoid:
            reserved[s] = True
        misses = [i for i in range(len(experts)) if assigned[i] == -1]
        evictable = sorted((s for s in range(len(self.slot_expert)) if not reserved[s]),
                           key=self._evict_key)
        assert len(misses) <= len(evictable)
        self.clock = clock
        self.count = [c * DECAY for c in self.count]
        for e in experts:
            self.count[e] += 1
        for s in assigned:
            if s >= 0:
                self.slot_last[s] = clock
        hits = [a >= 0 for a in assigned]
        for off, i in enumerate(misses):
            s = evictable[off]
            assigned[i] = s
            self.slot_expert[s] = experts[i]
            self.slot_last[s] = clock
        return hits, assigned


def reference_decide(threshold, experts, p, scale, resident, by_use, pending):
    """`ExpertSkipPolicy.decide` for kind `miss` (single step, renormalized).
    p: softmax over the top-8 logits, in rank order. Returns
    (experts, weights, dropped, dropped_mass)."""
    k = len(experts)
    drop = [False] * k
    for i in range(1, k):
        drop[i] = p[i] < threshold and experts[i] not in resident and experts[i] not in pending
    out = list(experts)
    weights = [p[i] * scale[experts[i]] for i in range(k)]
    if not any(drop):
        return out, weights, 0, 0.0
    used = set(experts)
    fillers = [e for e in by_use if e not in used]
    dropped, mass = 0, 0.0
    for i in range(k):
        if not drop[i]:
            continue
        if not fillers:
            drop[i] = False
            continue
        out[i] = fillers.pop(0)
        dropped += 1
        mass += p[i]
    kept = sum(p[i] for i in range(k) if not drop[i])
    weights = [0.0 if drop[i] else p[i] / kept * scale[experts[i]] for i in range(k)]
    return out, weights, dropped, mass


class ReferenceSim:
    """One sequence, all layers: the scalar model the batched one must match."""

    def __init__(self, num_layers, num_experts, slots, threshold, reads=2):
        self.layers = [ReferenceLayer(slots, num_experts) for _ in range(num_layers)]
        self.pending = [[] for _ in range(num_layers)]
        self.threshold = threshold
        self.reads = reads
        self.stats = dict(prefill_reads=0, req=0, hits=0, early_issued=0, early_used=0,
                          dropped=0, dropped_mass=0.0, layer_steps=0)

    def prefill_layer(self, layer, token_experts):
        distinct = sorted({e for row in token_experts for e in row})
        prev = ()
        for t in range(0, len(distinct), TILE):
            hits, assigned = self.layers[layer].plan(distinct[t:t + TILE], avoid=prev)
            self.stats["prefill_reads"] += sum(1 for h in hits if not h)
            prev = tuple(assigned)

    def decode_layer(self, layer, experts, p, scale, guess_scores=None):
        """experts, p: this layer's top 8. guess_scores: layer+1's guess (or None
        on the last layer). Returns (experts, weights)."""
        cache = self.layers[layer]
        pending = set(self.pending[layer])
        out, w, dropped, mass = reference_decide(self.threshold, experts, p, scale,
                                                 cache.resident(), cache.resident_by_use(),
                                                 pending)
        hits, _ = cache.plan(out)
        s = self.stats
        s["req"] += len(out)
        s["hits"] += sum(hits)
        s["early_used"] += sum(1 for e, h in zip(out, hits) if not h and e in pending)
        s["dropped"] += dropped
        s["dropped_mass"] += mass
        s["layer_steps"] += 1
        self.pending[layer] = []
        if guess_scores is not None:
            # `NextLayerExpertPrefetcher.choose`, line by line.
            nxt = self.layers[layer + 1].resident()
            best = []
            for e in range(len(guess_scores)):
                if e in nxt:
                    continue
                pos = next((i for i, b in enumerate(best) if guess_scores[e] > guess_scores[b]),
                           len(best))
                if pos < self.reads:
                    best.insert(pos, e)
                    if len(best) > self.reads:
                        best.pop()
            self.pending[layer + 1] = best
            s["early_issued"] += len(best)
        return out, w


# ---------------------------------------------------------- batched version

STAT_KEYS = ("prefill_reads", "req", "hits", "early_issued", "early_used", "dropped",
             "dropped_mass", "layer_steps")


class CacheSim:
    """B sequences at once. Rows are independent; `alive` masks rows whose
    generation has ended (their state may change, their stats do not)."""

    def __init__(self, batch, num_layers, num_experts, slots, threshold, device,
                 guess=None, reads=2):
        self.B, self.NL, self.E, self.S = batch, num_layers, num_experts, slots
        self.threshold = float(threshold)
        self.device = device
        self.guess = guess  # [NL, E, D] fp32 on device, or None (no early read)
        self.slot_expert = torch.full((batch, num_layers, slots), -1, dtype=torch.long, device=device)
        self.slot_last = torch.zeros((batch, num_layers, slots), dtype=torch.long, device=device)
        self.count = torch.zeros((batch, num_layers, num_experts), dtype=torch.float64, device=device)
        self.reads = reads
        self.pending = torch.full((batch, num_layers, reads), -1, dtype=torch.long, device=device)
        self.clock = 0
        self.alive = torch.ones(batch, dtype=torch.bool, device=device)
        self.stats = {k: torch.zeros(batch, dtype=torch.float64, device=device) for k in STAT_KEYS}
        self.slot_index = torch.arange(slots, device=device)
        self.expert_index = torch.arange(num_experts, device=device)
        # When a list: after each decode forward, the running totals [B, len(STAT_KEYS)].
        self.snapshots = None

    @classmethod
    def cat(cls, sims):
        """One sim from several, rows in order (for prefill run in row groups)."""
        out = sims[0]
        for name in ("slot_expert", "slot_last", "count", "pending", "alive"):
            setattr(out, name, torch.cat([getattr(s, name) for s in sims], 0))
        out.stats = {k: torch.cat([s.stats[k] for s in sims], 0) for k in STAT_KEYS}
        out.clock = max(s.clock for s in sims)
        out.B = sum(s.B for s in sims)
        return out

    def select(self, rows):
        """Keep only `rows` (a LongTensor of row indices), in that order."""
        for name in ("slot_expert", "slot_last", "count", "pending", "alive"):
            setattr(self, name, getattr(self, name).index_select(0, rows))
        self.stats = {k: v.index_select(0, rows) for k, v in self.stats.items()}
        self.B = len(rows)

    def _resident(self, layer):
        """[B, E] bool: experts the layer's cache holds."""
        se = self.slot_expert[:, layer]
        res = torch.zeros((self.B, self.E + 1), dtype=torch.bool, device=self.device)
        res.scatter_(1, torch.where(se < 0, self.E, se), True)
        return res[:, :self.E]

    def _plan(self, layer, experts, valid, active, avoid=None):
        """experts [B, K] (distinct per row where valid), valid [B, K] bool,
        active [B] bool, avoid [B, S] bool or None. Returns (hit [B, K],
        assigned slot [B, K])."""
        B, S = self.B, self.S
        se = self.slot_expert[:, layer]          # [B, S]
        last = self.slot_last[:, layer]
        cnt = self.count[:, layer]                # [B, E]
        clock = self.clock + 1
        valid = valid & active[:, None]

        match = (se[:, :, None] == experts[:, None, :]) & valid[:, None, :] & (se[:, :, None] >= 0)
        hit = match.any(1)                                           # [B, K]
        hit_slot = torch.where(hit, match.float().argmax(1), -1)     # [B, K]
        reserved = match.any(2)                                      # [B, S]
        if avoid is not None:
            reserved = reserved | avoid

        # Eviction order: unreserved first, empty first, count, last use, slot.
        empty = se < 0
        slot_count = torch.where(empty, 0.0, cnt.gather(1, se.clamp(min=0)))
        order = self.slot_index.expand(B, S).clone()
        for key in (torch.where(empty, 0, last), slot_count, (~empty).long(), reserved.long()):
            k = key.gather(1, order)
            _, idx = torch.sort(k, dim=1, stable=True)
            order = order.gather(1, idx)

        miss = valid & ~hit
        rank = miss.long().cumsum(1) - 1
        target = order.gather(1, rank.clamp(min=0))                  # [B, K]
        assigned = torch.where(hit, hit_slot, torch.where(miss, target, -1))

        # Updates, for active rows only.
        a3 = active[:, None]
        new_cnt = torch.where(a3, cnt * DECAY, cnt)
        add = torch.zeros((B, self.E + 1), dtype=new_cnt.dtype, device=self.device)
        add.scatter_add_(1, torch.where(valid, experts, self.E), valid.to(new_cnt.dtype))
        self.count[:, layer] = new_cnt + add[:, :self.E]

        upd = torch.zeros((B, S + 1), dtype=torch.bool, device=self.device)
        upd.scatter_(1, torch.where(assigned >= 0, assigned, S), True)
        upd = upd[:, :S]
        self.slot_last[:, layer] = torch.where(upd, clock, last)
        new_se = se.clone()
        src = torch.where(miss, assigned, S)
        tmp = torch.cat([new_se, torch.zeros((B, 1), dtype=new_se.dtype, device=self.device)], 1)
        tmp.scatter_(1, src, torch.where(miss, experts, 0))
        self.slot_expert[:, layer] = tmp[:, :S]
        self.clock = clock
        return hit & valid, assigned

    def prefill_layer(self, layer, token_experts, token_valid):
        """token_experts [B, T, 8], token_valid [B, T] bool (False for padding)."""
        B = self.B
        used = torch.zeros((B, self.E + 1), dtype=torch.bool, device=self.device)
        flat = torch.where(token_valid[:, :, None], token_experts, self.E).reshape(B, -1)
        used.scatter_(1, flat, True)
        used = used[:, :self.E]
        n = used.sum(1)
        key = torch.where(used, self.expert_index, self.E + self.expert_index)
        distinct = torch.sort(key, dim=1).values                    # used experts first, ascending
        prev = None
        for t in range(0, int(n.max()), TILE):
            ex = distinct[:, t:t + TILE]
            valid = (t + torch.arange(ex.shape[1], device=self.device))[None, :] < n[:, None]
            ex = torch.where(valid, ex, 0)
            active = n > t
            hit, assigned = self._plan(layer, ex, valid, active, avoid=prev)
            self.stats["prefill_reads"] += torch.where(self.alive, (valid & ~hit).sum(1), 0).double()
            prev = torch.zeros((B, self.S + 1), dtype=torch.bool, device=self.device)
            prev.scatter_(1, torch.where(assigned >= 0, assigned, self.S), True)
            prev = prev[:, :self.S] & active[:, None]

    def decode_layer(self, layer, experts, p, scale, router_input=None):
        """experts [B, 8] rank order, p [B, 8] softmax over the top-8 logits,
        scale [E] per-expert scale, router_input [B, D] = the gate's input,
        for the guess. Returns (experts, weights)."""
        B = self.B
        alive = self.alive
        res = self._resident(layer)
        pend = self.pending[:, layer]                                # [B, R], -1 for none
        is_pend = (experts[:, :, None] == pend[:, None, :]).any(2)
        fg = ~res.gather(1, experts) & ~is_pend
        drop = (p < self.threshold) & fg
        drop[:, 0] = False

        # Stand-ins: resident, outside the top 8, most used first, then lower ID.
        in_top = torch.zeros((B, self.E), dtype=torch.bool, device=self.device)
        in_top.scatter_(1, experts, True)
        cand = res & ~in_top
        neg = torch.where(cand, -self.count[:, layer], float("inf"))
        _, by_use = torch.sort(neg, dim=1, stable=True)              # ids ascending within ties
        n_fill = cand.sum(1)
        j = drop.long().cumsum(1) - 1
        drop = drop & (j < n_fill[:, None])
        filler = by_use.gather(1, j.clamp(min=0))
        out = torch.where(drop, filler, experts)

        kept = torch.where(drop, 0.0, p).sum(1, keepdim=True)
        w = torch.where(drop, 0.0, p / kept) * scale[experts].to(p.dtype)

        hit, _ = self._plan(layer, out, torch.ones_like(drop), torch.ones_like(alive))
        miss = ~hit
        early_used = (miss & (out[:, :, None] == pend[:, None, :]).any(2)).sum(1)
        st = self.stats
        a = alive.double()
        st["req"] += a * out.shape[1]
        st["hits"] += a * hit.sum(1)
        st["early_used"] += a * early_used
        st["dropped"] += a * drop.sum(1)
        st["dropped_mass"] += a * torch.where(drop, p, 0.0).sum(1).double()
        st["layer_steps"] += a
        self.pending[:, layer] = -1
        # Rows where anything was dropped; the others keep the router's own weights.
        self.last_changed = drop.any(1)

        if self.guess is not None and router_input is not None and layer + 1 < self.NL:
            scores = router_input.float() @ self.guess[layer + 1].T  # [B, E]
            scores = torch.where(self._resident(layer + 1), float("-inf"), scores)
            # Best first, ties to the lower ID (a stable sort keeps ID order).
            order = torch.sort(scores, dim=1, descending=True, stable=True).indices
            self.pending[:, layer + 1] = order[:, :self.reads]
            st["early_issued"] += a * self.reads
        if layer == self.NL - 1 and self.snapshots is not None:
            self.snapshots.append(torch.stack([st[k] for k in STAT_KEYS], 1).clone())
        return out, w

    def row_stats(self):
        return {k: v.cpu().tolist() for k, v in self.stats.items()}


# ------------------------------------------------------------- HF wiring

class SimRouter(torch.nn.Module):
    """Wraps one layer's Qwen4 router (`mlp.gate`), which returns (router
    logits, top-8 weights, top-8 indices). Outside a sim (`state.sim` None) it
    is the router unchanged."""

    def __init__(self, router, layer, state):
        super().__init__()
        self.router = router
        self.layer = layer
        self.state = state

    def forward(self, hidden_states):
        logits, weights, index = self.router(hidden_states)
        sim = self.state.sim
        if sim is None:
            return logits, weights, index
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        B = sim.B
        T = x.shape[0] // B
        assert T * B == x.shape[0], "rows do not match the sim's batch"
        if T > 1:  # a prompt: prefill
            valid = self.state.token_valid
            if valid is None or valid.shape[1] != T:
                valid = torch.ones((B, T), dtype=torch.bool, device=index.device)
            sim.prefill_layer(self.layer, index.view(B, T, -1), valid)
            return logits, weights, index
        # The phone's weights are the softmax over the top 8 logits, which is
        # HF's top-8 weights renormalized (`norm_topk_prob`).
        p = weights.float()
        p = p / p.sum(1, keepdim=True)
        router_input = x if sim.guess is not None else None
        out, w = sim.decode_layer(self.layer, index, p, self.state.ones(sim.E, index.device),
                                  router_input)
        # Where nothing was dropped, keep HF's weights bit for bit: recomputing
        # them can move the last bit, enough to flip a greedy near-tie.
        w = torch.where(sim.last_changed[:, None], w.to(weights.dtype), weights)
        return logits, w, out


class SimState:
    """`sim`: the CacheSim in use, or None. `token_valid`: [B, T] bool for the
    next prompt (False on left padding), or None for all valid."""

    def __init__(self):
        self.sim = None
        self.token_valid = None
        self._ones = None

    def ones(self, n, device):
        if self._ones is None or self._ones.shape[0] != n or self._ones.device != device:
            self._ones = torch.ones(n, device=device)
        return self._ones


class ChunkedExperts(torch.nn.Module):
    """Runs a layer's experts over at most `chunk` tokens at a time. Each
    token's expert output depends on that token alone, so this changes memory,
    not results; a whole batch's prefill otherwise needs tens of GB at once."""

    def __init__(self, experts, chunk=8192):
        super().__init__()
        self.experts = experts
        self.chunk = chunk

    def forward(self, hidden_states, top_k_index, top_k_weights):
        n = hidden_states.shape[0]
        if n <= self.chunk:
            return self.experts(hidden_states, top_k_index, top_k_weights)
        return torch.cat([self.experts(hidden_states[i:i + self.chunk], top_k_index[i:i + self.chunk],
                                       top_k_weights[i:i + self.chunk])
                          for i in range(0, n, self.chunk)])


def chunk_sdpa_by_rows(rows=8):
    """Makes HF's "sdpa" attention run a multi-token query (a prompt) over at
    most `rows` sequences at a time. Rows attend only to themselves, so the
    output is the same; the memory for 64 long prompts at once is not."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def forward(module, query, key, value, attention_mask, **kwargs):
        B = query.shape[0]
        if query.shape[2] == 1 or B <= rows:
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        outs = []
        for i in range(0, B, rows):
            mask = attention_mask
            if mask is not None and mask.shape[0] == B:
                mask = mask[i:i + rows]
            out, _ = sdpa_attention_forward(module, query[i:i + rows], key[i:i + rows],
                                            value[i:i + rows], mask, **kwargs)
            outs.append(out)
        return torch.cat(outs, 0), None

    AttentionInterface.register("sdpa", forward)


def _cache_tensors(obj):
    """(holder, name, tensor) for every batch-first tensor a cache layer keeps:
    K/V on the full-attention layers, conv and recurrent states on the
    linear-attention ones. Qwen4's hybrid cache may keep them as attributes
    or as per-layer lists."""
    layers = getattr(obj, "layers", None)
    if layers is not None:
        for layer in layers:
            for name, v in vars(layer).items():
                if torch.is_tensor(v) and v.dim() > 0:
                    yield layer, name, None, v
                elif isinstance(v, (dict, list)):
                    # Linear-attention layers keep conv and recurrent states
                    # per state index: {0: tensor}.
                    for k, t in (v.items() if isinstance(v, dict) else enumerate(v)):
                        if torch.is_tensor(t) and t.dim() > 0:
                            yield v, name, k, t
        return
    for name, v in vars(obj).items():
        if isinstance(v, list):
            for i, t in enumerate(v):
                if torch.is_tensor(t) and t.dim() > 0:
                    yield v, name, i, t


def compact_cache(cache):
    """A sliding or rolling layer may keep a view of the whole prompt's
    tensors, which keeps all of it allocated. Copy views out."""
    for holder, name, i, t in list(_cache_tensors(cache)):
        if t.untyped_storage().nbytes() > t.numel() * t.element_size():
            if i is None:
                setattr(holder, name, t.clone())
            else:
                holder[i] = t.clone()
    return cache


def merge_caches(caches):
    """One HF cache from several of equal length, rows in order, a tensor at a
    time so that only one is ever held twice. The self-check in `eval.py`
    compares the result with plain HF generate."""
    if len(caches) == 1:
        return caches[0]
    base = caches[0]
    lists = [list(_cache_tensors(c)) for c in caches]
    assert all(len(l) == len(lists[0]) for l in lists), "caches differ in shape"
    for j, (holder, name, i, _) in enumerate(lists[0]):
        merged = torch.cat([l[j][3] for l in lists], 0)
        for l in lists[1:]:
            h, n, k, _ = l[j]
            if k is None:
                setattr(h, n, None)
            else:
                h[k] = None
        if i is None:
            setattr(holder, name, merged)
        else:
            holder[i] = merged
    return base


def install(model):
    """Wraps every decoder layer's router, and its experts in token chunks,
    and chunks prompt attention by rows; returns the shared state."""
    chunk_sdpa_by_rows()
    state = SimState()
    layers = None
    for name, module in model.named_modules():
        if name.endswith("language_model.layers") or name.endswith("model.layers"):
            layers = module
            break
    assert layers is not None, "decoder layers not found"
    for i, layer in enumerate(layers):
        layer.mlp.gate = SimRouter(layer.mlp.gate, i, state)
        layer.mlp.experts = ChunkedExperts(layer.mlp.experts)
    return state


def load_model(model_dir):
    """The model on one GPU, except the n-gram embedding tables (42.7 GB in
    BF16), which stay in CPU memory.

    device_map "auto" offloaded whole decoder layers to the CPU. With an
    explicit map (everything on GPU 0, the tables on "cpu") the loader puts
    each parameter on its own device, but accelerate's dispatch afterwards
    tried to move the tables to the GPU and ran out of memory. So the map is
    explicit and the dispatch is skipped: no hooks. The model's forward looks
    rows up on the table's device and moves only those rows."""
    import json
    import os
    import re

    import transformers.modeling_utils as modeling_utils
    from transformers import AutoModelForCausalLM

    index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    tables = sorted({m.group(1) for k in index
                     if (m := re.fullmatch(r"(.*ngram_embedding)\.shard_\d+\.weight", k))})
    assert tables, "no n-gram table in the checkpoint"
    device_map = {"": 0, **{t: "cpu" for t in tables}}
    dispatch = modeling_utils.accelerate_dispatch
    modeling_utils.accelerate_dispatch = lambda *args, **kwargs: None
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                     device_map=device_map)
    finally:
        modeling_utils.accelerate_dispatch = dispatch
    model.eval()
    devices = {}
    for name, p in model.named_parameters():
        devices.setdefault(str(p.device), []).append(name)
    cpu = devices.pop("cpu", [])
    assert set(devices) == {"cuda:0"}, f"devices other than GPU 0 and the CPU: {list(devices)}"
    assert cpu and all("ngram_embedding" in n for n in cpu), f"on the CPU: {cpu[:5]}"
    torch.set_num_threads(max(torch.get_num_threads(), 8))
    # cuDNN attention builds a plan for every new shape: about 1.2 s per decode
    # step at batch 56, since each step has a new context length. Without it
    # a step takes 110 ms (185 ms with the sim). Measured in profile_step.py.
    torch.backends.cuda.enable_cudnn_sdp(False)
    print(f"model: on the CPU {cpu}; GPU memory "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    return model
