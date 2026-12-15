"""One arm of Qwen4's skip-accuracy benchmark: MMLU-Pro and GSM8K through
lm-eval's HF backend, with every reply generated under the simulated app
cache (`skipsim.py`). Gemma's (`…-11-11-skip-accuracy/jobs/eval.py`) with
Qwen4's shapes: 40 layers, 256 experts, two early reads per layer, thinking
off as in the app.

Usage: eval.py <label> <model dir> <guess .bin> <out dir> <threshold> <slots> <batch size>

threshold 0 is skipping off; the cache is still simulated, for its counters.
The environment variables MMLU_LIMIT and GSM8K_LIMIT shrink the runs for a
smoke test.

Writes <out dir>/<label>-<run>.json (scores, configs, wall time),
<label>-<run>-samples.jsonl (every question, as lm-eval logs it, plus
"cache": that reply's simulated counters) and <label>-<run>-cache.json
(the counters summed over the run).
"""
import hashlib
import json
import os
import sys
import time

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

from skipsim import (STAT_KEYS, CacheSim, compact_cache, install, load_guess, load_model,
                     merge_caches)

label, path, guess_path, out_dir = sys.argv[1:5]
threshold, slots, batch = float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
RUNS = [
    # (run name, tasks, per-task limit, generation overrides), as in the QAT study
    ("mmlu_pro", ["mmlu_pro"], int(os.environ.get("MMLU_LIMIT", 143)), "temperature=0"),
    ("gsm8k", ["gsm8k_cot_llama"], int(os.environ["GSM8K_LIMIT"]) if "GSM8K_LIMIT" in os.environ
     else None, "temperature=0,max_gen_toks=1024"),
]
if os.environ.get("ONLY"):  # rerun one part of an arm, e.g. ONLY=gsm8k after a timeout
    RUNS = [r for r in RUNS if r[0] in os.environ["ONLY"].split(",")]


PREFILL_ROWS = int(os.environ.get("PREFILL_ROWS", 8))


def key(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def expected_lengths():
    """Reply lengths, in tokens, by (task, doc_id): Gemma's skipping-off arm
    of the 2026-11-11 study on the same questions (EXPECTED_TSV: its
    per-question.tsv). Only the batch order uses them, the same for every arm."""
    out = {}
    path = os.environ.get("EXPECTED_TSV")
    if path:
        rows = [line.rstrip("\n").split("\t") for line in open(path)]
        col = rows[0].index("off:new_tokens")
        for r in rows[1:]:
            out[(r[0], int(r[1]))] = int(r[col])
    return out


class SimLM(HFLM):
    """HFLM whose generate runs under a fresh CacheSim per batch: one row per
    question, each from an empty cache."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state = install(self.model)
        self.guess = load_guess(guess_path).to(self.device)
        self.records = {}
        self.generated_tokens = 0
        self.expected = expected_lengths()
        self.by_context = {}
        self.sorting = False

    def tok_encode(self, string, *args, **kwargs):
        # generate_until sorts its requests longest first by len(tok_encode(
        # context)), and batches them in that order. A batch runs until its
        # longest reply ends, so order by an expected reply length instead
        # (Gemma's, the only one known before the run): the same order, so the
        # same batches, for every arm.
        if self.sorting and string in self.by_context:
            return [0] * self.by_context[string]
        return super().tok_encode(string, *args, **kwargs)

    def generate_until(self, requests, disable_tqdm=False):
        self.by_context = {}
        for r in requests:
            n = self.expected.get((r.task_name, r.doc_id))
            if n is not None:
                self.by_context[r.args[0]] = n
        print(f"[{label}] {len(requests)} requests, {len(self.by_context)} with an expected length",
              flush=True)
        self.sorting = True
        try:
            return super().generate_until(requests, disable_tqdm)
        finally:
            self.sorting = False

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        """Prefill in groups of PREFILL_ROWS rows (the whole batch at once does
        not fit), take each row's first token greedily, then let HF's generate
        continue from the merged cache. As on the phone, the prompt is
        prefill and every forward after it is decode."""
        mask = generation_kwargs["attention_mask"]
        B, T0 = context.shape
        pos = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
        sims, caches, firsts = [], [], []
        with torch.no_grad():
            for i in range(0, B, PREFILL_ROWS):
                rows = slice(i, i + PREFILL_ROWS)
                sim = CacheSim(context[rows].shape[0], 40, 256, slots, threshold, self.device,
                               guess=self.guess, reads=2)
                self.state.sim, self.state.token_valid = sim, mask[rows].bool()
                try:
                    out = self.model(input_ids=context[rows], attention_mask=mask[rows],
                                     position_ids=pos[rows], use_cache=True, logits_to_keep=1)
                finally:
                    self.state.sim, self.state.token_valid = None, None
                firsts.append(out.logits[:, -1].argmax(-1))
                caches.append(compact_cache(out.past_key_values))
                sims.append(sim)
                del out
        sim = CacheSim.cat(sims)
        sim.snapshots = []
        self.peak_prefill = max(getattr(self, "peak_prefill", 0), torch.cuda.max_memory_allocated())
        first = torch.cat(firsts)[:, None]
        generation_kwargs["attention_mask"] = torch.cat([mask, torch.ones_like(first)], 1)
        self.state.sim = sim
        try:
            out = super()._model_generate(torch.cat([context, first], 1), max_length, stop,
                                          past_key_values=merge_caches(caches),
                                          **generation_kwargs)
        finally:
            self.state.sim = None
        pad = self.tokenizer.pad_token_id
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        for i in range(B):  # a reply that ends at its first token
            if first[i, 0].item() in eos:
                out[i, T0 + 1:] = pad
        gen = out[:, T0:].tolist()
        snaps = torch.stack(sim.snapshots).cpu() if sim.snapshots else None  # [F, B, K]
        prefill = sim.stats["prefill_reads"].cpu()
        for i in range(B):
            n = gen[i].index(pad) if pad in gen[i] else len(gen[i])
            self.generated_tokens += n
            row = {k: 0.0 for k in STAT_KEYS}
            if n >= 2 and snaps is not None:
                row = dict(zip(STAT_KEYS, snaps[n - 2, i].tolist()))
            row["prefill_reads"] = prefill[i].item()
            row["new_tokens"] = n
            row["prompt_tokens"] = int(mask[i].sum())
            self.records[key(context[i][mask[i].bool()].tolist())] = row
        return out


def all_tensors(obj, seen=None, path="cache"):
    """Every tensor reachable from a cache object, at any depth."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from all_tensors(v, seen, f"{path}[{k!r}]")
    elif isinstance(obj, (list, tuple)):
        for k, v in enumerate(obj):
            yield from all_tensors(v, seen, f"{path}[{k}]")
    elif hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        for k, v in vars(obj).items():
            yield from all_tensors(v, seen, f"{path}.{k}")


def self_check(lm):
    """Skipping off.

    1. Prefill in one group: the sim's generate must give plain HF generate's
       tokens, row for row (the same batch of 4 throughout).
    2. The cache merge, on logits: prefill rows 0-1 and 2-3 apart and merge,
       or prefill rows 0-3 at once, then one decode step from each. The merged
       cache must hold every state at batch 4, and the decode step's logits
       must differ from the one-group run by no more than the prefill's own
       logits differ between a batch of 2 and a batch of 4 (bf16 GEMMs are not
       batch-invariant). A lost or misordered state differs by far more.
    3. Reported only: the sim in groups of 2 against plain generate."""
    global threshold, PREFILL_ROWS
    msgs = ["What is 17 times 23? Answer briefly.", "Name three rivers in Europe.",
            "Explain in one paragraph why the sky is blue, for a child of ten, without "
            "using the word light more than once.", "Write a haiku about rain."]
    ctx = [lm.apply_chat_template([{"role": "user", "content": m}]) for m in msgs]
    ids, mask = lm.tok_batch_encode(ctx)
    ids, mask = ids.to(lm.device), mask.to(lm.device)
    B, T0 = ids.shape
    n = T0 + 48
    pos = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)

    def sim(group):
        global threshold, PREFILL_ROWS
        saved = threshold, PREFILL_ROWS
        threshold, PREFILL_ROWS = 0.0, group
        try:
            return lm._model_generate(ids, n, [], attention_mask=mask, do_sample=False)
        finally:
            threshold, PREFILL_ROWS = saved

    def compare(name, x, y):
        bad = 0
        for i in range(B):
            u, v = x[i, T0:].tolist(), y[i, T0:].tolist()
            same = next((j for j in range(min(len(u), len(v))) if u[j] != v[j]), None)
            bad += same is not None
            print(f"self-check {name} row {i}: "
                  f"{'identical' if same is None else f'differs at token {same}'}: "
                  f"{lm.tok_decode(u)[:60]!r}", flush=True)
        print(f"self-check {name}: {B - bad} of {B} identical", flush=True)
        return bad

    plain = lm.model.generate(input_ids=ids, attention_mask=mask, max_length=n,
                              do_sample=False, pad_token_id=lm.tokenizer.pad_token_id)
    ok = compare("one group vs plain", sim(8), plain) == 0

    def prefill(rows):
        with torch.no_grad():
            out = lm.model(input_ids=ids[rows], attention_mask=mask[rows], position_ids=pos[rows],
                           use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float(), out.past_key_values

    def step(cache, token):
        m = torch.cat([mask, torch.ones_like(token)], 1)
        with torch.no_grad():
            out = lm.model(input_ids=token, attention_mask=m, position_ids=pos[:, -1:] + 1,
                           past_key_values=cache, use_cache=True)
        return out.logits[:, -1].float()

    l4, c4 = prefill(slice(0, 4))
    la, ca = prefill(slice(0, 2))
    lb, cb = prefill(slice(2, 4))
    merged = merge_caches([ca, cb])
    small = [(p, tuple(t.shape)) for p, t in all_tensors(merged) if t.dim() > 1 and t.shape[0] != B]
    print(f"self-check merge: tensors not at batch {B}: {small[:6]}", flush=True)
    ok &= not small
    token = l4.argmax(-1, keepdim=True)
    d_prefill = (torch.cat([la, lb]) - l4).abs().amax(-1)
    d_step = (step(merged, token) - step(c4, token)).abs().amax(-1)
    limit = 2 * d_prefill.clamp(min=0.25)
    print(f"self-check merge: max |logit diff| per row, prefill 2 vs 4 "
          f"{[round(x, 3) for x in d_prefill.tolist()]}, decode step merged vs one group "
          f"{[round(x, 3) for x in d_step.tolist()]}", flush=True)
    ok &= bool((d_step <= limit).all())
    del c4, ca, cb, merged
    compare("groups of 2 vs plain (reported only)", sim(2), plain)
    assert ok, "self-check failed"


t0 = time.time()
# The model is loaded here (skipsim.load_model: one GPU, the n-gram tables in
# CPU memory) and handed to lm-eval as an instance.
from transformers import AutoTokenizer  # noqa: E402
lm = SimLM(pretrained=load_model(path), tokenizer=AutoTokenizer.from_pretrained(path),
           batch_size=batch, max_length=16384, enable_thinking=False)
print(f"[{label}] load {time.time() - t0:.0f} s; threshold {threshold}, {slots} slots, "
      f"batch {batch}; {type(lm.model).__name__}", flush=True)

if os.environ.get("SELF_CHECK") == "1":
    self_check(lm)

for run, tasks, limit, gen_kwargs in RUNS:
    t1 = time.time()
    tokens0 = lm.generated_tokens
    r = simple_evaluate(model=lm, tasks=tasks, limit=limit, apply_chat_template=True,
                        fewshot_as_multiturn=True, gen_kwargs=gen_kwargs,
                        log_samples=True, random_seed=1234, numpy_random_seed=1234,
                        torch_random_seed=1234, fewshot_random_seed=1234)
    seconds = time.time() - t1
    samples = r.pop("samples", {})
    r["wall_seconds"] = seconds
    r["sim"] = {"threshold": threshold, "slots": slots, "batch": batch}
    json.dump(r, open(f"{out_dir}/{label}-{run}.json", "w"), indent=1, default=str)
    totals = {k: 0.0 for k in STAT_KEYS + ("new_tokens", "prompt_tokens")}
    missing = 0
    with open(f"{out_dir}/{label}-{run}-samples.jsonl", "w") as f:
        for task, rows in samples.items():
            for row in rows:
                ctx = row["arguments"][0][0]
                ids, m = lm.tok_batch_encode([ctx])
                rec = lm.records.get(key(ids[0][m[0].bool()].tolist()))
                if rec is None:
                    missing += 1
                elif row.get("filter") == rows[0].get("filter"):
                    for k in totals:
                        totals[k] += rec[k]
                f.write(json.dumps({"task": task, **row, "cache": rec}, default=str,
                                   ensure_ascii=False) + "\n")
    fwd = max(totals["layer_steps"] / 40, 1)
    summary = dict(totals, missing_records=missing,
                   hit_rate=100 * totals["hits"] / max(totals["req"], 1),
                   foreground_per_tok=(totals["req"] - totals["hits"] - totals["early_used"]) / fwd,
                   early_used_per_tok=totals["early_used"] / fwd,
                   dropped_per_layer=totals["dropped"] / max(totals["layer_steps"], 1),
                   dropped_mass_per_layer=totals["dropped_mass"] / max(totals["layer_steps"], 1),
                   generated_tokens=lm.generated_tokens - tokens0,
                   tokens_per_second=(lm.generated_tokens - tokens0) / seconds)
    json.dump(summary, open(f"{out_dir}/{label}-{run}-cache.json", "w"), indent=1)
    for task, metrics in sorted(r["results"].items()):
        shown = {k: round(v, 4) for k, v in metrics.items()
                 if isinstance(v, float) and "stderr" not in k}
        print(f"[{label}] {run} {task}: {shown}", flush=True)
    print(f"[{label}] {run} took {seconds:.0f} s, {summary['generated_tokens']} tokens "
          f"({summary['tokens_per_second']:.1f}/s); hit {summary['hit_rate']:.1f}%, foreground "
          f"{summary['foreground_per_tok']:.2f}/tok, dropped/layer "
          f"{summary['dropped_per_layer']:.3f}; records missing {missing}; peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
