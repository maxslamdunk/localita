#!/usr/bin/env python3
"""The sparse-attention check's reference side: one long text teacher-forced
through transformers' Qwen4 (`Qwen4MoeForCausalLM`, whose full-attention
layers run the QSA indexer), sparse as the model defines it and dense as a
control.

The text: GSM8K test problems with their solutions, "Problem i: ...\\n
Solution: ...", until it passes TARGET tokens, then the first problem again
with its solution. That last solution can be copied from the start of the
text, about 4,500 tokens back, so it needs attention far past the 2,051
tokens that dense attention covers exactly.

Writes to <out>:
- `teacher.json`: `{"ids", "regions", "select"}`, the phone harness's input
  (`--qwen4-teacher`);
- `ref-sparse.json`, `ref-dense.json`: per scored position `p` the top-1
  prediction and the NLL of token `p + 1`, and (sparse) the blocks each full
  layer's indexer selected for the query at each `select` position.

Usage: long_reference.py <model dir> <out dir>
The model loader is `skipsim.load_model` from
`results/validation-results-2026-12-14-qwen4-skip-accuracy/jobs/`.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from skipsim import load_model

TARGET = 4_600
DENSE_REGION = (1_500, 2_000)   # dense on both sides: the phone-vs-HF baseline
SPARSE_STEPS = 600              # the last 600 predictions

model_dir, out_dir = sys.argv[1:3]
os.makedirs(out_dir, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model_dir)

problems = load_dataset("openai/gsm8k", "main", split="test")
text, i = "", 0
while len(tok(text)["input_ids"]) < TARGET:
    p = problems[i]
    text += f"Problem {i + 1}: {p['question']}\nSolution: {p['answer']}\n\n"
    i += 1
first = problems[0]
repeat_start = len(tok(text)["input_ids"])
text += f"Problem 1 again: {first['question']}\nSolution: {first['answer']}\n"
ids = tok(text)["input_ids"]
n = len(ids)
answer_start = len(tok(text[: text.rindex("Solution: ")])["input_ids"])
regions = [list(DENSE_REGION), [n - 1 - SPARSE_STEPS, n - 1]]
select = sorted({n - 1 - SPARSE_STEPS, repeat_start, answer_start, n - 2})
print(f"{i} problems, {n} tokens; repeat at {repeat_start}, its solution at {answer_start}; "
      f"regions {regions}; select {select}", flush=True)
json.dump({"ids": ids, "regions": regions, "select": select,
           "repeat_start": repeat_start, "answer_start": answer_start},
          open(os.path.join(out_dir, "teacher.json"), "w"))

t0 = time.time()
model = load_model(model_dir)
print(f"load {time.time() - t0:.0f} s", flush=True)
layers = model.model.layers
full = [k for k, layer in enumerate(layers) if hasattr(getattr(layer, "self_attn", None), "indexer")]
print(f"full-attention layers {full}", flush=True)

selected = {}


def hook(k):
    def record(_module, _args, out):
        # out: [1, T, budget + 3] KV indices, -1 for none; the first `budget`
        # are the selected blocks' tokens, the rest the tail.
        budget = layers[k].self_attn.indexer.token_budget
        for p in select:
            row = out[0, p, :min(budget, out.shape[-1] - 3)].tolist()
            selected.setdefault(str(p), {})[str(k)] = sorted({t // 4 for t in row if t >= 0})
    return record


positions = list(range(*regions[0])) + list(range(*regions[1]))
x = torch.tensor([ids], device="cuda")
for arm in ("sparse", "dense"):
    for k in full:
        # Dense: a budget over every block (the indexer pads its output to
        # the budget, so not an unbounded one).
        layers[k].self_attn.indexer.token_budget = 2048 if arm == "sparse" else (n // 4 + 1) * 4
    handles = [layers[k].self_attn.indexer.register_forward_hook(hook(k)) for k in full] if arm == "sparse" else []
    t0 = time.time()
    with torch.no_grad():
        out = model.model(input_ids=x, use_cache=False)
        hidden = out.last_hidden_state[0]
        rows = []
        for start in range(0, len(positions), 128):
            ps = positions[start:start + 128]
            logits = model.lm_head(hidden[ps]).float()
            if getattr(model.config, "final_logit_softcapping", None):
                c = model.config.final_logit_softcapping
                logits = torch.tanh(logits / c) * c
            lp = F.log_softmax(logits, dim=-1)
            nxt = torch.tensor([ids[p + 1] for p in ps], device=lp.device)
            nll = -lp.gather(1, nxt[:, None])[:, 0]
            top1 = logits.argmax(-1)
            rows += [{"p": p, "top1": int(t), "nll": float(v)} for p, t, v in zip(ps, top1, nll)]
    for h in handles:
        h.remove()
    print(f"{arm}: forward {time.time() - t0:.0f} s; mean nll dense region "
          f"{sum(r['nll'] for r in rows[:500]) / 500:.4f}, sparse region "
          f"{sum(r['nll'] for r in rows[500:]) / (len(rows) - 500):.4f}", flush=True)
    json.dump({"arm": arm, "rows": rows, "selected": selected if arm == "sparse" else {}},
              open(os.path.join(out_dir, f"ref-{arm}.json"), "w"))
