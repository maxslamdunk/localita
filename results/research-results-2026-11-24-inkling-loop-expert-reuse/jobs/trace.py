"""Records every layer application's top-8 routed experts for greedy
generations, with HF transformers, one sequence at a time.

usage: trace.py KIND MODEL_DIR PROMPTS_JSON OUT_DIR [MAX_NEW]

KIND is `inkling` (Inkling 2 Mini, routers at `mlp.gate`, 24 stored layers run
as 48) or `gemma` (Gemma 4 26B-A4B, routers at `router`, 30 layers).
PROMPTS_JSON is a list of {"name", "messages", optional "effort"}; `effort`
is Inkling's chat-template `reasoning_effort` (the template's default is 0.9).

Each prompt writes OUT_DIR/<name>.npz:
  ids  uint8 [A, T, 8]  expert IDs, by router weight, highest first
  w    fp16  [A, T, 8]  the router's weights for them
  app_layer int16 [A]   stored layer of each application, in execution order
  meta  json: n_prompt, n_new, prompt and text SHA-256, model, effort
and OUT_DIR/<name>.txt with the decoded reply. T = n_prompt + decode steps;
the last generated token is never fed back, so decode steps = n_new - 1.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


class Recorder:
    def __init__(self):
        self.calls = []          # (layer, ids [N, 8], w [N, 8]) in execution order
        self.on = False

    def hook(self, layer, index_pos, weight_pos):
        def fn(module, args, out):
            if not self.on:
                return
            idx = out[index_pos].detach()
            w = out[weight_pos].detach().float()
            if w.shape != idx.shape:  # Gemma's `probs` is over all experts
                w = w.gather(1, idx)
            order = torch.argsort(w, dim=1, descending=True, stable=True)
            self.calls.append((layer, idx.gather(1, order).to(torch.uint8).cpu(),
                               w.gather(1, order).to(torch.float16).cpu()))
        return fn


def install(model, kind, rec):
    n = 0
    for name, module in model.named_modules():
        if kind == "inkling" and type(module).__name__ == "Inkling2LoopTopKRouter":
            layer = int(name.split(".layers.")[1].split(".")[0])
            module.register_forward_hook(rec.hook(layer, 2, 1))
            n += 1
        elif kind == "gemma" and name.endswith(".router") and ".layers." in name \
                and "vision" not in name and "audio" not in name:
            layer = int(name.split(".layers.")[1].split(".")[0])
            module.register_forward_hook(rec.hook(layer, 2, 1))
            n += 1
    assert n in (24, 30), f"found {n} routers"
    return n


def assemble(calls, n_prompt):
    """Groups calls into forwards (a new forward starts when the layer index
    goes back to 0) and stacks them into [A, T, 8]."""
    forwards, cur = [], []
    for c in calls:
        if c[0] == 0 and cur and any(x[0] != 0 for x in cur):
            forwards.append(cur)
            cur = []
        cur.append(c)
    if cur:
        forwards.append(cur)
    app_layer = [c[0] for c in forwards[0]]
    for f in forwards:
        assert [c[0] for c in f] == app_layer, "application order changed between forwards"
    assert forwards[0][0][1].shape[0] == n_prompt, (forwards[0][0][1].shape, n_prompt)
    ids = np.stack([np.concatenate([f[a][1].numpy() for f in forwards]) for a in range(len(app_layer))])
    w = np.stack([np.concatenate([f[a][2].numpy() for f in forwards]) for a in range(len(app_layer))])
    return ids, w, np.array(app_layer, dtype=np.int16)


def main(kind, model_dir, prompts_json, out_dir, max_new="1024"):
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    t0 = time.time()
    # Hub kernels off: the plain torch path, and no downloads on the GPU node.
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda",
                                                        use_kernels=False)
    model.eval()
    print(f"loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    rec = Recorder()
    install(model, kind, rec)
    for p in json.load(open(prompts_json)):
        kw = {}
        if kind == "inkling" and p.get("effort") is not None:
            kw["reasoning_effort"] = p["effort"]
        text = tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True, **kw)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        n_prompt = enc.input_ids.shape[1]
        rec.calls, rec.on = [], True
        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=int(max_new), do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        rec.on = False
        dt = time.time() - t0
        new = gen[0, n_prompt:].tolist()
        reply = tok.decode(new, skip_special_tokens=False)
        ids, w, app_layer = assemble(rec.calls, n_prompt)
        assert ids.shape[1] == n_prompt + len(new) - 1, (ids.shape, n_prompt, len(new))
        meta = dict(name=p["name"], kind=kind, model=model_dir, effort=p.get("effort"),
                    n_prompt=n_prompt, n_new=len(new),
                    prompt_sha256=hashlib.sha256(json.dumps(p["messages"]).encode()).hexdigest(),
                    text_sha256=hashlib.sha256(reply.encode()).hexdigest(),
                    trace_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), seconds=dt)
        np.savez_compressed(out / f"{p['name']}.npz", ids=ids, w=w, app_layer=app_layer,
                            meta=np.array(json.dumps(meta)))
        (out / f"{p['name']}.txt").write_text(reply)
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
