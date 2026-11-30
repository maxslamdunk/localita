"""Fidelity gate: the first N GSM8K test questions, greedy, through the same
HF BF16 path the traces use. Passing is >= 80% (SGLang's cookbook reports
88.5% at 3 passes with its own harness, so the bar is loose on purpose).

usage: gate.py MODEL_DIR OUT_JSON [N] [BATCH] [EFFORT] [MAX_NEW]

Questions come from gsm8k-test-100.json beside this script: the first 100
rows of openai/gsm8k main/test (revision 740312a), exported from its parquet
because the container has no `datasets`.
"""
from __future__ import annotations

import json
import re
import sys
import time

import torch

PROMPT = ("Solve this problem. Finish your reply with a final line of the form "
          "'Answer: <number>'.\n\n{q}")


def extract(text):
    m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", text)
    if not m:
        return None
    s = m[-1].replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return v


def main(model_dir, out_json, n="100", batch="20", effort="low", max_new="3072"):
    from pathlib import Path
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    n, batch, max_new = int(n), int(batch), int(max_new)
    ds = json.load(open(Path(__file__).with_name("gsm8k-test-100.json")))[:n]
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda",
                                                        use_kernels=False).eval()
    rows, t0 = [], time.time()
    for i in range(0, n, batch):
        chunk = ds[i:i + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=q)}], tokenize=False,
                                         add_generation_prompt=True, reasoning_effort=effort)
                 for q in (ex["question"] for ex in chunk)]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        for j, ex in enumerate(chunk):
            new = gen[j, enc.input_ids.shape[1]:]
            reply = tok.decode(new, skip_special_tokens=True)
            gold = float(ex["answer"].split("####")[-1].strip().replace(",", ""))
            got = extract(reply.split("</think>")[-1]) if reply else None
            rows.append(dict(i=i + j, gold=gold, got=got, ok=got is not None and abs(got - gold) < 1e-6,
                             n_new=int((new != tok.pad_token_id).sum()), tail=reply[-300:]))
        acc = sum(r["ok"] for r in rows) / len(rows)
        print(f"{len(rows)}/{n} acc {acc:.3f} {time.time() - t0:.0f} s", flush=True)
    acc = sum(r["ok"] for r in rows) / len(rows)
    json.dump(dict(n=n, effort=effort, max_new=max_new, accuracy=acc, passed=acc >= 0.80, rows=rows),
              open(out_json, "w"), indent=1)
    print(json.dumps(dict(accuracy=acc, passed=acc >= 0.80)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
