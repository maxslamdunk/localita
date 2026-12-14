"""Summarize a --qwen4-drain log (run-drain.sh).

Usage: python3 -I summarize-drain.py drain.log

A block's window runs from its first battery drop to its last: whole 5% steps
of the battery. Tokens per step stand for energy per token (inverted), and
minutes per step for power (inverted), both relative between arms.
"""
import hashlib
import re
import sys

line_re = re.compile(r'^\[\s*([0-9.]+)\] (.*)$')
drops = {}      # block -> [(t, drops, tokens, thermal)]
thermal = {}    # block -> states seen in its window and passes
passes = []     # (block, generated, text sha)
block = None
text = []
for raw in open(sys.argv[1], encoding='utf-8'):
    m = line_re.match(raw.rstrip('\n'))
    if not m:
        continue
    t, body = float(m.group(1)), m.group(2)
    if body.startswith('drain block=') and ' done ' not in body:
        block = body.split()[1].split('=')[1]
    elif body.startswith('battery level=') and 'unplugged=true' in body:
        f = dict(kv.split('=', 1) for kv in body.split() if '=' in kv)
        if f['block'] != '-' and int(f['drops']) > 0:
            drops.setdefault(f['block'], []).append((t, int(f['drops']), int(f['block_tokens']), f['thermal']))
    elif body.startswith('pass '):
        text = []
    elif body.startswith('text '):
        text.append(body)
    elif body.startswith('done ') and block:
        gen = int(re.search(r'generated=(\d+)', body).group(1))
        th = re.search(r'thermal=(\w+)', body).group(1)
        sha = hashlib.sha256(''.join(x + '\n' for x in text).encode()).hexdigest()[:8]  # as `grep ' text ' | shasum`
        passes.append((block, gen, sha, th))

print('| Block | Steps | Minutes per 5% | Tokens per 5% | Tokens/s in window | Thermal in window | Complete passes (text) |')
print('| --- | --- | --- | --- | --- | --- | --- |')
arm = {}
for b, ev in drops.items():
    first, last = ev[0], ev[-1]
    steps = last[1] - first[1]
    if steps < 1:
        print(f'| {b} | 0 | | | | | |')
        continue
    secs, toks = last[0] - first[0], last[2] - first[2]
    states = []
    for e in ev:
        if e[3] not in states:
            states.append(e[3])
    full = [p for p in passes if p[0] == b and p[1] == 678]
    shas = sorted({p[2] for p in full})
    print(f'| {b} | {steps} | {secs / 60 / steps:.2f} | {toks / steps:.0f} | {toks / secs:.3f} | {", ".join(states)} | {len(full)} ({", ".join(shas)}) |')
    a = arm.setdefault(b[0], [0, 0.0, 0])
    a[0] += steps; a[1] += secs; a[2] += toks
if 'A' in arm and 'B' in arm:
    (sa, ta, ka), (sb, tb, kb) = arm['A'], arm['B']
    print()
    print(f'Energy per token, B against A: {(ka / sa) / (kb / sb) - 1:+.1%}')
    print(f'Power, B against A: {(ta / sa) / (tb / sb) - 1:+.1%}')
    print(f'Tokens/s in the windows, B against A: {(kb / tb) / (ka / ta) - 1:+.1%}')
