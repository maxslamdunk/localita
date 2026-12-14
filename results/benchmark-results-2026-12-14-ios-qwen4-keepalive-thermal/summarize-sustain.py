"""Summarize a --qwen4-sustain log (run-sustain.sh).

Usage: python3 -I summarize-sustain.py sustain.log
"""
import hashlib
import re
import statistics
import sys

line_re = re.compile(r'^\[\s*([0-9.]+)\] (.*)$')
blocks = {}   # name -> list of passes
order = []
block, cur, text = None, None, []
for raw in open(sys.argv[1], encoding='utf-8'):
    m = line_re.match(raw.rstrip('\n'))
    if not m:
        continue
    body = m.group(2)
    if body.startswith('sustain block=') and ' done ' not in body:
        block = body.split()[1].split('=')[1]
        blocks[block] = []
        order.append(block)
    elif body.startswith('pass ') and block:
        text = []
        cur = {'pass': int(body.split()[1])}
    elif body.startswith('text ') and cur is not None:
        text.append(body)
    elif body.startswith('done ') and cur is not None:
        f = dict(kv.split('=', 1) for kv in body.split()[1:] if '=' in kv)
        cur.update(gen=int(f['generated']), tok_s=float(f['tok_s']), prefill=float(f['prefill_s']),
                   decode=float(f['decode_s']), thermal=f['thermal'],
                   sha=hashlib.sha256(''.join(x + '\n' for x in text).encode()).hexdigest()[:8])
    elif body.startswith('gpu-keepalive windows=') and cur is not None:
        g = re.search(r'gated_tokens=(\d+)', body)
        cur['gated'] = int(g.group(1)) if g else 0
        blocks[block].append(cur)
        cur = None

print('| Block | Passes | Mean decode tok/s | 8-pass time, s | Mean prefill, s | First pass ending `serious` | Gated tokens | Texts |')
print('| --- | --- | --- | --- | --- | --- | --- | --- |')
arm = {}
for b in order:
    ps = blocks[b]
    if not ps:
        continue
    tok = statistics.mean(p['tok_s'] for p in ps)
    wall = sum(p['prefill'] + p['decode'] for p in ps)
    pre = statistics.mean(p['prefill'] for p in ps)
    first = next((p['pass'] for p in ps if p['thermal'] in ('serious', 'critical')), '-')
    gated = sum(p['gated'] for p in ps)
    gen = sum(p['gen'] for p in ps)
    shas = sorted({p['sha'] for p in ps})
    print(f'| {b} | {len(ps)} | {tok:.3f} | {wall:.1f} | {pre:.2f} | {first} | {gated} of {gen} | {", ".join(shas)} |')
    a = arm.setdefault(b[0], [[], [], []])
    a[0].append(tok); a[1].append(wall); a[2].append(pre)
if 'A' in arm:
    base = [statistics.mean(v) for v in arm['A']]
    print()
    for k in sorted(arm):
        if k == 'A':
            continue
        v = [statistics.mean(x) for x in arm[k]]
        print(f'{k} against A: decode tok/s {v[0] / base[0] - 1:+.1%}, 8-pass time {v[1] / base[1] - 1:+.1%}, prefill {v[2] / base[2] - 1:+.1%}')
    if 'B' in arm and 'C' in arm:
        b, c = [statistics.mean(x) for x in arm['B']], [statistics.mean(x) for x in arm['C']]
        print(f'C against B: decode tok/s {c[0] / b[0] - 1:+.1%}, 8-pass time {c[1] / b[1] - 1:+.1%}')
