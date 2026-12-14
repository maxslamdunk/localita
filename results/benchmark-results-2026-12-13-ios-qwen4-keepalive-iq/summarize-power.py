"""Sum the Power Profiler exports of run-power.sh.

Usage: python3 -I summarize-power.py <power dir> <arm ...>

For each arm, adds up the app's CPU and GPU power-impact score over the
recording (score x seconds, Apple's relative units, not joules), and reports
the thermal states and charging state seen.
"""
import sys
import xml.etree.ElementTree as ET


def rows(path):
    root = ET.parse(path).getroot()
    ids = {}

    def val(e):
        if 'ref' in e.attrib:
            return ids[e.attrib['ref']]
        v = (e.attrib.get('fmt'), e.text)
        if 'id' in e.attrib:
            ids[e.attrib['id']] = v
        for c in e:
            val(c)
        return v

    cols = [c.find('mnemonic').text for c in root.iter('col')]
    for r in root.iter('row'):
        yield dict(zip(cols, [val(c) for c in r]))


def num(v):
    return None if v is None or v[1] is None else float(v[1])


d = sys.argv[1]
print('| Arm | GPU impact x s | CPU impact x s | Peak GPU impact | Seconds with GPU impact > 0 | Thermal states | Charging |')
print('| --- | --- | --- | --- | --- | --- | --- |')
for arm in sys.argv[2:]:
    gpu = cpu = peak = 0.0
    busy = 0.0
    for r in rows(f'{d}/power-{arm}-ProcessSubsystemPowerImpact.xml'):
        if 'TurboFieldfare' not in (r.get('process-name') or ('', ''))[0]:
            continue
        secs = num(r['duration']) / 1e9
        g, c = num(r.get('gpu-impact')), num(r.get('cpu-impact'))
        if g is not None:
            gpu += g * secs
            peak = max(peak, g)
            busy += secs if g > 0 else 0
        if c is not None:
            cpu += c * secs
    thermal = []
    for r in rows(f'{d}/power-{arm}-device-thermal-state-intervals.xml'):
        for k, v in r.items():
            if 'state' in k and v and v[0] and v[0] not in thermal:
                thermal.append(v[0])
    charging = set()
    try:
        for r in rows(f'{d}/power-{arm}-DeviceChargingState.xml'):
            for k, v in r.items():
                if k not in ('start', 'duration') and v and v[0]:
                    charging.add(f'{k}={v[0]}')
    except FileNotFoundError:
        pass
    print(f"| {arm} | {gpu:.1f} | {cpu:.1f} | {peak:.0f} | {busy:.0f} | {', '.join(thermal)} | {'; '.join(sorted(charging))} |")
