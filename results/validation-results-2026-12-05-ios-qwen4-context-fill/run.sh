#!/bin/zsh
# One Qwen4 chat filled to the 2,048-token context on the phone (--qwen4-fill), at 16 slots.
# Run 1 (fill-1.log): turns of 700, 700, 400; run 2 (fill.log): 600, 500, then one that runs into the cap.
# Usage: run.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o 'qwen4-fill[0-9A-Za-z_.:-]*\.log' | sort | tail -1; }
before=$(newest)
echo "start $(date -u +%FT%TZ)"
xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-fill \
  --slots 16 >/dev/null 2>&1
L=""
for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
for i in $(seq 1 160); do
  xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
    --source Documents/$L --destination fill.log >/dev/null 2>&1
  grep -q "fill-done" fill.log 2>/dev/null && break; sleep 15
done
echo "end $(date -u +%FT%TZ) log=$L"
grep -vE " text " fill.log | cut -c1-300
xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>&1 | grep -E "JetsamEvent-2026-12-0[5-9]"
