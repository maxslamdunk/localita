#!/bin/zsh
# Qwen4 at the new defaults on real-generation-v1 short and medium, two runs each, interleaved, 5-minute cooldowns.
# 2026-12-05 evening: rerun at 16 slots (the app's cap below 12 GB); also logs mem lines and kill reports.
# Usage: run.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o 'qwen4-generate[0-9A-Za-z_.:-]*\.log' | sort | tail -1; }
run() { # label, case
  local label=$1; local c=$2
  local before=$(newest)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
    --case $c --slots 16 >/dev/null 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  for i in $(seq 1 120); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    grep -q "expert-io" $label.log 2>/dev/null && break; sleep 15
  done
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "case=|prompt tokens|model-loaded|done |mem end|prefill io|expert-io" $label.log | cut -c1-300
}
echo "start $(date -u +%FT%TZ)"
run short-1 short-explanation; sleep 300
run medium-1 medium-review; sleep 300
run short-2 short-explanation; sleep 300
run medium-2 medium-review
echo "end $(date -u +%FT%TZ)"
xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>&1 | grep -E "JetsamEvent-2026-12-0[5-9]"
