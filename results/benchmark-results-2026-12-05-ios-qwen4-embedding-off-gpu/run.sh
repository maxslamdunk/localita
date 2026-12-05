#!/bin/zsh
# Embedding off the GPU buffer: layer check, then A/B (file = A, --qwen4-embed-gpu = B) on short at 16 slots
# in A B B A order, then medium, short, medium in file mode. 5-minute cooldowns. Lists kill reports at the end.
# Usage: run.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o "qwen4-$1[0-9A-Za-z_.:-]*\.log" | sort | tail -1; }
run() { # mode (generate|check), done-pattern, label, args...
  local mode=$1 pat=$2 label=$3; shift 3
  local before=$(newest $mode)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 "$@" > $label.launch 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest $mode); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  if [ -z "$L" ]; then echo "== $label NO LOG; launch said: $(tail -1 $label.launch)"; return 1; fi
  for i in $(seq 1 120); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    grep -q "$pat" $label.log 2>/dev/null && break; sleep 15
  done
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "model-loaded|warm mode|done |mem end|prefill io|expert-io|check-done|summary" $label.log | cut -c1-300
}
G='--qwen4-generate --slots 16'
echo "start $(date -u +%FT%TZ)"
run check check-done check --qwen4-check qwen4-dumps-v1 --slots 16; sleep 300
run generate expert-io a-1 ${=G} --case short-explanation; sleep 300
run generate expert-io b-1 ${=G} --case short-explanation --qwen4-embed-gpu; sleep 300
run generate expert-io b-2 ${=G} --case short-explanation --qwen4-embed-gpu; sleep 300
run generate expert-io a-2 ${=G} --case short-explanation; sleep 300
run generate expert-io medium-1 ${=G} --case medium-review; sleep 300
run generate expert-io short-3 ${=G} --case short-explanation; sleep 300
run generate expert-io medium-2 ${=G} --case medium-review
echo "end $(date -u +%FT%TZ)"
xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>&1 | grep -E "JetsamEvent-2026-12-0[5-9]|TurboFieldfare"
