#!/bin/zsh
# Early expert read: N = 0, 1, 2, 2, 1, 0 on the short case.
# Usage: run-ab.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o 'qwen4-generate[0-9A-Za-z_.:-]*\.log' | sort | tail -1; }
run() { # label, args...
  local label=$1; shift
  local before=$(newest)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
    --case short-explanation --slots 24 "$@" > $label.launch 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  if [ -z "$L" ]; then echo "== $label NO LOG; launch said: $(tail -1 $label.launch)"; return 1; fi
  for i in $(seq 1 120); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    grep -q "expert-io" $label.log 2>/dev/null && break; sleep 15
  done
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "early-read|done |prefill io|expert-io" $label.log | cut -c1-240
}
run e0-1 --qwen4-early-read 0; sleep 300
run e1-1 --qwen4-early-read 1; sleep 300
run e2-1 --qwen4-early-read 2; sleep 300
run e2-2 --qwen4-early-read 2; sleep 300
run e1-2 --qwen4-early-read 1; sleep 300
run e0-2 --qwen4-early-read 0
