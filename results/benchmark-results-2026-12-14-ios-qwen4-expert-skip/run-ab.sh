#!/bin/zsh
# Qwen4 expert skipping: O (off) S S O (miss:0.10), short then medium,
# every other setting the default (fitted guess, 2 early reads, keep-alive).
# Usage: run-ab.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o 'qwen4-generate[0-9A-Za-z_.:-]*\.log' | sort | tail -1; }
run() { # label, case, args...
  local label=$1 cs=$2; shift 2
  local before=$(newest)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
    --case $cs --slots 25 "$@" > $label.launch 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  if [ -z "$L" ]; then echo "== $label NO LOG; launch said: $(tail -1 $label.launch)"; return 1; fi
  for i in $(seq 1 160); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    grep -q "expert-io" $label.log 2>/dev/null && break; sleep 15
  done
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "early-guess|expert-skip|done |expert-io|storage|thermal|battery" $label.log | cut -c1-260
}
SKIP=(--qwen4-expert-skip miss:0.10)
run short-o1 short-explanation; sleep 300
run short-s1 short-explanation $SKIP; sleep 300
run short-s2 short-explanation $SKIP; sleep 300
run short-o2 short-explanation; sleep 300
run medium-o1 medium-review; sleep 300
run medium-s1 medium-review $SKIP; sleep 300
run medium-s2 medium-review $SKIP; sleep 300
run medium-o2 medium-review
