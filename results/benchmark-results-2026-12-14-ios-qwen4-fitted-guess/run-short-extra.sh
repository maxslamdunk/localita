#!/bin/zsh
# Extra short pair after short-f2 was disturbed (another process, 1.16 M
# compressions): F then N, as in run-ab.sh. Was: N F F N, short then medium,
# 2 early reads per layer in both arms, every other setting the app's default.
# The guess file must already be in the app's Documents.
# Usage: run-ab.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
GUESS=qwen4-next-layer-guess.bin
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
  grep -E "early-guess|done |expert-io|thermal|battery" $label.log | cut -c1-260
}
sleep 300
run short-f3 short-explanation --qwen4-early-guess $GUESS; sleep 300
run short-n3 short-explanation
