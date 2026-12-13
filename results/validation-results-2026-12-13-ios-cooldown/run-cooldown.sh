#!/bin/zsh
# Cooldown test: one setting, N runs, GAP seconds apart (after a 5-minute start).
# Usage: run-cooldown.sh <devicectl id> <out dir> <gap seconds> <runs>
D=$1; OUT=$2; GAP=$3; N=$4; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o "qwen4-generate[0-9A-Za-z_.:-]*\.log" | sort | tail -1; }
run() { # label, args...
  local label=$1 i; shift
  local before=$(newest)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate "$@" > $label.launch 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  if [ -z "$L" ]; then echo "== $label NO LOG; launch said: $(tail -1 $label.launch)"; return 1; fi
  for i in $(seq 1 120); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    grep -qE '^\[[ 0-9.]*\] (gpu-keepalive windows|error[: ])' $label.log 2>/dev/null && break; sleep 15
  done
  rm -f $label.launch
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E " done |expert-io|storage reads|gpu-keepalive windows|\] error" $label.log | cut -c1-260
}
sleep 300
for n in $(seq 1 $N); do
  (( n == 1 )) || sleep $GAP
  echo "-- start $(date -u +%H:%M:%S)"
  run medium-B-gap$GAP-$n --case medium-review --slots 25 --qwen4-keepalive
  grep -E 'prompt tokens' medium-B-gap$GAP-$n.log | grep -o 'thermal=.*'
done
