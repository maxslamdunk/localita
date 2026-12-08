#!/bin/zsh
# GPU keep-alive in Qwen4 decode: off, on, on, off per case, 5-minute cooldowns.
# Usage: run-ab.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o "qwen4-$1[0-9A-Za-z_.:-]*\.log" | sort | tail -1; }
run() { # mode, done-pattern, label, args...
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
  rm -f $label.launch
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "battery|done |prefill io|expert-io|gpu-keepalive" $label.log | cut -c1-240
}
for C in short-explanation medium-review; do
  c=${C%%-*}
  A="--qwen4-generate --case $C --slots 16"
  run generate "gpu-keepalive windows" $c-off-1 ${=A}; sleep 300
  run generate "gpu-keepalive windows" $c-on-1 ${=A} --qwen4-keepalive; sleep 300
  run generate "gpu-keepalive windows" $c-on-2 ${=A} --qwen4-keepalive; sleep 300
  run generate "gpu-keepalive windows" $c-off-2 ${=A}; sleep 300
done
