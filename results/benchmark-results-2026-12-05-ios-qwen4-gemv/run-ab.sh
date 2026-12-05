#!/bin/zsh
# A B B A for the Qwen4 one-token GEMV, then one profiled run per arm.
# Usage: run-ab.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o 'qwen4-generate[0-9A-Za-z_.:-]*\.log' | sort | tail -1; }
run() { # label, args...
  local label=$1; shift
  local before=$(newest)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
    --max-new 256 --slots 24 "$@" >/dev/null 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  for i in $(seq 1 60); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    grep -q "prefill io_s" $label.log 2>/dev/null && break; sleep 15
  done
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "one-token|done |prefill io|gpu-time|^\[.*\]   decode" $label.log | cut -c1-240
}
run A1 --qwen4-no-gemv; sleep 300
run B1; sleep 300
run B2; sleep 300
run A2 --qwen4-no-gemv; sleep 300
run B-profile --qwen4-gpu-profile; sleep 120
run A-profile --qwen4-no-gemv --qwen4-gpu-profile
