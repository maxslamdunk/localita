#!/bin/zsh
# Weight warm-up: none, read, forward, forward, read, none; two passes each on one loaded model.
# Usage: run-ab.sh <devicectl id> <out dir>
D=$1; OUT=$2; mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o 'qwen4-generate[0-9A-Za-z_.:-]*\.log' | sort | tail -1; }
run() { # label, args...
  local label=$1; shift
  local before=$(newest)
  xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
    --max-new 32 --slots 24 --qwen4-repeat 2 "$@" > $label.launch 2>&1
  local L=""
  for i in $(seq 1 60); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
  if [ -z "$L" ]; then echo "== $label NO LOG; launch said: $(tail -1 $label.launch)"; return 1; fi
  for i in $(seq 1 60); do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination $label.log >/dev/null 2>&1
    [ "$(grep -c "prefill io_s" $label.log 2>/dev/null)" -ge 2 ] && break; sleep 15
  done
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "warm |pass |done |prefill io" $label.log | cut -c1-240
}
run none-1 --qwen4-warm none; sleep 300
run read-1 --qwen4-warm read; sleep 300
run forward-1 --qwen4-warm forward; sleep 300
run forward-2 --qwen4-warm forward; sleep 300
run read-2 --qwen4-warm read; sleep 300
run none-2 --qwen4-warm none
