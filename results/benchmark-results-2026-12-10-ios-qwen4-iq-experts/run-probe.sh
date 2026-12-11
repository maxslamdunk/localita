#!/bin/zsh
# IQ3_XXS experts probe: the layer check with the IQ experts, then the short
# case at A (affine, 16 slots), B (IQ, 16 slots), C (IQ, 25 slots, the same
# slot memory as A), 5-minute cooldowns. predictions.md scores it.
# Usage: run-probe.sh <devicectl id> <out dir> [arms...]   (default: check A B C)
D=$1; OUT=$2; shift 2; ARMS=(${@:-check A B C}); mkdir -p $OUT; cd $OUT
B=io.github.maxslamdunk.Localita
IQ="--qwen4-iq-experts packed_experts_iq"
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
    grep -qE "$pat" $label.log 2>/dev/null && break; sleep 15
  done
  rm -f $label.launch
  echo "== $label ($L) text_sha=$(grep ' text ' $label.log | sed 's/^\[[^]]*\] //' | shasum -a 256 | cut -c1-16)"
  grep -E "iq-experts|model-loaded|battery|summary|check-done|done |prefill io|expert-io|error|Error" $label.log | cut -c1-260
}
G="--qwen4-generate --case short-explanation"
first=1
for a in $ARMS; do
  [ $first = 1 ] || sleep 300; first=0
  case $a in
    check) run check "check-done|rror" check-iq --qwen4-check qwen4-dumps-v1 --slots 16 ${=IQ} ;;
    A) run generate "gpu-keepalive windows|rror" short-A ${=G} --slots 16 ;;
    B) run generate "gpu-keepalive windows|rror" short-B ${=G} --slots 16 ${=IQ} ;;
    C) run generate "gpu-keepalive windows|rror" short-C ${=G} --slots 25 ${=IQ} ;;
    A2) run generate "gpu-keepalive windows|rror" short-A2 ${=G} --slots 16 ;;   # A again: drift
  esac
done
