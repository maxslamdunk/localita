#!/bin/zsh
# GPU keep-alive and the early-read count on ISTA's experts: A B C C B A per
# case, short then medium, 5-minute cooldowns. predictions.md says what scores it.
# Usage: run-ab.sh <devicectl id> <out dir> [tag-arm ...]
# (default: every run; e.g. medium-C2 medium-B2 medium-A2 resumes a stopped run)
D=$1; OUT=$2; shift 2; ONLY=($@); mkdir -p $OUT; cd $OUT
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
first=1
for c in short-explanation:short medium-review:medium; do
  case=${c%%:*}; tag=${c##*:}
  for arm in A1 B1 C1 C2 B2 A2; do
    (( ${#ONLY} == 0 )) || (( ${ONLY[(Ie)$tag-$arm]} )) || continue
    [ $first = 1 ] || sleep 300; first=0
    case $arm in
      A*) run $tag-$arm --case $case --slots 25 ;;
      B*) run $tag-$arm --case $case --slots 25 --qwen4-keepalive ;;
      C*) run $tag-$arm --case $case --slots 25 --qwen4-keepalive --qwen4-early-read 1 ;;
    esac
  done
done
