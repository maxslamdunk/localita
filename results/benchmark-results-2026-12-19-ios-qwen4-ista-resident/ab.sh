#!/bin/zsh
# Phase 7: one build, the model folder as the only variable.
#   A = the 1.x model (no flag)
#   B = --qwen4-folder qwen4-v2 (format 2.0, ISTA's resident tensors)
# Usage: ab.sh <devicectl id> <case...>   A B B A per case.
# Cooldown 300 s only when the run ended above `nominal`, else 30 s (A/B-sizing
# rule of 2026-12-19). Stops when the logged battery is under 25%, or when a
# run's model-format line disagrees with its arm (the run is void).
# Text SHA is over the harness's `text` lines, the same method as the
# 2026-12-19 TensorOps A/B, so arm A's long SHA compares with e8d2efc20453a3aa.
D=$1; shift
HERE=${0:A:h}
RUN=$HERE/run.sh
COMMON=(--qwen4-context 8192 --slots 25 --max-new 1024)
flag() { [ "$1" = B ] && echo "--qwen4-folder qwen4-v2"; }
want() { [ "$1" = B ] && echo 2.0 || echo 1; }
one() { # name arm args...
  local name=$1 arm=$2; shift 2
  OUTDIR=$HERE/logs $RUN $D $name "$@" $(flag $arm) | grep -E '^(start|end|.*done prompt|.*prompt tokens|.*prefill io_s|.*expert-io|.*model-format|.*warm |.*Jetsam)'
  local log=$HERE/logs/$name.log
  local fmt=$(grep -o 'model-format=[^ ]*' $log | head -1 | cut -d= -f2)
  case "$fmt" in $(want $arm)*) ;; *) echo "VOID $name: model-format=$fmt, arm $arm"; exit 4;; esac
  local txt=$(grep -E '^\[ *[0-9.]+\] text ' $log | sed -E 's/^\[ *[0-9.]+\] text //')
  echo "text-sha $name $(print -r -- $txt | shasum -a 256 | cut -c1-16)"
  local bat=$(grep -o 'battery=[0-9]*' $log | head -1 | cut -d= -f2)
  [ -n "$bat" ] && [ "$bat" -lt 25 ] && { echo "battery $bat% < 25%: stopping"; exit 3; }
  grep -q 'done prompt.*thermal=nominal' $log && sleep 30 || { echo "thermal above nominal: 300 s cooldown"; sleep 300; }
}
for c in "$@"; do
  i=0
  for arm in A B B A; do
    i=$((i+1))
    one $c-$arm$i $arm --case $c $COMMON
  done
done
