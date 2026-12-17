#!/bin/zsh
# A B B A per case on the phone, 5-minute cooldowns, one binary.
#   A = --qwen4-ungrouped-attention (old kernel), B = default (grouped, in place).
# Usage: ab.sh <devicectl id> <case...>   (cases: short-explanation medium-review long-synthesis)
# Then: ab.sh <devicectl id> context      (short-explanation, 2048 vs 8192 context, both B)
# Each run's log goes to logs/<case>-<arm><n>.log; text-sha prints the SHA-256 of
# its generated text (the `text` lines without timestamps).
D=$1; shift
HERE=${0:A:h}
RUN=$HERE/../../results/validation-results-2026-12-17-qwen4-sparse-attention/run.sh
COMMON=(--slots 25 --max-new 1024)
one() { # name args...
  local name=$1; shift
  OUTDIR=$HERE/logs $RUN $D $name "$@" | grep -E '^(start|end|.*done prompt|.*sparse-attention)' 
  echo "text-sha $name $(grep -E '^\[ *[0-9.]+\] text ' $HERE/logs/$name.log | sed -E 's/^\[ *[0-9.]+\] text //' | shasum -a 256 | cut -c1-16)"
}
if [ "$1" = context ]; then
  i=0
  for arm in c2048 c8192 c8192 c2048; do
    i=$((i+1)); ctx=${arm#c}
    one short-explanation-$arm-$i --case short-explanation --qwen4-context $ctx $COMMON
    sleep 300
  done
  exit 0
fi
for c in "$@"; do
  i=0
  for arm in A B B A; do
    i=$((i+1)); extra=(); [ $arm = A ] && extra=(--qwen4-ungrouped-attention)
    one $c-$arm$i --case $c --qwen4-context 8192 $COMMON $extra
    sleep 300
  done
done
