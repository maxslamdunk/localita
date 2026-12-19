#!/bin/zsh
# A B B A per case on the phone, one build, runtime switch, 5-minute cooldowns.
#   A = --qwen4-tiled-attention (scalar tiled prefill attention, the old path)
#   B = default (TensorOps prefill attention at head dim 256)
# Usage: ab.sh <devicectl id> <case...>      (cases: medium-review long-synthesis ...)
#        ab.sh <devicectl id> profile        (one --qwen4-gpu-profile long run per arm)
#        ab.sh <devicectl id> check <dir>    (--qwen4-check <dir> per arm, the layer check)
# Logs go to logs/<name>.log. Stops when the logged battery is under 25%.
# Never deletes the app; the build is installed before the script runs.
D=$1; shift
HERE=${0:A:h}
RUN=$HERE/run.sh
COMMON=(--qwen4-context 8192 --slots 25 --max-new 1024)
flag() { [ "$1" = A ] && echo --qwen4-tiled-attention; }
one() { # name args...
  local name=$1; shift
  OUTDIR=$HERE/logs $RUN $D $name "$@" | grep -E '^(start|end|.*done prompt|.*prompt tokens|.*prefill io_s|.*expert-io|.*prefill-tensorops|.*check|.*Jetsam)'
  local txt=$(grep -E '^\[ *[0-9.]+\] text ' $HERE/logs/$name.log | sed -E 's/^\[ *[0-9.]+\] text //')
  local bat=$(grep -o 'battery=[0-9]*' $HERE/logs/$name.log | head -1 | cut -d= -f2)
  [ -n "$bat" ] && [ "$bat" -lt 25 ] && { echo "battery $bat% < 25%: stopping (GPU throttling voids the timing)"; exit 3; }
  echo "text-sha $name $(print -r -- $txt | shasum -a 256 | cut -c1-16) text-head2 $(print -r -- $txt | head -2 | shasum -a 256 | cut -c1-16)"
}
if [ "$1" = profile ]; then
  for arm in A B; do
    one prof-long-$arm --case long-synthesis --qwen4-gpu-profile $COMMON $(flag $arm)
    sleep 300
  done
  exit 0
fi
if [ "$1" = check ]; then
  for arm in A B; do
    one check-$arm --qwen4-check $2 $(flag $arm)
    sleep 60
  done
  exit 0
fi
for c in "$@"; do
  i=0
  for arm in A B B A; do
    i=$((i+1))
    one $c-$arm$i --case $c $COMMON $(flag $arm)
    sleep 300
  done
done
