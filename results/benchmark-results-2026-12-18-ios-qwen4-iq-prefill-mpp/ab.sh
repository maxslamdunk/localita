#!/bin/zsh
# A B B A per case on the phone, 5-minute cooldowns, two builds installed over
# each other (B deletes the simple kernels, so there is no runtime switch).
#   A = adf46b4 (simple qwen4_moe_iq_prefill_*), B = this branch (matrix units).
# Usage: ab.sh <devicectl id> <A.app> <B.app> <case...>
#        ab.sh <devicectl id> <A.app> <B.app> profile   (one --qwen4-gpu-profile long run per build)
# Cases: short-explanation medium-review long-synthesis. Logs go to
# logs/<case>-<arm><n>.log; text-sha prints the SHA-256 of the generated text,
# text-head2 that of its first two `text` lines (~32 tokens). Stops when the
# logged battery level is under 25% (the Qwen4 harness does not log Low Power
# Mode; iOS offers it at 20%). Never deletes the app.
D=$1; APP_A=$2; APP_B=$3; shift 3
HERE=${0:A:h}
RUN=$HERE/../validation-results-2026-12-17-qwen4-sparse-attention/run.sh
COMMON=(--qwen4-context 8192 --slots 25 --max-new 1024)
installed=""
install() { # arm
  [ "$installed" = "$1" ] && return
  local app=$APP_A; [ "$1" = B ] && app=$APP_B
  xcrun devicectl device install app --device $D $app >/dev/null || { echo "install $1 failed"; exit 1; }
  installed=$1
  echo "installed $1 $(date -u +%FT%TZ)"
}
one() { # name args...
  local name=$1; shift
  OUTDIR=$HERE/logs $RUN $D $name "$@" | grep -E '^(start|end|.*done prompt|.*prompt tokens|.*prefill io_s|.*expert-io|.*Jetsam)'
  local txt=$(grep -E '^\[ *[0-9.]+\] text ' $HERE/logs/$name.log | sed -E 's/^\[ *[0-9.]+\] text //')
  local bat=$(grep -o 'battery=[0-9]*' $HERE/logs/$name.log | head -1 | cut -d= -f2)
  [ -n "$bat" ] && [ "$bat" -lt 25 ] && { echo "battery $bat% < 25%: stopping (GPU throttling voids the timing)"; exit 3; }
  echo "text-sha $name $(print -r -- $txt | shasum -a 256 | cut -c1-16) text-head2 $(print -r -- $txt | head -2 | shasum -a 256 | cut -c1-16)"
}
if [ "$1" = profile ]; then
  for arm in A B; do
    install $arm
    one prof-long-$arm --case long-synthesis --qwen4-gpu-profile $COMMON
    sleep 300
  done
  exit 0
fi
for c in "$@"; do
  i=0
  for arm in A B B A; do
    i=$((i+1))
    install $arm
    one $c-$arm$i --case $c $COMMON
    sleep 300
  done
done
