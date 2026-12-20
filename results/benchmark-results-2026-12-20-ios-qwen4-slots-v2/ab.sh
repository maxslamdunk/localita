#!/bin/zsh
# A B B A of i-quant slots per layer: A = 25 (the app's today), B = the pick.
# One build, --slots as the only variable. After every run: text SHA, every
# sys-wired sample, new JetsamEvent/panic files. Stops at a kill, a crash log
# or a battery under 25%. Cooldown 30 s when the run ended nominal, else 300 s.
# Usage: ab.sh <devicectl id> <pick> <case...>
D=$1; P=$2; shift 2
HERE=${0:A:h}
crash() { xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>/dev/null | grep -oE "(JetsamEvent|panic)[^ ]*" | sort -u; }
crash > $HERE/logs/.crash-before
for c in "$@"; do
  i=0
  for arm in A B B A; do
    i=$((i+1)); [ $arm = A ] && s=25 || s=$P
    name=ab-$c-$arm$i
    OUTDIR=$HERE/logs $HERE/run.sh $D $name --case $c --qwen4-context 8192 --slots $s --max-new 1024 \
      | grep -E '^(start|end|.*done prompt|.*prompt tokens|.*expert-io|.*model-loaded)' | cut -c1-260
    log=$HERE/logs/$name.log
    txt=$(grep -E '^\[ *[0-9.]+\] text ' $log | sed -E 's/^\[ *[0-9.]+\] text //')
    echo "text-sha $name $(print -r -- $txt | shasum -a 256 | cut -c1-16)"
    echo "sys-wired $name $(grep -o 'sys-wired=[0-9]*' $log | cut -d= -f2 | tr '\n' ' ')"
    crash > $HERE/logs/.crash-after
    new=$(comm -13 $HERE/logs/.crash-before $HERE/logs/.crash-after)
    [ -n "$new" ] && { echo "STOP: crash log after $name: $new"; exit 6; }
    grep -q 'done prompt=' $log || { echo "STOP: $name did not finish"; exit 5; }
    bat=$(grep -o 'battery=[0-9]*' $log | head -1 | cut -d= -f2)
    [ -n "$bat" ] && [ "$bat" -lt 25 ] && { echo "battery $bat% < 25%: stopping"; exit 3; }
    grep -q 'done prompt.*thermal=nominal' $log && sleep 30 || { echo "thermal above nominal: 300 s cooldown"; sleep 300; }
  done
done
echo "ab done"
