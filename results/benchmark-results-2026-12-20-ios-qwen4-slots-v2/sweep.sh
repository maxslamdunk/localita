#!/bin/zsh
# Qwen4 slot sweep on format 2.0 (predictions.md): steps of i-quant slots per
# layer, short then long at each, one run each. After every run: text SHA,
# every sys-wired sample, and new JetsamEvent/panic files in the phone's
# crash logs. Stops at the first kill or panic, or at a sys-wired sample
# >= 5900 MB (within 0.4 GB of 6.3 GB). Cooldown 30 s when the run ended
# nominal, else 300 s.
# Usage: sweep.sh <devicectl id> <slots...>
D=$1; shift
HERE=${0:A:h}
crash() { xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>/dev/null | grep -oE "(JetsamEvent|panic)[^ ]*" | sort -u; }
crash > $HERE/logs/.crash-before
for s in "$@"; do
  for c in short-explanation long-synthesis; do
    name=$c-s$s
    OUTDIR=$HERE/logs $HERE/run.sh $D $name --case $c --qwen4-context 8192 --slots $s --max-new 1024 \
      | grep -E '^(start|end|.*done prompt|.*prompt tokens|.*expert-io|.*model-format|.*model-loaded)' | cut -c1-260
    log=$HERE/logs/$name.log
    txt=$(grep -E '^\[ *[0-9.]+\] text ' $log | sed -E 's/^\[ *[0-9.]+\] text //')
    echo "text-sha $name $(print -r -- $txt | shasum -a 256 | cut -c1-16)"
    wired=($(grep -o 'sys-wired=[0-9]*' $log | cut -d= -f2))
    echo "sys-wired $name ${wired[*]}"
    crash > $HERE/logs/.crash-after
    new=$(comm -13 $HERE/logs/.crash-before $HERE/logs/.crash-after)
    [ -n "$new" ] && { echo "NEW CRASH LOGS after $name: $new"; cp $HERE/logs/.crash-after $HERE/logs/.crash-before; }
    grep -q 'done prompt=' $log || { echo "STOP: $name did not finish"; exit 5; }
    [ -n "$new" ] && { echo "STOP: crash log after $name"; exit 6; }
    for w in $wired; do [ $w -ge 5900 ] && { echo "STOP: sys-wired $w MB >= 5900 in $name"; exit 7; }; done
    grep -q 'done prompt.*thermal=nominal' $log && sleep 30 || { echo "thermal above nominal: 300 s cooldown"; sleep 300; }
  done
done
echo "sweep done"
