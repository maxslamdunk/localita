#!/bin/zsh
# Two --qwen4-fill runs at 25 slots and context 8192 on one build: the
# autorelease pool per forward on (the default), then off. Crash logs are
# listed before and after each run; a new JetsamEvent or panic stops it.
# Usage: fills.sh <devicectl id>
D=$1; HERE=${0:A:h}
crash() { xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>/dev/null | grep -oE "(JetsamEvent|panic)[^ ]*" | sort -u; }
crash > $HERE/logs/.crash-before
for arm in pool-on pool-off; do
  extra=(); [ $arm = pool-off ] && extra=(--qwen4-no-autoreleasepool)
  OUTDIR=$HERE/logs $HERE/run.sh $D fill-$arm --qwen4-fill --qwen4-context 8192 --slots 25 $extra
  crash > $HERE/logs/.crash-after
  new=$(comm -13 $HERE/logs/.crash-before $HERE/logs/.crash-after)
  [ -n "$new" ] && { echo "STOP: crash log after $arm: $new"; exit 6; }
  grep -q 'fill-done' $HERE/logs/fill-$arm.log || { echo "STOP: $arm did not finish"; exit 5; }
  [ $arm = pool-on ] && { echo "cooldown 300 s"; sleep 300; }
done
echo "fills done"
