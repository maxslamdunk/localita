#!/bin/zsh
# One 32K chat fill (Qwen4, 25 slots, context set to 32,768 for the run) through the app's own chat path (--context-fill-check), with
# app-memory.log ticking every 2 s through each whole generation. Lists crash
# logs before and after; pulls the fill log and app-memory.log.
# Usage: fill.sh <devicectl id> <run name> <model folder, e.g. qwen4.gturbo>
D=$1; NAME=$2; FOLDER=$3
B=io.github.maxslamdunk.Localita
HERE=${0:A:h}; OUT=$HERE/logs/$NAME; mkdir -p $OUT
crash() { xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>/dev/null \
  | grep -oE "(JetsamEvent|panic|ResetCounter)[^ ]*" | sort -u; }
pull() { xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
  --source Documents/$1 --destination $OUT/$2 >/dev/null 2>&1; }
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o "decode-context-fill-[0-9A-Za-z_.:-]*\.log" | sort | tail -1; }
crash > $OUT/.crash-before
before=$(newest)
echo "start $(date -u +%FT%TZ) $NAME $FOLDER"
xcrun devicectl device process launch --device $D --terminate-existing $B \
  --context-fill-check --fill-target 32000 --fill-context 32768 --fill-max-turns 45 --model-dir $FOLDER -AppMemoryLogTickWindow 100000 >/dev/null 2>&1
L=""
for i in $(seq 1 40); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
[ -z "$L" ] && { echo "no fill log appeared"; exit 1; }
for i in $(seq 1 720); do
  pull $L fill.log
  grep -qE ", (done|abort)," $OUT/fill.log 2>/dev/null && break
  crash > $OUT/.crash-now
  new=$(comm -13 $OUT/.crash-before $OUT/.crash-now)
  [ -n "$new" ] && { echo "STOP: new crash log: $new"; break; }
  sleep 15
done
pull app-memory.log app-memory.log; pull app-memory.1.log app-memory.1.log
crash > $OUT/.crash-after
echo "end $(date -u +%FT%TZ) log=$L new-crash=[$(comm -13 $OUT/.crash-before $OUT/.crash-after | tr '\n' ' ')]"
cut -d, -f1-3,8- $OUT/fill.log | cut -c1-220 | tail -20
