#!/bin/zsh
# One Qwen4 harness run on the phone (copy of ../validation-results-2026-12-17-qwen4-sparse-attention/run.sh with the check mode added); waits for its log to finish, then pulls it.
# Usage: run.sh <devicectl id> <out name> <harness args...>
#   generate: run.sh $D gen-2048 --qwen4-context 2048 --slots 25 --qwen4-text "..." --max-new 256
#   fill:     run.sh $D fill-4096 --qwen4-fill --qwen4-context 4096 --slots 25
#   teacher:  run.sh $D teacher-sparse --qwen4-teacher teacher.json --qwen4-context 8192 --slots 25 [--qwen4-dense]
# teacher.json must be in the app's Documents first (devicectl device copy to).
D=$1; NAME=$2; shift 2
B=io.github.maxslamdunk.Localita
OUT=${OUTDIR:-${0:A:h}/logs}; mkdir -p $OUT
case "$*" in *--qwen4-check*) MODE=check;; *--qwen4-fill*) MODE=fill;; *--qwen4-teacher*) MODE=teacher;; *) MODE=generate;; esac
newest() { xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
  --subdirectory Documents 2>/dev/null | grep -o "qwen4-$MODE-[0-9A-Za-z_.:-]*\.log" | sort | tail -1; }
before=$(newest)
echo "start $(date -u +%FT%TZ) $NAME: $*"
xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 "$@" >/dev/null 2>&1
L=""
for i in $(seq 1 80); do sleep 15; L=$(newest); [ -n "$L" ] && [ "$L" != "$before" ] && break; L=""; done
[ -z "$L" ] && { echo "no log appeared"; exit 1; }
for i in $(seq 1 720); do
  xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
    --source Documents/$L --destination $OUT/$NAME.log >/dev/null 2>&1
  grep -v " text " $OUT/$NAME.log 2>/dev/null | grep -qE "(done prompt=|check-done|fill-done|teacher-done|teacher-error|Error|failed)" && break
  sleep 15
done
echo "end $(date -u +%FT%TZ) log=$L"
grep -vE " text " $OUT/$NAME.log | cut -c1-300 | tail -25
xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>&1 | grep -E "JetsamEvent-2026-12-1[7-9]" || true
