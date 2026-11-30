#!/bin/zsh
# Rerun of pair 1's medium case, whose fitted run was disturbed by a lid close
# (clamshell sleep at 21:44:39 on 2026-11-29, in runs/pair1/). Same command as
# run.sh. One discarded run first: short fitted, the run that preceded pair 1's
# medium case. Refuses to start a run with the lid shut or off AC.
# Usage: rerun.sh <model.gturbo> <out-dir>
set -eu
model=${1:?model} out=${2:?out}
mkdir -p $out/{rerun-warmup,pair1-rerun}
one() {  # stage case seed mode
  local stage=$1 case_id=$2 seed=$3 mode=$4
  [[ -s $out/$stage/$case_id-$mode.stderr ]] && grep -q '^\[stop=' $out/$stage/$case_id-$mode.stderr && return 0
  pmset -g batt | grep -q "AC Power" || { print -u2 "stopping: not on AC power"; exit 1; }
  ioreg -r -k AppleClamshellState -d 4 | grep -q '"AppleClamshellState" = No' || { print -u2 "stopping: lid closed"; exit 1; }
  { date +%H:%M:%S; pmset -g therm | grep -i 'level'; memory_pressure -Q | tail -1; sysctl -n vm.swapusage
    ioreg -r -k AppleClamshellState -d 4 | grep AppleClamshellState; } > $out/$stage/$case_id-$mode.conditions 2>&1
  caffeinate -i -s -d .build/release/TurboFieldfareCLI --model $model \
    --messages-file docs/benchmark-prompts/real-generation-v1/$case_id.json \
    --max-new 1024 --max-context 4096 \
    --early-expert-read $mode --expert-cache-slots 16 \
    --temperature 0.2 --top-k 64 --top-p 0.95 --seed $seed \
    > $out/$stage/$case_id-$mode.stdout 2> $out/$stage/$case_id-$mode.stderr
  print "$stage $case_id $mode $(grep -o 'tok/s=[0-9.]*' $out/$stage/$case_id-$mode.stderr) $(date +%H:%M:%S)"
}
{ git rev-parse HEAD; pmset -g batt | tail -1; } > $out/pair1-rerun/system.txt
one rerun-warmup short-explanation 20260721 fitted
for m in off router fitted; do one pair1-rerun medium-review 20260722 $m; done
print "all done $(date +%H:%M:%S)"
