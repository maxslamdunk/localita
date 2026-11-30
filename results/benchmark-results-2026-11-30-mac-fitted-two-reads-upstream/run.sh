#!/bin/zsh
# fitted vs fitted with two early reads per layer, upstream's comparison shape.
# Run from the upstream checkout on branch fitted-guess after
# `swift build -c release --product TurboFieldfareCLI`.
# Usage: run.sh <model.gturbo> <out-dir>
set -eu
model=${1:?model} out=${2:?out}
mkdir -p $out/{system,warmup,pair1,pair2}
{ git status --short; git rev-parse HEAD; sw_vers; swift --version
  shasum -a 256 $model/manifest.json; pmset -g batt | tail -1; } > $out/system/system.txt 2>&1
seed_of() { case $1 in short-explanation) print 20260721;; medium-review) print 20260722;; long-synthesis) print 20260723;; esac }
one() {  # stage case reads
  local stage=$1 case_id=$2 reads=$3 name=$2-fitted-x$3
  [[ -s $out/$stage/$name.stderr ]] && grep -q '^\[stop=' $out/$stage/$name.stderr && return 0
  pmset -g batt | grep -q "AC Power" || { print -u2 "stopping: not on AC power"; exit 1; }
  ioreg -r -k AppleClamshellState -d 4 | grep -q '"AppleClamshellState" = No' || { print -u2 "stopping: lid closed"; exit 1; }
  { date +%H:%M:%S; pmset -g therm | grep -i 'level'; memory_pressure -Q | tail -1; sysctl -n vm.swapusage
    ioreg -r -k AppleClamshellState -d 4 | grep AppleClamshellState; } > $out/$stage/$name.conditions 2>&1
  TURBO_FIELDFARE_EARLY_EXPERT_READS=$reads caffeinate -i -s -d .build/release/TurboFieldfareCLI --model $model \
    --messages-file docs/benchmark-prompts/real-generation-v1/$case_id.json \
    --max-new 1024 --max-context 4096 \
    --early-expert-read fitted --expert-cache-slots 16 \
    --temperature 0.2 --top-k 64 --top-p 0.95 --seed $(seed_of $case_id) \
    > $out/$stage/$name.stdout 2> $out/$stage/$name.stderr
  print "$stage $name $(grep -o 'tok/s=[0-9.]*' $out/$stage/$name.stderr) $(grep -o 'loaded-early/tok=[0-9.]*' $out/$stage/$name.stderr) $(date +%H:%M:%S)"
}
for c in short-explanation medium-review long-synthesis; do for r in 1 2; do one warmup $c $r; done; done
for c in short-explanation medium-review long-synthesis; do for r in 1 2; do one pair1 $c $r; done; done
for c in long-synthesis medium-review short-explanation; do for r in 2 1; do one pair2 $c $r; done; done
print "all done $(date +%H:%M:%S)"
