#!/bin/zsh
# Upstream's off/router comparison (docs/COMMUNITY_BENCHMARKS.md at f24e598),
# extended to off/router/fitted. Run from the upstream checkout on branch
# fitted-guess after `swift build -c release --product TurboFieldfareCLI`.
# Usage: run.sh <model.gturbo> <out-dir>
set -eu
model=${1:?model} out=${2:?out}
mkdir -p $out/{system,warmup,pair1,pair2}
{
  git status --short
  git rev-parse HEAD
  sw_vers
  swift --version
  system_profiler SPHardwareDataType |
    awk -F': ' '/Model Name|Model Identifier|Chip|Total Number of Cores|Memory/ { print $1 ": " $2 }'
  shasum -a 256 $model/manifest.json
  shasum -a 256 docs/benchmark-prompts/real-generation-v1/*.json
  pmset -g batt | tail -1
} > $out/system/system.txt 2>&1

seed_of() { case $1 in short-explanation) print 20260721;; medium-review) print 20260722;; long-synthesis) print 20260723;; esac }
one() {  # stage case mode
  local stage=$1 case_id=$2 mode=$3
  [[ -s $out/$stage/$case_id-$mode.stderr ]] && grep -q '^\[stop=' $out/$stage/$case_id-$mode.stderr && return 0
  # The first attempt lost six hours to sleep on battery: refuse to run off AC.
  pmset -g batt | grep -q "AC Power" || { print -u2 "stopping: not on AC power"; exit 1; }
  { date +%H:%M:%S; pmset -g therm | grep -i 'level' ; memory_pressure -Q | tail -1; sysctl -n vm.swapusage; } \
    > $out/$stage/$case_id-$mode.conditions 2>&1
  caffeinate -i -s .build/release/TurboFieldfareCLI --model $model \
    --messages-file docs/benchmark-prompts/real-generation-v1/$case_id.json \
    --max-new 1024 --max-context 4096 \
    --early-expert-read $mode --expert-cache-slots 16 \
    --temperature 0.2 --top-k 64 --top-p 0.95 --seed $(seed_of $case_id) \
    > $out/$stage/$case_id-$mode.stdout 2> $out/$stage/$case_id-$mode.stderr
  print "$stage $case_id $mode $(grep -o 'tok/s=[0-9.]*' $out/$stage/$case_id-$mode.stderr) $(date +%H:%M:%S)"
}
for c in short-explanation medium-review long-synthesis; do for m in off router fitted; do one warmup $c $m; done; done
for c in short-explanation medium-review long-synthesis; do for m in off router fitted; do one pair1 $c $m; done; done
for c in long-synthesis medium-review short-explanation; do for m in fitted router off; do one pair2 $c $m; done; done
print "all done $(date +%H:%M:%S)"
