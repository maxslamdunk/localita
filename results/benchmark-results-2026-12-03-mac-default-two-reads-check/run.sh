#!/bin/zsh
# Functional check before pushing PR 188: does --early-expert-read fitted, with
# no TURBO_FIELDFARE_EARLY_EXPERT_READS, read two experts per layer by default?
# Same command, prompt and seed as the 2026-11-30 two-read run, so its exact
# counters (reads/tok 58.00, loaded-early/tok 41.51, needed/tok 77.45) and text
# SHA-256 are the control. Not a speed measurement.
# Run from the upstream checkout on branch fitted-guess after `swift build -c release`.
# Usage: run.sh <model.gturbo> <out-dir>
set -eu
model=${1:?model} out=${2:?out}
mkdir -p $out
unset TURBO_FIELDFARE_EARLY_EXPERT_READS
{ git status --short; git rev-parse HEAD; sw_vers; swift --version
  shasum -a 256 $model/manifest.json; pmset -g batt | tail -1
  date +%H:%M:%S; pmset -g therm | grep -i level; memory_pressure -Q | tail -1; sysctl -n vm.swapusage; } > $out/conditions.txt 2>&1
caffeinate -i -s -d .build/release/TurboFieldfareCLI --model $model \
  --messages-file docs/benchmark-prompts/real-generation-v1/short-explanation.json \
  --max-new 1024 --max-context 4096 \
  --early-expert-read fitted --expert-cache-slots 16 \
  --temperature 0.2 --top-k 64 --top-p 0.95 --seed 20260721 \
  > $out/short-explanation-fitted-default.stdout 2> $out/short-explanation-fitted-default.stderr
grep -E '^\[(stop|early-read)' $out/short-explanation-fitted-default.stderr
shasum -a 256 $out/short-explanation-fitted-default.stdout
