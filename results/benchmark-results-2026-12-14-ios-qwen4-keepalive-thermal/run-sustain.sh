#!/bin/zsh
# Thermal-aware keep-alive: sustained speed from a cool start (predictions.md).
# Usage: run-sustain.sh start <devicectl id>   # on the charger; runs A B C C B A, 8 passes each, every block from nominal
#        run-sustain.sh pull <devicectl id>    # copies the newest generate log here as sustain.log
set -u
CMD=$1 D=$2
B=io.github.maxslamdunk.Localita
case $CMD in
  start)
    xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
      --case medium-review --slots 25 --qwen4-sustain A,B,C,C,B,A --qwen4-sustain-passes 8 ;;
  pull)
    L=$(xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
      --subdirectory Documents 2>/dev/null | grep -oE "qwen4-generate[0-9A-Za-z_.:-]*\.log" | sort | tail -1)
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination sustain.log > /dev/null && echo "pulled $L" ;;
esac
