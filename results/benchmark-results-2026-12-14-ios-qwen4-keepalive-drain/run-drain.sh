#!/bin/zsh
# Battery drain test of the Qwen4 GPU keep-alive (predictions.md).
# Usage: run-drain.sh start <devicectl id>   # on the charger; the test begins when the phone is unplugged
#        run-drain.sh pull <devicectl id>    # after it is plugged back in: copies the newest generate log here
set -u
CMD=$1 D=$2
B=io.github.maxslamdunk.Localita
case $CMD in
  start)
    xcrun devicectl device process launch --device $D --terminate-existing $B --autorun --qwen4 --qwen4-generate \
      --case medium-review --slots 25 --qwen4-drain A,B,B,A --qwen4-drain-steps 2 --qwen4-drain-cooldown 300 ;;
  pull)
    L=$(xcrun devicectl device info files --device $D --domain-type appDataContainer --domain-identifier $B \
      --subdirectory Documents 2>/dev/null | grep -oE "qwen4-generate[0-9A-Za-z_.:-]*\.log" | sort | tail -1)
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$L --destination drain.log > /dev/null && echo "pulled $L" ;;
esac
