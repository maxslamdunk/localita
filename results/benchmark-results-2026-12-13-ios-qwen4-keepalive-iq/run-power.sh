#!/bin/zsh
# Power Profiler check: one medium run per arm, recorded by Instruments.
# Usage: run-power.sh <devicectl id> <xctrace udid> <trace dir> <arm ...>
# Arms such as A1 B1 B2 A2: A = default, B = --qwen4-keepalive. The app does not exit after the
# run, so each recording is a fixed 240 s window that covers the whole run.
# Traces are kept only as exports.
set -u
D=$1 U=$2 OUT=$3; shift 3
B=io.github.maxslamdunk.Localita
mkdir -p $OUT; cd $OUT
for arm in "$@"; do
  sleep 300
  case ${arm[1]} in
    A) extra=() ;;
    B) extra=(--qwen4-keepalive) ;;
  esac
  # devicectl reopens the connection Instruments needs; without it xctrace
  # often reports the phone offline ("Waiting for device to boot").
  xcrun devicectl device info lockState --device $D > /dev/null 2>&1
  echo "-- $arm start $(date -u +%H:%M:%S)"
  xcrun xctrace record --template 'Power Profiler' --device $U --time-limit 240s \
    --output power-$arm.trace --launch -- $B --autorun --qwen4 --qwen4-generate \
    --case medium-review --slots 25 $extra 2>&1 | tail -2
  xcrun xctrace export --input power-$arm.trace --toc > power-$arm-toc.xml
  for s in ProcessSubsystemPowerImpact SystemPowerLevel DeviceChargingState device-thermal-state-intervals; do
    n=$(grep '<table' power-$arm-toc.xml | grep -n "schema=\"$s\"" | head -1 | cut -d: -f1)
    [ -n "$n" ] && xcrun xctrace export --input power-$arm.trace \
      --xpath "/trace-toc/run[@number=\"1\"]/data/table[$n]" > power-$arm-$s.xml
  done
  rm -rf power-$arm.trace; rm -f $TMPDIR/instruments*.ktrace(N)
  df -h /System/Volumes/Data | tail -1
done
