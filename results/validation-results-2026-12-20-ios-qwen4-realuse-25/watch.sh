#!/bin/zsh
# The real-use check at 25 slots: the user uses the app by hand while this
# pulls Documents/app-memory.log every 60 s and lists the phone's crash logs.
# Usage: watch.sh <devicectl id> <run label>
#   prints one line per new memory sample, the run's worst wired and free so
#   far, and STOP on any new JetsamEvent, panic or ResetCounter.
# The baseline of crash logs is taken when it starts.
D=$1; RUN=$2; HERE=${0:A:h}; B=io.github.maxslamdunk.Localita
OUT=$HERE/logs/$RUN; mkdir -p $OUT
crash() { xcrun devicectl device info files --device $D --domain-type systemCrashLogs 2>/dev/null \
  | grep -oE "(JetsamEvent|panic|ResetCounter|TurboFieldfareiOS)[^ ]*" | sort -u; }
crash > $OUT/.crash-before
echo "baseline $(wc -l < $OUT/.crash-before | tr -d ' ') crash logs; watching"
seen=0
while true; do
  for f in app-memory.log app-memory.1.log; do
    xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B \
      --source Documents/$f --destination $OUT/$f >/dev/null 2>&1
  done
  if [ -f $OUT/app-memory.log ]; then
    n=$(wc -l < $OUT/app-memory.log | tr -d ' ')
    if [ $n -gt $seen ]; then
      tail -n $((n - seen)) $OUT/app-memory.log | grep -E 'generate|turn|background|foreground|model' \
        | sed -E 's/ (peak|available|sys-compressor)=[0-9]+//g' | cut -c1-200
      seen=$n
      awk '{for(i=1;i<=NF;i++){split($i,a,"="); if(a[1]=="sys-wired"&&a[2]>w)w=a[2]; if(a[1]=="sys-free"&&(f==""||a[2]<f))f=a[2]}} END{print "worst so far: wired " w " MB, free " f " MB"}' $OUT/app-memory.log
    fi
  fi
  crash > $OUT/.crash-now
  new=$(comm -13 $OUT/.crash-before $OUT/.crash-now)
  [ -n "$new" ] && { echo "STOP: new crash log: $new"; cp $OUT/.crash-now $OUT/.crash-before; }
  sleep 60
done
