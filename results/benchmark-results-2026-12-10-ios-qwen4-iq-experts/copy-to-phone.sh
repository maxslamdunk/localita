#!/bin/bash
# Copies the IQ expert files (gguf_experts_relayout.py's output) into the
# phone's Qwen4 model folder, one layer at a time through the Mac, so the Mac
# never holds more than one layer file (<= 332 MiB):
#
#   REMOTE=<user>@<host>:<dir>/ista-iq3xxs-experts ./copy-to-phone.sh
#
# Each file is checked against its SHA-256 in iq_layout.json on the Mac before
# it is sent, and sent whole as one file, so the layer files are written in
# order and not scattered. iq_layout.json goes last: the runtime refuses the
# set until every file it names is there at its size. Rerunning skips layers
# recorded in $STATE. Never deletes anything on the phone.
set -euo pipefail
: "${REMOTE:?set REMOTE to user@host:dir of the expert files}"
D=${DEVICE:-42F93595-A5B1-5E99-94A2-DF741A8D78F0}
BID=io.github.maxslamdunk.Localita
DEST="Library/Application Support/TurboFieldfare/qwen4.gturbo/packed_experts_iq"
TMP=${TMPDIR:-/tmp}/iq-copy
STATE=$(cd "$(dirname "$0")" && pwd)/copy-state.txt
mkdir -p "$TMP"; touch "$STATE"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"

scp -q -o BatchMode=yes "$REMOTE/iq_layout.json" "$TMP/iq_layout.json"
layers=$(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(" ".join(sorted(v["file"] for v in m["layers"].values())))' "$TMP/iq_layout.json")

for f in $layers; do
    if grep -qx "$f" "$STATE"; then echo "skip $f (sent)"; continue; fi
    want=$(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print([v["sha256"] for v in m["layers"].values() if v["file"]==sys.argv[2]][0])' "$TMP/iq_layout.json" "$f")
    t0=$(date +%s)
    scp -q -o BatchMode=yes "$REMOTE/$f" "$TMP/$f"
    got=$(shasum -a 256 "$TMP/$f" | awk '{print $1}')
    [ "$got" = "$want" ] || { echo "FAIL $f: sha256 $got, want $want"; rm -f "$TMP/$f"; exit 1; }
    xcrun devicectl device copy to --device "$D" --domain-type appDataContainer \
        --domain-identifier "$BID" --source "$TMP/$f" --destination "$DEST/$f" --quiet
    rm -f "$TMP/$f"
    echo "$f" >> "$STATE"
    dt=$(( $(date +%s) - t0 ))
    echo "sent $f in $dt s"
done

xcrun devicectl device copy to --device "$D" --domain-type appDataContainer \
    --domain-identifier "$BID" --source "$TMP/iq_layout.json" --destination "$DEST/iq_layout.json" --quiet
echo "sent iq_layout.json; all $(echo $layers | wc -w | tr -d ' ') layers on the phone"
