#!/bin/bash
# Copies the IQ expert files (gguf_experts_relayout.py's output) into the
# phone's Qwen4 model folder, through the Mac:
#
#   REMOTE=<user>@<host>:<dir>/ista-iq3xxs-experts ./copy-to-phone.sh fetch
#   REMOTE=<user>@<host>:<dir>/ista-iq3xxs-experts ./copy-to-phone.sh send
#
# `fetch` stages layer files on the Mac while the phone is away, each checked
# against its SHA-256 in iq_layout.json, and stops before free disk would fall
# under KEEP_FREE_GIB (default 4). `send` sends every layer in order, fetching
# any not staged, and deletes each staged file once the phone has it. Each file
# is sent whole, so the layer files are written one after another and not
# scattered. iq_layout.json goes last: the runtime refuses the set until every
# file it names is there at its size. Both modes resume. Never deletes
# anything on the phone.
set -euo pipefail
: "${REMOTE:?set REMOTE to user@host:dir of the expert files}"
MODE=${1:-send}
D=${DEVICE:-42F93595-A5B1-5E99-94A2-DF741A8D78F0}
BID=io.github.maxslamdunk.Localita
DEST="Library/Application Support/TurboFieldfare/qwen4.gturbo/packed_experts_iq"
CACHE=${CACHE:-${TMPDIR:-/tmp}/iq-copy}
KEEP_FREE_GIB=${KEEP_FREE_GIB:-4}
mkdir -p "$CACHE"; touch "$CACHE/sent.txt"

[ -s "$CACHE/iq_layout.json" ] || scp -q -o BatchMode=yes "$REMOTE/iq_layout.json" "$CACHE/iq_layout.json"
field() {   # field <file> <key>
    python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print([v[sys.argv[3]] for v in m["layers"].values() if v["file"]==sys.argv[2]][0])' \
        "$CACHE/iq_layout.json" "$1" "$2"
}
layers=$(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(" ".join(sorted(v["file"] for v in m["layers"].values())))' "$CACHE/iq_layout.json")

# Verifies a staged file, fetching it first if absent; marks it with .ok.
stage() {
    local f=$1
    [ -e "$CACHE/$f.ok" ] && return 0
    [ -e "$CACHE/$f" ] || scp -q -o BatchMode=yes "$REMOTE/$f" "$CACHE/$f.part"
    [ -e "$CACHE/$f.part" ] && mv "$CACHE/$f.part" "$CACHE/$f"
    local got; got=$(shasum -a 256 "$CACHE/$f" | awk '{print $1}')
    if [ "$got" != "$(field "$f" sha256)" ]; then
        echo "FAIL $f: sha256 $got"; rm -f "$CACHE/$f"; return 1
    fi
    touch "$CACHE/$f.ok"
}

free_bytes() { df -k "$CACHE" | awk 'NR==2 {print $4 * 1024}'; }

case $MODE in
fetch)
    for f in $layers; do
        grep -qx "$f" "$CACHE/sent.txt" && continue
        [ -e "$CACHE/$f.ok" ] && continue
        need=$(( $(field "$f" file_bytes) + KEEP_FREE_GIB * 1073741824 ))
        if [ "$(free_bytes)" -lt "$need" ]; then echo "stop: disk would fall under $KEEP_FREE_GIB GiB free"; break; fi
        t0=$(date +%s); stage "$f"; dt=$(( $(date +%s) - t0 ))
        echo "staged $f in $dt s"
    done
    echo "staged: $(ls "$CACHE"/*.ok 2>/dev/null | wc -l | tr -d ' ') layers" ;;
send)
    for f in $layers; do
        if grep -qx "$f" "$CACHE/sent.txt"; then continue; fi
        stage "$f"
        t0=$(date +%s)
        xcrun devicectl device copy to --device "$D" --domain-type appDataContainer \
            --domain-identifier "$BID" --source "$CACHE/$f" --destination "$DEST/$f" --quiet
        rm -f "$CACHE/$f" "$CACHE/$f.ok"
        echo "$f" >> "$CACHE/sent.txt"
        dt=$(( $(date +%s) - t0 ))
        echo "sent $f in $dt s"
    done
    xcrun devicectl device copy to --device "$D" --domain-type appDataContainer \
        --domain-identifier "$BID" --source "$CACHE/iq_layout.json" --destination "$DEST/iq_layout.json" --quiet
    echo "sent iq_layout.json; all $(echo $layers | wc -w | tr -d ' ') layers on the phone" ;;
*) echo "usage: $0 fetch|send"; exit 2 ;;
esac
