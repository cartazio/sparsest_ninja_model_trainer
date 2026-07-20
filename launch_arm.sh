#!/bin/sh
# Idempotent single-arm launcher via fd-hygienic daemonizer.
# Usage: launch_arm.sh <stem> [args...]
set -eu
[ "$#" -ge 1 ] || { echo "usage: $0 <stem> [args...]" >&2; exit 2; }
STEM="$1"; shift
case "$STEM" in ''|*[!A-Za-z0-9_.-]*) echo "invalid stem: $STEM" >&2; exit 2;; esac

n=0
for f in /proc/[0-9]*/cmdline; do
    a0=$(tr '\0' '\n' < "$f" 2>/dev/null | head -1 || true)
    case "$a0" in *sparse_cml) n=$((n+1));; esac
done
[ "$n" -eq 0 ] || { echo "REFUSE: $n sparse_cml binary(ies) already running"; exit 1; }

RUN_DIR=${SPARSE_CML_RUN_DIR:-"$PWD/.run"}
mkdir -p "$RUN_DIR"
LOCK="$RUN_DIR/launch_${STEM}.lock"
# No matching process exists, so an empty lock directory is stale and recoverable.
[ ! -d "$LOCK" ] || rmdir "$LOCK" 2>/dev/null || {
    echo "REFUSE: non-empty or invalid lock $LOCK" >&2
    exit 1
}
mkdir "$LOCK" || { echo "REFUSE: lock held" >&2; exit 1; }

UV=${UV:-uv}
"$UV" run --no-project daemonize.py "$RUN_DIR/run_${STEM}.log" \
    ./target/release/sparse_cml --transformer 1 --data corpus_scisci.bin \
    --stem "$RUN_DIR/$STEM" "$@" || { rmdir "$LOCK"; exit 1; }
echo "LAUNCHED ${STEM}"
