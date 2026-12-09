#!/usr/bin/env bash
# Download a deterministic VitalDB subset: SNUADC/PLETH (transmitted waveform) and
# SNUADC/ART (reference channel for the hypotension label), for the first N caseids
# that expose both tracks. Resumable: existing non-empty files are skipped.
#
# Stored gzipped (the API serves gzip; we keep it) — pandas reads .csv.gz directly.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIRS="$ROOT/data/vdb_pairs.csv"   # shipped: the 3 459 VitalDB cases exposing both tracks
OUT="$ROOT/data/raw/vitaldb"
N="${1:-100}"
mkdir -p "$OUT"

i=0
while IFS=, read -r caseid pleth art; do
    i=$((i + 1))
    [ "$i" -gt "$N" ] && break
    for pair in "PLETH:$pleth" "ART:$art"; do
        name="${pair%%:*}"; tid="${pair##*:}"
        f="$OUT/${caseid}_${name}.csv.gz"
        if [ -s "$f" ]; then continue; fi
        curl -s --retry 3 --retry-delay 3 --max-time 300 "https://api.vitaldb.net/$tid" -o "$f"
        if [ ! -s "$f" ]; then echo "WARN empty case=$caseid $name"; rm -f "$f"; fi
    done
    [ $((i % 10)) -eq 0 ] && echo "progress: $i/$N cases, $(du -sh "$OUT" | cut -f1) on disk"
done < "$PAIRS"

echo "DONE cases=$i files=$(ls "$OUT" | wc -l) size=$(du -sh "$OUT" | cut -f1)"
