#!/usr/bin/env bash
# Regenerate every number and figure in the paper from raw data, with fixed seeds.
#
# Stages are individually resumable: each checks for its own cache and skips if present,
# so an interrupted run can simply be restarted. Pass --clean to force a full rebuild.
#
# Wall-clock on the reference machine (12-thread desktop CPU, no GPU):
#   acquisition ~25 min (network-bound) + pipeline ~25 min.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$ROOT/src"
# The split seeds are derived from a CRC, not from hash(), so results do not depend on
# this; it is pinned anyway so the environment is fully specified.
export PYTHONHASHSEED=0

if [ "${1:-}" = "--clean" ]; then
    echo "== removing derived data =="
    rm -rf data/proc results/*.csv results/*.json results/*.log results/numbers.tex figures/*.pdf
fi

[ -x "$PY" ] || { echo "no venv at $PY -- run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }

step() { echo; echo "=== $* ==="; }

step "1/11 acquire PPG-DaLiA (~2.9 GB, extracts to ~23 GB)"
$PY src/download_dalia.py

step "2/11 acquire VitalDB subset (100 cases)"
if [ ! -d data/raw/vitaldb ] || [ "$(ls data/raw/vitaldb 2>/dev/null | wc -l)" -lt 200 ]; then
    bash scripts/download_vitaldb.sh 100
else
    echo "already present: $(ls data/raw/vitaldb | wc -l) files"
fi

step "3/11 window PPG-DaLiA onto its label grid"
$PY src/dalia.py

step "4/11 mechanism gate (C1) + SQI validation"
$PY src/phase2_gate.py   > results/phase2_gate.log
$PY src/phase2_sqival.py > results/phase2_sqival.log
$PY src/phase2_bias.py   > results/phase2_bias.log
tail -6 results/phase2_bias.log

step "5/11 precompute the codec x feature grid"
$PY src/precompute.py > results/precompute.log
tail -2 results/precompute.log

step "6/11 main sweep E1-E9 (DaLiA)"
$PY src/experiments.py

step "7/11 external validity E10 (VitalDB)"
$PY src/vitaldb.py > results/vitaldb_prep.log
tail -2 results/vitaldb_prep.log
$PY src/exp_vitaldb.py

step "8/11 model-capacity ladder (E13)"
$PY src/exp_model.py > results/model_indep.log
tail -10 results/model_indep.log

step "9/11 review-round experiments E11-E15 (sample size, ship-the-gate, clients, propensity)"
$PY src/exp_review.py > results/review.log
tail -8 results/review.log

step "10/11 stronger codec baselines (E16)"
$PY src/exp_codec.py > results/codec_baselines.log
tail -10 results/codec_baselines.log

step "11/11 figures, tables and paper macros"
$PY src/figures.py
$PY src/paper_numbers.py | head -1

echo
echo "DONE -> figures/*.pdf, results/*.csv, results/paper_numbers.json, results/numbers.tex"
