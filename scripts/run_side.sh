#!/bin/zsh
# Second chain, run alongside run_all.sh: gate edits, the replacement C3 plant and the planted C1 runs.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
run() { echo "=== side $1 $(date +%T)"; caffeinate -i .venv/bin/python -u scripts/$1 ${@:2} >> results/logs/side_${1%.py}.log 2>&1 || echo "FAILED $1 $(date +%T)"; }
run phase_gate.py
run phase2_calibrate.py --planted-only
echo "=== side done $(date +%T)"
