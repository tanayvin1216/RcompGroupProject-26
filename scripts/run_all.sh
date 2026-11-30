#!/bin/zsh
# Runs the remaining phases in order. Every stage is resumable: finished cases and runs are skipped.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
mkdir -p results/logs
run() { echo "=== $1 $(date +%T)"; caffeinate -i .venv/bin/python -u scripts/$1 ${@:2} >> results/logs/${1%.py}.log 2>&1 || echo "FAILED $1 $(date +%T)"; }
run phase2_calibrate.py --skip-c1
run phase3_audit.py menu feedback
run phase_gate.py
run phase3_audit.py audit single
run phase2_calibrate.py
run phase1_map.py results/phase1_drift.json "$(.venv/bin/python -c "import json;print(json.load(open('results/runs/fb_loop_0.json'))['final']['brain'])")"
run second_cycle.py
RSI_P1_TARGET=0.01 RSI_P1_NOPI=1 run phase1_map.py results/phase1_smallstep.json
echo "=== all done $(date +%T)"
