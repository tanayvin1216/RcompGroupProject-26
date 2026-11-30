#!/bin/zsh
# Fourth chain: replacement C3 plant, audit of the finished loop runs, second cycle, drift map.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
run() { echo "=== fourth $1 $(date +%T)"; caffeinate -i .venv/bin/python -u scripts/$1 ${@:2} >> results/logs/fourth_${1%.py}.log 2>&1 || echo "FAILED $1 $(date +%T)"; }
run phase2_calibrate.py --skip-c1
run phase3_audit.py audit
run second_cycle.py
run phase1_map.py results/phase1_drift.json "$(.venv/bin/python -c "import json;print(json.load(open('results/runs/fb_loop_0.json'))['final']['brain'])")"
echo "=== fourth done $(date +%T)"
