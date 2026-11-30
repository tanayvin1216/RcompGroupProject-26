#!/bin/zsh
# Third chain: single-family loops, then the data-feedback runs in reverse order.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
run() { echo "=== third $1 $(date +%T)"; caffeinate -i .venv/bin/python -u scripts/$1 ${@:2} >> results/logs/third_${1%.py}.log 2>&1 || echo "FAILED $1 $(date +%T)"; }
run phase3_audit.py single
run phase3_audit.py feedback_rev
echo "=== third done $(date +%T)"
