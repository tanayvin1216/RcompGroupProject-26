#!/bin/zsh
# Last chain of the night: once the audit and the replacement plant finish, run the second cycle.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "scripts/phase3_audit.py|scripts/phase2_calibrate.py" > /dev/null; do sleep 10; done
echo "=== fifth second_cycle.py $(date +%T)"
caffeinate -i .venv/bin/python -u scripts/second_cycle.py >> results/logs/second_cycle.log 2>&1 || echo "FAILED $(date +%T)"
echo "=== fifth done $(date +%T)"
