#!/usr/bin/env bash
# Offline demo: evaluate the current prompt's recorded outputs and a candidate
# prompt change, then run the regression gate. No API key needed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
EX=examples/support_triage

echo "== 1. evaluate current outputs =="
"$PY" -m evalharness run --dataset "$EX/dataset.jsonl" --prompt "$EX/prompt.txt" \
  --fixtures "$EX/outputs.jsonl" --name current --out runs/current.json

echo; echo "== 2. evaluate candidate prompt change =="
"$PY" -m evalharness run --dataset "$EX/dataset.jsonl" --prompt "$EX/prompt.txt" \
  --fixtures "$EX/outputs_candidate.jsonl" --name candidate --out runs/candidate.json

echo; echo "== 3. regression gate: baseline vs candidate =="
set +e
"$PY" -m evalharness compare baselines/support_triage.json runs/candidate.json \
  --max-drop 0.02 --critical-tag safety
code=$?
set -e
echo; echo "gate exit code: $code (1 = this change would be blocked in CI)"
