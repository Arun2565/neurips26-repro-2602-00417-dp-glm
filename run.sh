#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  "$PYTHON_BIN" scripts/run_table2.py
  exit 0
fi

if [ "${1:-}" = "--score-only" ]; then
  "$PYTHON_BIN" scripts/score_table2.py
  exit 0
fi

mkdir -p logs results/raw figures

echo "Running full 10-trial Table 2 exact reproduction across S in {2.0, 2.5, 3.0}..."
"$PYTHON_BIN" scripts/run_table2.py --s-values 2.0 --num-trials 10 --tag table2_exact > logs/table2_exact_S_2_0.log 2>&1 &
p1=$!
"$PYTHON_BIN" scripts/run_table2.py --s-values 2.5 --num-trials 10 --tag table2_exact > logs/table2_exact_S_2_5.log 2>&1 &
p2=$!
"$PYTHON_BIN" scripts/run_table2.py --s-values 3.0 --num-trials 10 --tag table2_exact > logs/table2_exact_S_3_0.log 2>&1 &
p3=$!

wait "$p1"
wait "$p2"
wait "$p3"

"$PYTHON_BIN" scripts/score_table2.py
echo "Complete. Scored outputs in results/summary.json and results/table2_comparison.csv."
