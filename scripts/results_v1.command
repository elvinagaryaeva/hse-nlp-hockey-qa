#!/bin/bash
# Контрольные прогоны пайплайна оценки на релизе v1 (dev) и пересборка experiments/results.
cd "$(dirname "$0")/.." || exit 1
LOG=data/benchmark/results_v1.log
PY=""; for c in .venv/bin/python python3.12 python3.13 python3.11 python3.10 python3; do
  command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' 2>/dev/null && { PY="$c"; break; }; done
{
  date; echo "python: $PY"
  for a in OracleAssistant:ref-oracle AbstainAssistant:ref-abstain; do
    "$PY" -m src.benchmark run --assistant "src.benchmark.reference_assistants:${a%%:*}" --id "${a##*:}" \
      --run-id "v1-${a##*:}" --no-faithfulness; echo "код $?"
  done
  "$PY" -m src.benchmark run --assistant src.benchmark.reference_assistants:BM25SmokeAssistant --id ref-bm25-smoke \
    --run-id v1-ref-bm25-smoke --no-judge; echo "код $?"
  "$PY" -m src.benchmark summarize --split dev; echo "код $?"
  date; echo "ГОТОВО"
} > "$LOG" 2>&1
exit 0
