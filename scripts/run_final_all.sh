#!/usr/bin/env bash
# Финальный прогон 7 ассистентов на test + сводная таблица.
# Запускать из корня репозитория: bash scripts/run_final_all.sh
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== check-llm =="
python3 -m src.benchmark check-llm

run_one () {
  local spec="$1"
  local id="$2"
  echo ""
  echo "== run ${id} (${spec}) =="
  python3 -m src.benchmark run \
    --assistant "${spec}" \
    --id "${id}" \
    --final
}

run_one "src.assistants:BM25Assistant"  bm25
run_one "src.assistants:DenseAssistant" dense
run_one "src.assistants:HybridAssistant" hybrid
run_one "src.assistants:RerankAssistant" rerank
run_one "src.assistants:RoutedAssistant" routed
run_one "src.assistants:SmallBaseline"  llm-small
run_one "src.assistants:LargeBaseline"  llm-large

echo ""
echo "== summarize --split test =="
python3 -m src.benchmark summarize --split test

echo ""
echo "Готово. Сводка: experiments/results/summary.md"
echo "Длинная таблица: experiments/results/summary_long.csv"