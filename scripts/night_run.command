#!/bin/bash
# Двойной щелчок в Finder: запускает ночной прогон блока 2 в этом окне Терминала.
# caffeinate не даёт Mac уснуть, пока идёт прогон (крышку не закрывать, питание подключить).
cd "$(dirname "$0")/.." || exit 1
echo "Ночной прогон блока 2. Лог: $(pwd)/data/benchmark/night_run.log"
echo "Окно можно свернуть, но не закрывать."
caffeinate -dims bash scripts/night_run.sh
echo "Завершено с кодом $?. Итог: data/benchmark/night_run_status.md"
