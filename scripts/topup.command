#!/bin/bash
# Двойной щелчок в Finder: добор квот блока 2. Лог: data/benchmark/topup.log
cd "$(dirname "$0")/.." || exit 1
echo "Добор квот блока 2. Лог: $(pwd)/data/benchmark/topup.log — окно можно свернуть, но не закрывать."
caffeinate -dims bash scripts/topup.sh
echo "Завершено с кодом $?."
