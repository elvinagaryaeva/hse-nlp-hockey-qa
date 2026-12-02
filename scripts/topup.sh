#!/usr/bin/env bash
# Добор квот блока 2: генерация по новым сидам недостающих страт -> проверка -> экспорт CSV.
# Сиды добавлены заранее: seeds --extend ... и seeds --extend-multihop ...
# Лог: data/benchmark/topup.log, статус: data/benchmark/topup_status.md
set -u
cd "$(dirname "$0")/.."
LOG=data/benchmark/topup.log; STATUS=data/benchmark/topup_status.md
exec >>"$LOG" 2>&1
ts() { date '+%Y-%m-%d %H:%M:%S'; }
say() { echo "[$(ts)] $*"; echo "$(ts) $*" > "$STATUS"; }
PY=""; for c in .venv/bin/python python3.12 python3.13 python3.11 python3.10 python3; do
  command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' 2>/dev/null && { PY="$c"; break; }; done
set -a; [ -f .env ] && . ./.env; set +a
STRATA="scope/comparison,hallucination/near_miss,hallucination/false_premise,hallucination/out_of_scope,retrieval/khl-sport,multihop/cross_reference,multihop/same_document"
step() { say "== $*"; local t=$SECONDS; "$@"; local rc=$?; say "   код $rc, $((SECONDS-t)) с"; return $rc; }
say "Старт добора. Python: $PY"
step "$PY" -m src.benchmark generate --strata "$STRATA" --oversample 20 --only-new --workers 2 || { say "ОСТАНОВКА: генерация"; exit 1; }
step "$PY" -m src.benchmark verify --datasets scope,hallucination,multihop,retrieval --workers 2 || { say "ОСТАНОВКА: проверка"; exit 1; }
step "$PY" -m src.benchmark review-export || { say "ОСТАНОВКА: экспорт"; exit 1; }
say "ГОТОВО: новые кандидаты проверены, review.csv обновлён (старые решения сохранены)"
