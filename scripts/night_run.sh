#!/usr/bin/env bash
# Ночной прогон блока 2: генерация -> проверка -> черновой релиз -> примеры -> CSV для ревью ->
# контрольные прогоны пайплайна оценки на dev -> сводка. Запуск из корня репозитория:
#   caffeinate -dims bash scripts/night_run.sh
# Лог: data/benchmark/night_run.log, итог: data/benchmark/night_run_status.md
set -u
cd "$(dirname "$0")/.."
LOG=data/benchmark/night_run.log
STATUS=data/benchmark/night_run_status.md
mkdir -p data/benchmark
exec >>"$LOG" 2>&1
ts() { date '+%Y-%m-%d %H:%M:%S'; }
say() { echo "[$(ts)] $*"; }
fail() { say "ОСТАНОВКА: $*"; printf '# Ночной прогон блока 2\n\nОстановлен %s: %s\n\nЛог: %s\n' "$(ts)" "$*" "$LOG" > "$STATUS"; exit 1; }

PY=""
for c in .venv/bin/python python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
[ -n "$PY" ] || fail "нужен Python 3.10+ (установите python3.12 или создайте .venv)"
say "Старт. Python: $PY ($($PY --version 2>&1))"
set -a; . ./.env; set +a
OLLAMA="${BENCH_LLM_BASE_URL:-http://localhost:11434}"

wait_model() {  # $1 модель, $2 максимум минут; недостающую модель скачивает сам
  local m="$1" left=$(( $2 * 2 ))
  if ! curl -s -m 5 "$OLLAMA/api/tags" | grep -q "\"name\":\"$m\"" && command -v ollama >/dev/null 2>&1 \
     && ! pgrep -f "ollama pull $m" >/dev/null 2>&1; then
    say "Модели $m нет — скачиваю (ollama pull $m)"
    ollama pull "$m" >> data/benchmark/ollama_pull.log 2>&1 || say "ollama pull $m завершился с ошибкой"
  fi
  while [ $left -gt 0 ]; do
    if curl -s -m 5 "$OLLAMA/api/tags" | "$PY" -c "import sys,json; n=[x['name'] for x in json.load(sys.stdin).get('models',[])]; sys.exit(0 if '$m' in n or '$m:latest' in n else 1)" 2>/dev/null; then
      say "Модель $m доступна"; return 0; fi
    [ $(( left % 20 )) -eq 0 ] && say "Жду модель $m (сервер $OLLAMA)..."
    sleep 30; left=$(( left - 1 ))
  done
  return 1
}

probe() {  # проверка, что модель отвечает JSON; при отказе от параметра think — не передаём его
  local role="$1"
  if "$PY" - "$role" <<'PYEOF'
import sys
from src.benchmark.config import llm_config
from src.benchmark.llm import LLMClient
c = LLMClient(llm_config(sys.argv[1]), cache_dir=None, retries=1)
print(c.chat_json("Отвечай только JSON.", 'Верни {"ok": true}'))
PYEOF
  then return 0; fi
  say "Пробую без параметра think"
  export BENCH_LLM_THINK=omit
  "$PY" - "$role" <<'PYEOF'
import sys
from src.benchmark.config import llm_config
from src.benchmark.llm import LLMClient
c = LLMClient(llm_config(sys.argv[1]), cache_dir=None, retries=1)
print(c.chat_json("Отвечай только JSON.", 'Верни {"ok": true}'))
PYEOF
}

step() { say "== $*"; local s=$(date +%s); "$@"; local rc=$?; say "   код $rc, $(( $(date +%s) - s )) с"; return $rc; }

wait_model "$BENCH_GEN_MODEL" 180 || fail "модель $BENCH_GEN_MODEL не найдена в Ollama за 3 часа"
probe gen || fail "генератор $BENCH_GEN_MODEL не отвечает JSON"
[ -s data/benchmark/work/seeds.jsonl ] || step "$PY" -m src.benchmark seeds || fail "seeds"

# Убрать кандидатов фейковой модели, оставшихся от отладки (иначе они попали бы в проверку).
"$PY" - <<'PYEOF'
import json, pathlib
for name in ("candidates.jsonl", "verified.jsonl"):
    p = pathlib.Path("data/benchmark/work") / name
    if p.exists():
        rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        keep = [r for r in rows if (r.get("generation") or {}).get("model") != "fake"]
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
        print(f"{name}: убрано фейковых {len(rows) - len(keep)}")
PYEOF

# Раунды «генерация → проверка до квоты». Внутри раунда сначала вся генерация (в памяти одна модель),
# затем вся проверка. Каждая страта проверяется в порядке отбора build и останавливается, когда прошедших
# стало квота + 5 %. Следующий раунд догенерирует только страты, где примеров не хватило.
W="${BENCH_WORKERS:-2}"; MARGIN="${BENCH_MARGIN:-0.05}"
DATASETS="multihop scope factual retrieval hallucination"
verify_round() {  # $@ — наборы
  wait_model "$BENCH_VERIFY_MODEL" 240 || fail "рецензент $BENCH_VERIFY_MODEL не найден"
  probe verify || fail "рецензент $BENCH_VERIFY_MODEL не отвечает JSON"
  for ds in "$@"; do
    step "$PY" -m src.benchmark verify --datasets "$ds" --workers "$W" --until-quota "$MARGIN" || fail "проверка $ds"
  done
}
# Раунд 1: квота × 1.0 (multihop — все сиды: у него большой отсев).
for ds in $DATASETS; do
  OS=1.0; [ "$ds" = multihop ] && OS=10
  step "$PY" -m src.benchmark generate --datasets "$ds" --workers "$W" --oversample "$OS" || fail "генерация $ds"
done
verify_round $DATASETS
step "$PY" -m src.benchmark build --draft || fail "сборка"
# Раунды догенерации только недостающих страт.
for OS in 1.35 1.8; do
  SHORT=$("$PY" -m src.benchmark shortfalls --strata)
  [ -z "$SHORT" ] && break
  say "Не хватает примеров: $SHORT — догенерация с запасом $OS"
  step "$PY" -m src.benchmark generate --strata "$SHORT" --workers "$W" --oversample "$OS" || fail "догенерация"
  verify_round $(echo "$SHORT" | tr ',' '\n' | cut -d/ -f1 | sort -u)
  step "$PY" -m src.benchmark build --draft || fail "сборка"
done
step "$PY" -m src.benchmark examples -n 6
step "$PY" -m src.benchmark review-export

# Контрольные прогоны пайплайна оценки (не участники сравнения), только dev.
for a in OracleAssistant:ref-oracle AbstainAssistant:ref-abstain; do
  step "$PY" -m src.benchmark run --assistant "src.benchmark.reference_assistants:${a%%:*}" --id "${a##*:}" \
       --run-id "night-${a##*:}" --no-faithfulness || say "прогон ${a##*:} завершился с ошибкой"
done
# BM25 возвращает кусок текста, а не ответ: оцениваем только поиск, без судьи.
step "$PY" -m src.benchmark run --assistant src.benchmark.reference_assistants:BM25SmokeAssistant --id ref-bm25-smoke \
     --run-id night-ref-bm25-smoke --no-judge || say "прогон ref-bm25-smoke завершился с ошибкой"
step "$PY" -m src.benchmark summarize --split dev

for f in data/benchmark/work/_FAKE_DATA_README.txt data/benchmark/v1/_FAKE_DATA_README.txt; do
  [ -f "$f" ] && printf 'НЕАКТУАЛЬНО: файлы в этой папке перезаписаны реальным ночным прогоном %s.\nСм. data/benchmark/night_run_status.md. Этот файл можно удалить.\n' "$(ts)" > "$f"
done

"$PY" - <<'PYEOF' > "$STATUS"
import json
from collections import Counter
from pathlib import Path
w = Path("data/benchmark/work"); m = json.loads(Path("data/benchmark/v1/manifest.json").read_text())
v = [json.loads(l) for l in (w / "verified.jsonl").open(encoding="utf-8")]
print("# Ночной прогон блока 2\n")
print(f"Завершён: {m['built_at']}. Релиз ЧЕРНОВОЙ (--draft): эталоны прошли автопроверки и LLM-рецензию, ручной проверки ещё не было.\n")
print("| Набор | Примеров | dev / test |\n|---|---:|---|")
for ds, i in m["datasets"].items():
    print(f"| {ds} | {i['size']}/{i['target_size']} | {i['splits']} |")
print("\nСтатусы кандидатов:", dict(Counter(x["verification"]["status"] for x in v)))
print("\nНехватка по стратам:", m["shortfalls"] or "нет")
print("\nДальше: data/benchmark/work/review.csv (ручная проверка), examples_for_slides.md, experiments/results/summary.md")
PYEOF
say "Готово. Итог: $STATUS"
