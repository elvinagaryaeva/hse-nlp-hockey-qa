"""Пути, параметры наборов и настройки LLM."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_VERSION = "v1"

DATA_DIR = ROOT / "data"
EXPERIMENTS_DIR = ROOT / "experiments"
# Пути можно переопределить переменными окружения (тесты, параллельные эксперименты).
BENCH_WORK_DIR = Path(os.environ.get("BENCH_WORK_DIR", DATA_DIR / "benchmark" / "work"))  # кандидаты, ревью
BENCH_RELEASE_DIR = Path(os.environ.get("BENCH_RELEASE_DIR", DATA_DIR / "benchmark" / BENCHMARK_VERSION))
RUNS_DIR = Path(os.environ.get("BENCH_RUNS_DIR", EXPERIMENTS_DIR / "runs"))
RESULTS_DIR = Path(os.environ.get("BENCH_RESULTS_DIR", EXPERIMENTS_DIR / "results"))
LLM_CACHE_DIR = Path(os.environ.get("BENCH_LLM_CACHE_DIR", EXPERIMENTS_DIR / "cache" / "llm"))

SEED = 20261209


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    title: str
    target_size: int
    dev_size: int
    # Квоты по стратам (тип вопроса или документ). Сумма = target_size.
    quotas: dict[str, int] = field(default_factory=dict)
    # Во сколько раз генерировать больше кандидатов, чем нужно в итоге.
    oversample: float = 1.6


DATASETS: dict[str, DatasetSpec] = {
    "factual": DatasetSpec(
        "factual",
        "Фактологическая точность",
        100,
        30,
        {"iihf-rules": 45, "khl-sport": 25, "khl-disciplinary": 20, "khl-terms": 10},
    ),
    "retrieval": DatasetSpec(
        "retrieval",
        "Качество поиска",
        100,
        30,
        {"iihf-rules": 45, "khl-sport": 25, "khl-disciplinary": 20, "khl-terms": 10},
    ),
    "hallucination": DatasetSpec(
        "hallucination",
        "Галлюцинации и корректные отказы",
        100,
        30,
        {
            "near_miss": 20,
            "out_of_scope": 15,
            "false_premise": 20,
            "nonexistent_reference": 15,
            "answerable_control": 30,
        },
    ),
    # multihop: после правила single_question проверку прошли ~18 % кандидатов (qwen3:14b склеивает
    # два вопроса через «и»); все 317 сидов израсходованы, поэтому квоты = число прошедших (решение 2026-12-02).
    "multihop": DatasetSpec(
        "multihop",
        "Многошаговые вопросы",
        57,
        17,
        {"cross_reference": 21, "term_usage": 9, "same_document": 27},
        oversample=1.8,
    ),
    "scope": DatasetSpec(
        "scope",
        "Область действия: ИИХФ или КХЛ",
        100,
        30,
        {"iihf_specific": 30, "khl_specific": 30, "comparison": 40},
        oversample=1.8,
    ),
}

# Типы записей, из которых берутся сиды для вопросов.
CONTENT_KINDS = {"rule", "article", "definition"}


def load_dotenv(path: Path | None = None) -> None:
    """Минимальный разбор .env без внешних зависимостей. Существующие переменные не перезаписывает."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str
    temperature: float = 0.0
    seed: int = SEED
    timeout_s: float = 600.0
    max_tokens: int = 2048
    api: str = "ollama"  # ollama — нативный /api/chat; openai — /v1/chat/completions
    num_ctx: int = 8192  # только для ollama: окно контекста модели
    think: bool | None = False  # только для ollama: False отключает «размышления», None — не передавать

    def public(self) -> dict:
        return {
            "api": self.api,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "num_ctx": self.num_ctx if self.api == "ollama" else None,
            "think": self.think if self.api == "ollama" else None,
        }


def llm_config(role: str, model: str | None = None, temperature: float | None = None) -> LLMConfig:
    """role: 'gen' (генерация), 'verify' (проверка эталонов) или 'judge' (оценка ответов)."""
    load_dotenv()
    env_model = {
        "gen": os.environ.get("BENCH_GEN_MODEL"),
        "verify": os.environ.get("BENCH_VERIFY_MODEL") or os.environ.get("BENCH_JUDGE_MODEL"),
        "judge": os.environ.get("BENCH_JUDGE_MODEL"),
    }[role]
    chosen = model or env_model
    if not chosen:
        raise SystemExit(
            f"Не задана модель для роли '{role}'. Укажите --model или переменную "
            "BENCH_GEN_MODEL / BENCH_VERIFY_MODEL / BENCH_JUDGE_MODEL в .env."
        )
    default_temp = {"gen": 0.7, "verify": 0.0, "judge": 0.0}[role]
    api = os.environ.get("BENCH_LLM_API", "ollama").lower()
    if api not in ("ollama", "openai"):
        raise SystemExit("BENCH_LLM_API должен быть ollama или openai")
    default_url = "http://localhost:11434" if api == "ollama" else "http://localhost:11434/v1"
    think_env = os.environ.get("BENCH_LLM_THINK", "false").strip().lower()
    think = None if think_env in ("", "none", "omit") else think_env in ("1", "true", "yes")
    return LLMConfig(
        base_url=os.environ.get("BENCH_LLM_BASE_URL", default_url).rstrip("/"),
        model=chosen,
        api_key=os.environ.get("BENCH_LLM_API_KEY", "ollama"),
        temperature=default_temp if temperature is None else temperature,
        timeout_s=float(os.environ.get("BENCH_LLM_TIMEOUT_S", "600")),
        max_tokens=int(os.environ.get("BENCH_LLM_MAX_TOKENS", "2048")),
        api=api,
        num_ctx=int(os.environ.get("BENCH_LLM_NUM_CTX", "8192")),
        think=think,
    )
