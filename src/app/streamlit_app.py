"""
Streamlit-приложение блока 4: демо-ассистент + сводная таблица бенчмарка.
Запуск из корня репозитория:
    streamlit run src/app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# чтобы `src` импортировался, даже если streamlit запущен не из корня
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.assistants import REGISTRY, create_assistant
from src.benchmark.llm import LLMError
from dotenv import load_dotenv
load_dotenv()

RESULTS_CSV = ROOT / "experiments" / "results" / "summary_long.csv"
EXAMPLES_MD = ROOT / "data" / "benchmark" / "work" / "examples_for_slides.md"

ASSISTANT_LABELS = {
    "bm25": "BM25 (лексический поиск)",
    "dense": "Dense (E5-эмбеддинги)",
    "hybrid": "Hybrid (BM25 + Dense)",
    "rerank": "Rerank (hybrid + LLM-ранжирование)",
    "routed": "Routed (выбор стратегии по вопросу)",
    "llm-small": "LLM baseline small (без retrieval)",
    "llm-large": "LLM baseline large (без retrieval)",
}

DATASET_LABELS = {
    "factual": "Factual — фактологическая точность",
    "retrieval": "Retrieval — качество поиска",
    "hallucination": "Hallucination — отказ / ложные предпосылки",
    "multihop": "Multihop — два фрагмента",
    "scope": "Scope — ИИХФ vs КХЛ",
}


@st.cache_resource(show_spinner="Загружаю ассистента и индекс…")
def get_assistant(name: str):
    """Кэшируем тяжёлый объект: индекс и клиент LLM создаются один раз."""
    return create_assistant(name)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        st.caption("Источники не использовались (LLM baseline без retrieval).")
        return
    df = pd.DataFrame(sources)
    cols = [
        "rank",
        "document_title",
        "document_version",
        "page_start",
        "page_end",
        "chunk_id",
        "source_url",
    ]
    cols = [c for c in cols if c in df.columns]
    st.dataframe(
        df[cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "source_url": st.column_config.LinkColumn("Ссылка", display_text="PDF"),
        },
    )


def render_answer(result: dict) -> None:
    status = result.get("status", "answered")
    if status == "answered":
        st.success("✅ answered")
    else:
        st.warning("🟡 abstained — ассистент отказался отвечать")

    st.markdown("**Ответ**")
    st.write(result.get("answer", ""))

    citations = result.get("citations") or []
    if citations:
        st.markdown("**Цитаты (chunk_id)**")
        st.code("\n".join(citations), language=None)

    with st.expander("Показать найденные источники", expanded=True):
        render_sources(result.get("sources") or [])


def chat_tab() -> None:
    st.header("💬 Демо-ассистент")

    # --- Блок управления (сверху) ---
    col_left, col_right, col_btn = st.columns([2, 2, 1])
    with col_left:
        assistant_key = st.selectbox(
            "Ассистент",
            options=list(REGISTRY.keys()),
            format_func=lambda k: ASSISTANT_LABELS.get(k, k),
            key="chat_assistant_key"
        )
    with col_right:
        top_k = st.slider("top_k", min_value=1, max_value=10, value=5, key="chat_top_k")
    with col_btn:
        st.write("") # выравнивание
        st.write("")
        if st.button("Очистить историю", use_container_width=True):
            st.session_state.history = [] # <-- Изменили название переменной
            st.rerun()

    # Инициализация истории чата (теперь это список пар "вопрос-ответ")
    if "history" not in st.session_state:
        st.session_state.history = []

    # --- Поле ввода (всегда сверху, отправляется по Enter) ---
    with st.form(key="chat_form", clear_on_submit=True):
        col_input, col_submit = st.columns([5, 1])
        with col_input:
            question = st.text_input(
                "Задайте вопрос по правилам хоккея:",
                placeholder="Например: Какое наказание предусмотрено за удар коленом в голову?",
                label_visibility="collapsed"
            )
        with col_submit:
            submit_button = st.form_submit_button("Ответить", use_container_width=True)

    # --- Логика обработки вопроса ---
    if submit_button and question.strip():
        # Создаем "ход диалога"
        turn = {
            "question": question.strip(),
            "assistant_name": assistant_key,
            "result": None,
            "error": None
        }
        
        with st.spinner(f"Ассистент '{ASSISTANT_LABELS.get(assistant_key, assistant_key)}' ищет и генерирует ответ…"):
            try:
                assistant = get_assistant(assistant_key)
                turn["result"] = assistant.answer(question.strip(), top_k=top_k)
            except LLMError as e:
                turn["error"] = f"Ошибка LLM: {e}"
            except Exception as e:
                turn["error"] = f"Непредвиденная ошибка: {e}"
        
        # Сохраняем весь ход в историю
        st.session_state.history.append(turn)
        st.rerun() # перерисовываем страницу

    st.divider()

    # --- Отрисовка истории (новые сверху) ---
    # Переворачиваем список ходов, чтобы новые были вверху
    for turn in reversed(st.session_state.history):
        # 1. Сначала всегда рисуем ВОПРОС
        with st.chat_message("user"):
            st.write(turn["question"])
            
        # 2. Затем всегда рисуем ОТВЕТ
        with st.chat_message("assistant"):
            if turn["error"]:
                st.error(turn["error"])
            else:
                display_name = ASSISTANT_LABELS.get(turn["assistant_name"], turn["assistant_name"])
                st.caption(f"🤖 Отвечал ассистент: **{display_name}**")
                render_answer(turn["result"])


@st.cache_data(show_spinner=False)
def load_summary() -> pd.DataFrame | None:
    if not RESULTS_CSV.exists():
        return None
    return pd.read_csv(RESULTS_CSV)


def bench_tab() -> None:
    st.header("📊 Бенчмарк: сводная таблица")

    df = load_summary()
    if df is None:
        st.info(
            "`experiments/results/summary_long.csv` ещё не создан.\n\n"
            "Запустите финальные прогоны и сводку:\n"
            "```bash\n"
            "bash scripts/run_final_all.sh\n"
            "```"
        )
        return

    split = st.radio("Сплит", options=["test", "dev"], horizontal=True, index=0)
    sub = df[df["split"] == split].copy()
    if sub.empty:
        st.warning(f"В summary_long.csv нет строк для split = {split!r}.")
        return

    dataset_ids = [d for d in DATASET_LABELS if d in set(sub["dataset_id"])]
    if not dataset_ids:
        st.warning("Не найдено ни одного известного dataset_id.")
        return

    dataset_id = st.selectbox(
        "Набор",
        options=dataset_ids,
        format_func=lambda d: DATASET_LABELS.get(d, d),
    )
    ds_df = sub[sub["dataset_id"] == dataset_id]

    pivot = ds_df.pivot_table(
        index="assistant_id",
        columns="metric",
        values="value",
        aggfunc="first",
    )
    if pivot.empty:
        st.warning("Не удалось собрать матрицу метрик для выбранного набора.")
        return

    st.subheader(f"{DATASET_LABELS.get(dataset_id, dataset_id)} · split={split}")
    st.dataframe(
        pivot.style.format("{:.3f}", na_rep="—").background_gradient(
            axis=None, cmap="RdYlGn"
        ),
        use_container_width=True,
    )

    st.caption(
        "Строки — ассистенты, столбцы — метрики. Прочерк «—» означает, что метрика "
        "не применима (например, retrieval-метрики у LLM-бейзлайнов)."
    )

    with st.expander("Сырые строки summary_long.csv"):
        st.dataframe(ds_df, use_container_width=True, hide_index=True)

    if st.button("Перечитать summary_long.csv"):
        load_summary.clear()
        st.rerun()


def examples_tab() -> None:
    st.header("🧪 Примеры хороших и плохих вопросов")
    if not EXAMPLES_MD.exists():
        st.info(
            "Файл `data/benchmark/work/examples_for_slides.md` не найден. "
            "Он появляется после распаковки `benchmark-v1-release.zip`."
        )
        return
    st.markdown(EXAMPLES_MD.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(
        page_title="Hockey QA — демо и бенчмарк",
        page_icon="🏒",
        layout="wide",
    )
    st.title("🏒 Hockey Rules QA")
    st.caption(
        "QA по книге правил ИИХФ и регламентам КХЛ. "
    )

    tab_chat, tab_bench, tab_examples = st.tabs(
        ["💬 Демо-ассистент", "📊 Бенчмарк", "🧪 Примеры вопросов"]
    )
    with tab_chat:
        chat_tab()
    with tab_bench:
        bench_tab()
    with tab_examples:
        examples_tab()


if __name__ == "__main__":
    main()