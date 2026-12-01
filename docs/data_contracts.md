# Контракты данных

Версия 1. Корпус публикуется как UTF-8 JSONL, одна запись на строку. Идентификаторы устойчивы для неизменной редакции и конфигурации обработки. `page_start` и `page_end` — физические страницы PDF, с единицы, включительно. `printed_pages` — объект с ключами физических страниц и подтверждёнными строковыми обозначениями печатных. Неизвестные обозначения отсутствуют. `section` и `article` допускают null. `source_url` указывает на PDF, а для цитаты добавляется якорь `#page=N`. Приложение показывает физический номер отдельно, поскольку поддержка якоря зависит от просмотрщика.

## Корпус и чанки

Общие обязательные поля: `document_id`, `document_title`, `organization` (`IIHF` или `KHL`), `document_version`, `section`, `article`, `page_start`, `page_end`, `printed_pages`, `text`, `source_url`. Структурированная запись добавляет `unit_id`, `kind` и `pages` (физические страницы с текстом записи). Чанк добавляет `chunk_id`, `unit_id` и `pages`. Для привязки каждого фрагмента у структурированной записи есть `blocks` со списком объектов `{page, text}`.

Синтетическая запись корпуса:

```json
{"unit_id":"example:u0001","kind":"article","document_id":"example","document_title":"Учебный пример","organization":"KHL","document_version":"demo","section":"I","article":"1","page_start":2,"page_end":2,"pages":[2],"printed_pages":{"2":"1"},"text":"Демонстрационная строка.","source_url":"https://example.org/example.pdf","blocks":[{"page":2,"text":"Демонстрационная строка."}]}
```

Чанк с этими же метаданными, `unit_id` и `text` получает `"chunk_id":"example:u0001:c001"`. Поле `blocks` требуется только для структурированных записей.

## Набор вопросов — предложение блокам 2–4

```json
{"dataset_id":"retrieval","example_id":"retrieval-001","split":"dev","question":"Где находится учебный пример?","answerable":true,"reference_answer":"На второй физической странице.","evidence":[{"document_id":"example","page_start":2,"page_end":2,"unit_id":"example:u0001"}]}
```

Для отсутствующего ответа используйте `answerable=false`, `reference_answer=null`, `evidence=[]`. Сохраняйте границы `dev`/`test` для всех пяти наборов. Поиск можно оценивать по документу и диапазону страниц, чтобы смена параметров чанкинга не ломала эталоны.

## Ассистент и оценка — предложение блокам 2–4

Python: `answer(question: str, *, top_k: int = 5) -> Answer`. `sources` содержит упорядоченные результаты retrieval, `citations` — ссылки на использованное подмножество по chunk_id. У LLM-бейзлайнов оба массива пусты. `status` принимает `answered` или `abstained`. Ошибки исполнения сохраняйте отдельно в протоколе запуска.

```json
{"answer":"На второй физической странице.","status":"answered","sources":[{"chunk_id":"example:u0001:c001","document_id":"example","page_start":2,"page_end":2,"source_url":"https://example.org/example.pdf#page=2","rank":1}],"citations":["example:u0001:c001"]}
```

```json
{"run_id":"run-demo","assistant_id":"bm25","dataset_id":"retrieval","example_id":"retrieval-001","split":"dev","latency_ms":25,"metrics":{"recall_at_5":1.0},"error":null}
```

На каждый запуск сохраните конфигурацию модели и промпта, версии корпуса и бенчмарка, конфигурацию судьи при использовании. Сводка агрегирует результаты по `assistant_id × dataset_id`, с размером выборки и числом ошибок.

## Диагностика корпуса

`positioned_pages.jsonl` содержит `{document_id, page, source_url, text}` для выборочных сложных страниц. `quality.json` содержит количество страниц, записей и чанков, распределение длин, проверку дублей и результаты сверки словаря. Записи `definition` в структурированном корпусе дополнительно включают `aliases`, `abbr`, `amendments` и `legacy_chunk_id`. Значения `section` и `article` интерпретируются вместе с `document_id`, так как в приложениях нумерация может начинаться заново.
