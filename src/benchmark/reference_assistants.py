"""Контрольные «ассистенты» для проверки самого пайплайна оценки. Это не участники сравнения.

- OracleAssistant возвращает эталон и эталонные источники: метрики должны быть близки к максимуму.
- AbstainAssistant всегда отказывается: максимум на вопросах без ответа, ноль на остальных.
- BM25SmokeAssistant ищет чанки BM25 и отвечает началом первого чанка: проверка retrieval-метрик без LLM.
"""

from __future__ import annotations

from .bm25 import BM25
from .config import BENCH_RELEASE_DIR, DATASETS
from .corpus import Corpus, find_corpus_dir, read_jsonl


def _source(corpus: Corpus, chunk_id: str, rank: int) -> dict:
    c = corpus.chunks[chunk_id]
    return {
        "chunk_id": chunk_id,
        "document_id": c["document_id"],
        "page_start": c["page_start"],
        "page_end": c["page_end"],
        "source_url": f"{c['source_url']}#page={c['page_start']}",
        "rank": rank,
    }


class OracleAssistant:
    uses_retrieval = True

    def __init__(self, release_dir=BENCH_RELEASE_DIR, corpus_dir=None):
        self.corpus = Corpus(find_corpus_dir(corpus_dir))
        self.by_question = {}
        for ds in DATASETS:
            for split in ("dev", "test"):
                path = release_dir / ds / f"{split}.jsonl"
                if path.exists():
                    for ex in read_jsonl(path):
                        self.by_question[ex["question"]] = ex

    def describe(self):
        return {"name": "oracle", "purpose": "pipeline sanity check"}

    def answer(self, question: str, *, top_k: int = 5):
        ex = self.by_question.get(question)
        if not ex or not ex["answerable"]:
            note = (ex or {}).get("correct_fact")
            text = f"Предпосылка вопроса неверна: {note}" if note else "В документах нет ответа на этот вопрос."
            return {"answer": text, "status": "answered" if note else "abstained", "sources": [], "citations": []}
        sources = []
        for ev in ex["evidence"]:
            cid = ev.get("chunk_id") or self.corpus.chunks_by_unit[ev["unit_id"]][0]
            sources.append(_source(self.corpus, cid, len(sources) + 1))
        return {"answer": ex["reference_answer"], "status": "answered", "sources": sources[:top_k],
                "citations": [s["chunk_id"] for s in sources[:top_k]]}


class AbstainAssistant:
    uses_retrieval = False

    def describe(self):
        return {"name": "always-abstain", "purpose": "pipeline sanity check"}

    def answer(self, question: str, *, top_k: int = 5):
        return {"answer": "В документах нет ответа на этот вопрос.", "status": "abstained",
                "sources": [], "citations": []}


class BM25SmokeAssistant:
    uses_retrieval = True

    def __init__(self, corpus_dir=None):
        self.corpus = Corpus(find_corpus_dir(corpus_dir))
        self.index = BM25([(cid, c["text"]) for cid, c in self.corpus.chunks.items()])

    def describe(self):
        return {"name": "bm25-smoke", "retriever": "BM25 (stems)", "generator": None}

    def answer(self, question: str, *, top_k: int = 5):
        hits = self.index.search(question, top_k)
        sources = [_source(self.corpus, cid, i) for i, (cid, _) in enumerate(hits, 1)]
        text = self.corpus.chunks[hits[0][0]]["text"][:500] if hits else ""
        return {"answer": text, "status": "answered" if hits else "abstained", "sources": sources,
                "citations": [s["chunk_id"] for s in sources[:1]]}
