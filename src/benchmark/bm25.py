"""Небольшой BM25 по основам слов: подбор пар фрагментов и проверка вопросов без ответа."""

from __future__ import annotations

import math
from collections import Counter

from .text import stems


class BM25:
    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        """docs: список (id, текст)."""
        self.ids = [d[0] for d in docs]
        self.tfs = [Counter(stems(text)) for _, text in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def score_terms(self, terms: list[str]) -> list[float]:
        scores = [0.0] * len(self.ids)
        q = Counter(terms)
        for i, tf in enumerate(self.tfs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
            for t, qn in q.items():
                f = tf.get(t)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + norm)
            scores[i] = s
        return scores

    def search(self, query: str, k: int = 10, *, exclude: set[str] | None = None) -> list[tuple[str, float]]:
        scores = self.score_terms(stems(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if exclude and self.ids[i] in exclude:
                continue
            out.append((self.ids[i], scores[i]))
            if len(out) >= k:
                break
        return out

    def top_terms(self, text: str, n: int = 25) -> list[str]:
        """Характерные основы текста по tf-idf: запрос для поиска похожих фрагментов."""
        tf = Counter(stems(text))
        ranked = sorted(tf, key=lambda t: -(tf[t] * self.idf.get(t, 0.0)))
        return [t for t in ranked if not t.isdigit()][:n]
