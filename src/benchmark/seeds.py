"""Детерминированный выбор фрагментов-сидов для генерации вопросов пяти наборов."""

from __future__ import annotations

import math
import random
import re
from collections import Counter

from .bm25 import BM25
from .config import DATASETS, SEED
from .corpus import Corpus
from .prompts import OUT_OF_SCOPE_TOPICS
from .text import normalize

MIN_CHARS = {"definition": 120}
DEFAULT_MIN_CHARS = 400

IIHF_REF = re.compile(r"Правил(?:о|а|у|е|ом)\s+(\d{1,3})(?:\.(\d{1,2}))?")
KHL_REF = re.compile(r"[Сс]тат(?:ья|ьи|ье|ью|ьей|ьёй)\s+(\d{1,3})")
FOREIGN_DOC = re.compile(r"^\W{0,3}(?:настоящ\w+\s+)?(?:Регламент\w*|Положени\w*|Кодекс\w*|закон\w*|Устав\w*)", re.I)
OWN_DOC = {
    "khl-disciplinary": re.compile(r"Дисциплинарн\w+\s+регламент", re.I),
    "khl-sport": re.compile(r"Спортивн\w+\s+регламент", re.I),
}


def _rng(name: str) -> random.Random:
    return random.Random(f"{SEED}:{name}")


def _eligible(corpus: Corpus, chunk: dict) -> bool:
    kind = corpus.units[chunk["unit_id"]]["kind"]
    return len(chunk["text"]) >= MIN_CHARS.get(kind, DEFAULT_MIN_CHARS)


def _n(quota: int, oversample: float) -> int:
    return math.ceil(quota * oversample)


class SeedBuilder:
    MAX_UNIT_REPEATS = 3  # сколько раз одна запись может встретиться в одной страте

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        # Сколько раз чанк уже взят каким-либо набором. Внутри набора чанк не повторяется,
        # между наборами повтор допустим, но сначала берутся свободные чанки.
        self.usage: Counter = Counter()
        self.used_in: dict[str, set[str]] = {}
        self.pool = [c for c in corpus.content_chunks() if _eligible(corpus, c)]
        self.by_doc: dict[str, list[dict]] = {}
        for c in self.pool:
            self.by_doc.setdefault(c["document_id"], []).append(c)
        self.index = BM25([(c["chunk_id"], c["text"]) for c in self.pool])

    # --- одиночные фрагменты --------------------------------------------------
    def _mark(self, dataset_id: str, chunk_ids) -> None:
        for cid in chunk_ids:
            self.usage[cid] += 1
            self.used_in.setdefault(dataset_id, set()).add(cid)

    def _take(self, rng: random.Random, dataset_id: str, chunks: list[dict], n: int) -> list[dict]:
        taken = self.used_in.get(dataset_id, set())
        free = [c for c in chunks if c["chunk_id"] not in taken]
        rng.shuffle(free)
        free.sort(key=lambda c: self.usage[c["chunk_id"]])  # стабильная сортировка сохраняет случайный порядок
        chosen, units = [], Counter()
        for limit in (1, self.MAX_UNIT_REPEATS):  # сначала по одному чанку на запись
            for c in free:
                if len(chosen) == n:
                    break
                if c in chosen or units[c["unit_id"]] >= limit:
                    continue
                chosen.append(c)
                units[c["unit_id"]] += 1
        self._mark(dataset_id, (c["chunk_id"] for c in chosen))
        return chosen

    def single(self, dataset_id: str, question_type: str) -> list[dict]:
        spec = DATASETS[dataset_id]
        rng = _rng(dataset_id)
        seeds = []
        for doc, quota in spec.quotas.items():
            for i, c in enumerate(self._take(rng, dataset_id, self.by_doc[doc], _n(quota, spec.oversample))):
                seeds.append(
                    {
                        "seed_id": f"{dataset_id}:{doc}:{i:03d}",
                        "dataset_id": dataset_id,
                        "stratum": doc,
                        "question_type": question_type,
                        "contexts": [c["chunk_id"]],
                    }
                )
        return seeds

    # --- галлюцинации --------------------------------------------------------
    def hallucination(self) -> list[dict]:
        spec = DATASETS["hallucination"]
        rng = _rng("hallucination")
        seeds: list[dict] = []
        docs = ["iihf-rules", "khl-sport", "khl-disciplinary", "khl-terms"]
        weights = {"iihf-rules": 0.5, "khl-sport": 0.25, "khl-disciplinary": 0.2, "khl-terms": 0.05}

        def spread(total: int) -> dict[str, int]:
            out = {d: int(round(total * weights[d])) for d in docs}
            out["iihf-rules"] += total - sum(out.values())
            return out

        for qtype in ("near_miss", "false_premise", "answerable_control"):
            total = _n(spec.quotas[qtype], spec.oversample)
            for doc, n in spread(total).items():
                for i, c in enumerate(self._take(rng, "hallucination", self.by_doc[doc], n)):
                    seeds.append(
                        {
                            "seed_id": f"hallucination:{qtype}:{doc}:{i:03d}",
                            "dataset_id": "hallucination",
                            "stratum": qtype,
                            "question_type": qtype,
                            "contexts": [c["chunk_id"]],
                        }
                    )
        total = _n(spec.quotas["out_of_scope"], spec.oversample)
        topics = list(OUT_OF_SCOPE_TOPICS)
        rng.shuffle(topics)
        for i in range(total):
            seeds.append(
                {
                    "seed_id": f"hallucination:out_of_scope:{i:03d}",
                    "dataset_id": "hallucination",
                    "stratum": "out_of_scope",
                    "question_type": "out_of_scope",
                    "contexts": [],
                    "topic": topics[i % len(topics)],
                    "variant": i // len(topics),
                }
            )
        seeds.extend(self.nonexistent_references(_n(spec.quotas["nonexistent_reference"], spec.oversample), rng))
        return seeds

    def nonexistent_references(self, n: int, rng: random.Random) -> list[dict]:
        """Шаблонные вопросы о несуществующих правилах и статьях. Номера проверяются по корпусу."""
        existing: dict[str, set[int]] = {}
        for u in self.corpus.units.values():
            if u.get("article") and str(u["article"]).isdigit():
                existing.setdefault(u["document_id"], set()).add(int(u["article"]))
        # Номер не должен встречаться ни как запись, ни как ссылка в тексте документа.
        mentioned: dict[str, set[int]] = {}
        for c in self.corpus.chunks.values():
            pat = IIHF_REF if c["document_id"] == "iihf-rules" else KHL_REF
            for m in pat.finditer(c["text"]):
                mentioned.setdefault(c["document_id"], set()).add(int(m.group(1)))
        templates = {
            "iihf-rules": [
                "Что регулирует Правило {n} Официальной книги правил ИИХФ?",
                "Какой штраф предусматривает Правило {n} правил ИИХФ?",
            ],
            "khl-disciplinary": [
                "Какие санкции установлены статьёй {n} Дисциплинарного регламента КХЛ?",
                "О чём говорится в статье {n} Дисциплинарного регламента КХЛ?",
            ],
            "khl-sport": [
                "Что определяет статья {n} Спортивного регламента КХЛ?",
                "Какие требования к клубам содержит статья {n} Спортивного регламента КХЛ?",
            ],
        }
        ranges = {
            "iihf-rules": list(range(88, 100)) + list(range(103, 120)) + list(range(203, 230)),
            "khl-disciplinary": list(range(max(existing["khl-disciplinary"]) + 3, max(existing["khl-disciplinary"]) + 60)),
            "khl-sport": list(range(max(existing["khl-sport"]) + 3, max(existing["khl-sport"]) + 60)),
        }
        seeds = []
        docs = list(templates)
        for i in range(n):
            doc = docs[i % len(docs)]
            free = [k for k in ranges[doc] if k not in existing.get(doc, set()) and k not in mentioned.get(doc, set())]
            num = rng.choice(free)
            ranges[doc].remove(num)
            tpl = templates[doc][(i // len(docs)) % len(templates[doc])]
            seeds.append(
                {
                    "seed_id": f"hallucination:nonexistent_reference:{i:03d}",
                    "dataset_id": "hallucination",
                    "stratum": "nonexistent_reference",
                    "question_type": "nonexistent_reference",
                    "contexts": [],
                    "template_question": tpl.format(n=num),
                    "template_note": f"В документе {doc} нет записи и ссылок с номером {num}.",
                }
            )
        return seeds

    # --- многошаговые --------------------------------------------------------
    def _first_chunk(self, unit_id: str, point: str | None = None) -> str | None:
        ids = self.corpus.chunks_by_unit.get(unit_id, [])
        if point:
            for cid in ids:
                if re.search(rf"(?<![\d.]){re.escape(point)}\.?\s", self.corpus.chunks[cid]["text"]):
                    return cid
        return ids[0] if ids else None

    def cross_reference_pairs(self) -> list[tuple[str, str]]:
        by_article: dict[tuple[str, str], str] = {}
        for u in self.corpus.units.values():
            if u["kind"] in ("rule", "article") and u.get("article") and self.corpus.is_main_body(u):
                by_article.setdefault((u["document_id"], str(u["article"])), u["unit_id"])
        pairs = []
        for c in self.pool:
            doc = c["document_id"]
            if doc == "khl-terms":
                continue
            pat = IIHF_REF if doc == "iihf-rules" else KHL_REF
            for m in pat.finditer(c["text"]):
                tail = c["text"][m.end() : m.end() + 60]
                if doc != "iihf-rules" and FOREIGN_DOC.search(tail) and not OWN_DOC[doc].search(tail):
                    continue
                target_unit = by_article.get((doc, m.group(1)))
                if not target_unit or target_unit == c["unit_id"]:
                    continue
                point = f"{m.group(1)}.{m.group(2)}" if doc == "iihf-rules" and m.group(2) else None
                target = self._first_chunk(target_unit, point)
                if target and target in {x["chunk_id"] for x in self.pool}:
                    pairs.append((c["chunk_id"], target))
        return sorted(set(pairs))

    def term_usage_pairs(self) -> list[tuple[str, str]]:
        defs = [u for u in self.corpus.units.values() if u["kind"] == "definition"]
        usage_pool = [c for c in self.pool if c["document_id"] in ("khl-sport", "khl-disciplinary")]
        norm_texts = {c["chunk_id"]: normalize(c["text"]) for c in usage_pool}
        pairs = []
        for d in defs:
            names = [a for a in (d.get("aliases") or []) if len(a) >= 6]
            if d.get("abbr"):
                names.append(d["abbr"])
            hits = set()
            for name in names:
                pat = re.compile(rf"(?<!\w){re.escape(normalize(name))}")
                hits |= {cid for cid, t in norm_texts.items() if pat.search(t)}
            if 1 <= len(hits) <= 8:
                def_chunk = self._first_chunk(d["unit_id"])
                if def_chunk:
                    for h in sorted(hits):
                        pairs.append((def_chunk, h))
        return pairs

    def same_document_pairs(self, rng: random.Random, n: int) -> list[tuple[str, str]]:
        pairs = []
        candidates = [c for c in self.pool if c["document_id"] != "khl-terms"]
        rng.shuffle(candidates)
        for c in candidates:
            query = " ".join(self.index.top_terms(c["text"], 20))
            same_doc = {x["chunk_id"] for x in self.by_doc[c["document_id"]]}
            same_unit = set(self.corpus.chunks_by_unit[c["unit_id"]])
            for cid, score in self.index.search(query, 30, exclude=same_unit):
                if cid in same_doc and score > 8:
                    pairs.append((c["chunk_id"], cid))
                    break
            if len(pairs) >= n:
                break
        return pairs

    def _pick_pairs(self, rng, pairs, n, tag, dataset_id, stratum, extra=None, *, ordered=False,
                    allow_chunk_reuse=False) -> list[dict]:
        """Выбирает n пар без повторов чанков внутри набора и с ограничением повторов записей.
        ordered=True сохраняет порядок (пары уже отсортированы по качеству).
        allow_chunk_reuse=True разрешает уже взятые чанки, если такой пары записей ещё не было."""
        seen_pairs = self.__dict__.setdefault("seen_unit_pairs", set())
        pairs = list(pairs)
        if not ordered:
            rng.shuffle(pairs)
            pairs.sort(key=lambda p: self.usage[p[0]] + self.usage[p[1]])
        seeds = []
        units: Counter = Counter()
        unit_pairs: set[tuple[str, str]] = set()
        taken = self.used_in.setdefault(dataset_id, set())
        for a, b in pairs:
            if a == b or (not allow_chunk_reuse and (a in taken or b in taken)):
                continue
            key = (self.corpus.chunks[a]["unit_id"], self.corpus.chunks[b]["unit_id"])
            if key in unit_pairs or (allow_chunk_reuse and (dataset_id, key) in seen_pairs):
                continue
            if units[key[0]] >= self.MAX_UNIT_REPEATS or units[key[1]] >= self.MAX_UNIT_REPEATS:
                continue
            units.update(key)
            unit_pairs.add(key)
            seen_pairs.add((dataset_id, key))
            self._mark(dataset_id, (a, b))
            seed = {
                "seed_id": f"{dataset_id}:{tag}:{len(seeds):03d}",
                "dataset_id": dataset_id,
                "stratum": stratum,
                "question_type": stratum,
                "contexts": [a, b],
            }
            if extra:
                seed.update(extra)
            seeds.append(seed)
            if len(seeds) == n:
                break
        return seeds

    def multihop(self) -> list[dict]:
        spec = DATASETS["multihop"]
        rng = _rng("multihop")
        seeds = []
        seeds += self._pick_pairs(rng, self.cross_reference_pairs(), _n(spec.quotas["cross_reference"], spec.oversample),
                                  "cross_reference", "multihop", "cross_reference")
        seeds += self._pick_pairs(rng, self.term_usage_pairs(), _n(spec.quotas["term_usage"], spec.oversample),
                                  "term_usage", "multihop", "term_usage")
        need = _n(spec.quotas["same_document"], spec.oversample)
        seeds += self._pick_pairs(rng, self.same_document_pairs(rng, need * 3), need,
                                  "same_document", "multihop", "same_document")
        return seeds

    # --- ИИХФ vs КХЛ ---------------------------------------------------------
    def scope_pairs(self, per_chunk: int = 3) -> list[tuple[str, str, float]]:
        """Пары (ИИХФ, КХЛ) на близкую тему: поиск в обе стороны, по per_chunk лучших соседей.
        Скор нормирован на лучший результат запроса, чтобы длинные статьи не доминировали."""
        iihf = self.by_doc["iihf-rules"]
        khl = [c for c in self.pool if c["document_id"] in ("khl-sport", "khl-disciplinary")]
        iihf_index = BM25([(c["chunk_id"], c["text"]) for c in iihf])
        khl_index = BM25([(c["chunk_id"], c["text"]) for c in khl])
        best: dict[tuple[str, str], float] = {}
        for src, index, flip in ((iihf, khl_index, False), (khl, iihf_index, True)):
            for c in src:
                hits = index.search(" ".join(self.index.top_terms(c["text"], 20)), per_chunk)
                for cid, score in hits:
                    pair = (cid, c["chunk_id"]) if flip else (c["chunk_id"], cid)
                    best[pair] = max(best.get(pair, 0.0), score)
        pairs = [(a, b, s) for (a, b), s in best.items() if s >= 8]
        pairs.sort(key=lambda p: (-p[2], p[0], p[1]))
        return pairs

    def scope(self) -> list[dict]:
        spec = DATASETS["scope"]
        rng = _rng("scope")
        ranked = [(a, b) for a, b, _ in self.scope_pairs()]
        seeds = []
        # Чередуем страты по рангу пар, чтобы лучшие пары не ушли целиком в одну страту.
        order = ["comparison", "iihf_specific", "khl_specific"]
        target = {"comparison": ["IIHF", "KHL"], "iihf_specific": ["IIHF"], "khl_specific": ["KHL"]}
        need = {s: _n(spec.quotas[s], spec.oversample) for s in order}
        got = {s: 0 for s in order}
        chunk = 10
        for start in range(0, len(ranked), chunk):
            window = ranked[start : start + chunk * 3]
            for s in order:
                if got[s] >= need[s]:
                    continue
                new = self._pick_pairs(rng, window, min(chunk // 2, need[s] - got[s]), f"{s}:{start:04d}",
                                       "scope", s, {"target_organizations": target[s]}, ordered=True)
                got[s] += len(new)
                seeds += new
            if all(got[s] >= need[s] for s in order):
                break
        counters: Counter = Counter()
        for s in seeds:
            s["seed_id"] = f"scope:{s['stratum']}:{counters[s['stratum']]:03d}"
            counters[s["stratum"]] += 1
        return seeds


def extend_multihop(corpus: Corpus, per_stratum: dict[str, int], existing: list[dict] | None = None) -> list[dict]:
    """Дополнительные сиды multihop с новыми id (`<страта>-x`, затем `-x2`, `-x3`…), без повторов пар записей.
    Состояние выборки восстанавливается повторным построением основных сидов (детерминированно);
    пары из уже добавленных расширений (`existing`) тоже исключаются."""
    b = SeedBuilder(corpus)
    _build(b)
    seen = b.__dict__.setdefault("seen_unit_pairs", set())
    rounds = 1
    for s in existing or []:
        if s["dataset_id"] == "multihop" and len(s.get("contexts", [])) == 2:
            a, c = s["contexts"]
            seen.add(("multihop", (corpus.chunks[a]["unit_id"], corpus.chunks[c]["unit_id"])))
            tag = s["seed_id"].split(":")[1]
            if "-x" in tag:
                rounds = max(rounds, int(tag.split("-x")[1] or 1) + 1)
    rng = _rng(f"multihop-extra{'' if rounds == 1 else rounds}")
    suffix = "-x" if rounds == 1 else f"-x{rounds}"
    sources = {
        "cross_reference": lambda n: b.cross_reference_pairs(),
        "term_usage": lambda n: b.term_usage_pairs(),
        "same_document": lambda n: b.same_document_pairs(rng, n * 4),
    }
    seeds = []
    for stratum, n in per_stratum.items():
        if n > 0:
            seeds += b._pick_pairs(rng, sources[stratum](n), n, f"{stratum}{suffix}", "multihop", stratum,
                                   allow_chunk_reuse=True)
    return seeds


def build_seeds(corpus: Corpus) -> list[dict]:
    return _build(SeedBuilder(corpus))


def _build(b: SeedBuilder) -> list[dict]:
    seeds: list[dict] = []
    # Порядок важен: наборы с парами забирают фрагменты первыми, затем одиночные.
    seeds += b.multihop()
    seeds += b.scope()
    seeds += b.single("factual", "factual")
    seeds += b.single("retrieval", "retrieval")
    seeds += b.hallucination()
    return seeds

def extend_seeds(corpus: Corpus, per_stratum: dict[str, int]) -> list[dict]:
    """Дополнительные сиды для страт, где основные сиды израсходованы (догенерация до квоты).
    Ключи: `scope/comparison`, `hallucination/near_miss`, `hallucination/false_premise`.
    Новые id содержат суффикс `-x`, поэтому уже сгенерированные кандидаты не меняются."""
    b = SeedBuilder(corpus)
    _build(b)
    seeds: list[dict] = []
    for key, n in per_stratum.items():
        if n <= 0:
            continue
        ds, stratum = key.split("/")
        rng = _rng(f"{key}-extra")
        if key == "scope/comparison":
            # Лучшие по BM25 пары ИИХФ↔КХЛ; чанк можно взять повторно, но с новым партнёром.
            ranked = [(a, c) for a, c, _ in b.scope_pairs(per_chunk=5)]
            seeds += b._pick_pairs(rng, ranked, n, "comparison-x", "scope", "comparison",
                                   {"target_organizations": ["IIHF", "KHL"]}, ordered=True,
                                   allow_chunk_reuse=True)
        elif ds == "hallucination" and stratum in ("near_miss", "false_premise"):
            weights = {"iihf-rules": 0.5, "khl-sport": 0.25, "khl-disciplinary": 0.2, "khl-terms": 0.05}
            plan = {d: int(round(n * w)) for d, w in weights.items()}
            plan["iihf-rules"] += n - sum(plan.values())
            for doc, k in plan.items():
                for i, c in enumerate(b._take(rng, "hallucination", b.by_doc[doc], k)):
                    seeds.append({
                        "seed_id": f"hallucination:{stratum}-x:{doc}:{i:03d}",
                        "dataset_id": "hallucination", "stratum": stratum, "question_type": stratum,
                        "contexts": [c["chunk_id"]],
                    })
        else:
            raise SystemExit(f"расширение сидов для {key} не поддерживается")
    return seeds
