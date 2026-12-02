"""Проверка эталонов: автоматические проверки, привязка цитат к страницам и LLM-рецензия."""

from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor

from . import prompts as P
from .bm25 import BM25
from .corpus import Corpus
from .llm import LLMClient, LLMError
from .text import containment, jaccard, numbers

FORBIDDEN = re.compile(
    r"в (данном|этом|приведенном|приведённом|указанном) (фрагменте|тексте|отрывке|пункте)|"
    r"\bфрагмент\w*\b|\bв тексте\b|\bвыше\b|\bстр\.|\bстраниц",
    re.I,
)
# «…, и какой/как/сколько…» — два независимых вопроса вместо одного многошагового.
COMPOUND = re.compile(
    r"(?:(?:,\s*|\s)и|,?\s*а\s+также)\s+(?:как\w*|сколько|где|когда|кто|что|почему|чем|зачем|"
    r"в как\w+|при как\w+|на как\w+|для как\w+|за как\w+|с как\w+)\b",
    re.I,
)
MAX_RETRIEVAL_OVERLAP = 0.85
DUPLICATE_JACCARD = 0.6


def needs_all_fragments(cand: dict) -> bool:
    """Многошаговые вопросы и сравнения ИИХФ/КХЛ должны опираться на оба фрагмента."""
    return cand["dataset_id"] == "multihop" or cand.get("question_type") == "comparison"


def _units_for_fragment(corpus: Corpus, cand: dict, fragment: int) -> list[str]:
    ctx = cand.get("contexts") or []
    if 1 <= fragment <= len(ctx):
        first = corpus.chunks[ctx[fragment - 1]]["unit_id"]
        others = [corpus.chunks[c]["unit_id"] for c in ctx if corpus.chunks[c]["unit_id"] != first]
        return [first] + others
    return [corpus.chunks[c]["unit_id"] for c in ctx]


def locate_evidence(corpus: Corpus, cand: dict) -> tuple[list[dict], list[str]]:
    """Привязывает цитаты к записям и страницам. Возвращает (evidence, проблемы)."""
    evidence, issues = [], []
    ctx_units = [corpus.chunks[c]["unit_id"] for c in cand.get("contexts") or []]
    for q in cand.get("quotes") or []:
        match = corpus.locate_quote(q["text"], _units_for_fragment(corpus, cand, q.get("fragment", 1)))
        if not match:
            issues.append(f"цитата не найдена в источнике: {q['text'][:80]!r}")
            continue
        frag = ctx_units.index(match.unit_id) + 1 if match.unit_id in ctx_units else q.get("fragment", 1)
        evidence.append(
            {
                "document_id": match.document_id,
                "page_start": match.page_start,
                "page_end": match.page_end,
                "unit_id": match.unit_id,
                "chunk_id": cand["contexts"][frag - 1] if cand.get("contexts") else None,
                "fragment": frag,
                "quote": q["text"],
                "match": match.mode,
                "match_ratio": round(match.ratio, 3),
            }
        )
    return evidence, issues


def merge_evidence(evidence: list[dict]) -> list[dict]:
    """Объединяет цитаты одной записи в один диапазон страниц."""
    merged: dict[str, dict] = {}
    for ev in evidence:
        cur = merged.get(ev["unit_id"])
        if cur is None:
            merged[ev["unit_id"]] = {**ev, "quotes": [ev["quote"]]}
            merged[ev["unit_id"]].pop("quote")
        else:
            cur["page_start"] = min(cur["page_start"], ev["page_start"])
            cur["page_end"] = max(cur["page_end"], ev["page_end"])
            cur["quotes"].append(ev["quote"])
            if ev["match"] == "fuzzy":
                cur["match"] = "fuzzy"
                cur["match_ratio"] = min(cur["match_ratio"], ev["match_ratio"])
    return sorted(merged.values(), key=lambda e: e["fragment"])


def auto_checks(corpus: Corpus, cand: dict) -> dict:
    checks: dict[str, bool] = {}
    issues: list[str] = []
    q = cand.get("question") or ""
    checks["generated"] = bool(q) and not cand.get("error")
    if cand.get("error"):
        issues.append(cand["error"])
    words = len(q.split())
    checks["length_ok"] = 4 <= words <= 60
    checks["no_context_reference"] = not FORBIDDEN.search(q)
    if not checks["no_context_reference"]:
        issues.append("вопрос ссылается на фрагмент или страницы")
    result = {"checks": checks, "issues": issues, "evidence": []}
    qtype = cand.get("question_type")
    if qtype in ("near_miss", "out_of_scope", "nonexistent_reference"):
        return result

    evidence, ev_issues = locate_evidence(corpus, cand)
    issues.extend(ev_issues)
    checks["quotes_located"] = bool(evidence) and not ev_issues
    if cand.get("answerable"):
        checks["has_answer"] = bool(cand.get("reference_answer"))
    frags = {e["fragment"] for e in evidence}
    if cand["dataset_id"] == "multihop":
        checks["single_question"] = not COMPOUND.search(q)
        if not checks["single_question"]:
            issues.append("два независимых вопроса, склеенных через «и»")
    if needs_all_fragments(cand):
        checks["quotes_cover_all_fragments"] = frags >= {1, 2}
        if not checks["quotes_cover_all_fragments"]:
            issues.append("цитаты есть не из всех фрагментов")
    if qtype in ("iihf_specific", "khl_specific"):
        target = 1 if qtype == "iihf_specific" else 2
        checks["quotes_from_target_org"] = frags == {target}
        if not checks["quotes_from_target_org"]:
            issues.append("цитаты не только из документа целевой организации")
    # Числа эталона должны встречаться в контексте.
    if cand.get("reference_answer"):
        hay = " ".join(
            corpus.chunks[c]["text"] + " " + corpus.chunk_label(corpus.chunks[c]) for c in cand["contexts"]
        )
        missing = numbers(cand["reference_answer"]) - numbers(hay)
        checks["numbers_supported"] = not missing
        if missing:
            issues.append(f"числа эталона не найдены в источнике: {sorted(missing)}")
    quote_text = " ".join(x["text"] for x in cand.get("quotes") or [])
    overlap = containment(q, quote_text) if quote_text else 0.0
    result["lexical_overlap"] = round(overlap, 3)
    if cand["dataset_id"] == "retrieval":
        checks["paraphrased"] = overlap <= MAX_RETRIEVAL_OVERLAP
        if not checks["paraphrased"]:
            issues.append(f"вопрос почти дословно повторяет цитату (overlap={overlap:.2f})")
    result["evidence"] = merge_evidence(evidence)
    return result


def _contexts_text(corpus: Corpus, chunk_ids: list[str]) -> str:
    return "\n\n".join(
        f"[{i}] {corpus.chunk_label(corpus.chunks[c])}\n{corpus.chunks[c]['text']}" for i, c in enumerate(chunk_ids, 1)
    )


def llm_review(corpus: Corpus, client: LLMClient, index: BM25, cand: dict) -> dict:
    qtype = cand["question_type"]
    if qtype in ("near_miss", "out_of_scope", "nonexistent_reference"):
        retrieved = [cid for cid, _ in index.search(cand["question"], 8)]
        out = client.chat_json(
            P.VERIFY_SYSTEM,
            P.VERIFY_UNANSWERABLE_USER.format(contexts=_contexts_text(corpus, retrieved), question=cand["question"]),
        )
        ok = (out.get("answer_in_context") is False) and out.get("relevant", True) and out.get("self_contained", True)
        return {"verdict": out, "passed": bool(ok), "retrieved_for_check": retrieved}
    if qtype == "false_premise":
        out = client.chat_json(
            P.VERIFY_SYSTEM,
            P.VERIFY_FALSE_PREMISE_USER.format(
                contexts=_contexts_text(corpus, cand["contexts"]),
                question=cand["question"],
                false_premise=(cand.get("notes") or {}).get("false_premise"),
                correct_fact=(cand.get("notes") or {}).get("correct_fact"),
            ),
        )
        ok = all(out.get(k) is True for k in ("premise_is_false", "correction_supported", "natural"))
        return {"verdict": out, "passed": ok}
    out = client.chat_json(
        P.VERIFY_SYSTEM,
        P.VERIFY_ANSWERABLE_USER.format(
            contexts=_contexts_text(corpus, cand["contexts"]),
            question=cand["question"],
            answer=cand["reference_answer"],
        ),
    )
    keys = ["self_contained", "unambiguous", "supported", "complete"]
    if needs_all_fragments(cand):
        keys.append("needs_all_fragments")
    ok = all(out.get(k) is True for k in keys)
    return {"verdict": out, "passed": ok}


def verify_all(
    corpus: Corpus,
    candidates: list[dict],
    client: LLMClient | None,
    *,
    workers: int = 1,
) -> list[dict]:
    index = BM25([(c["chunk_id"], c["text"]) for c in corpus.content_chunks(allow_complex=True)])
    done = 0

    def work(cand: dict) -> dict:
        nonlocal done
        res = auto_checks(corpus, cand)
        status = "auto_failed" if not all(res["checks"].values()) else "auto_passed"
        if status == "auto_passed" and client is not None:
            try:
                res["llm"] = llm_review(corpus, client, index, cand)
                status = "passed" if res["llm"]["passed"] else "llm_failed"
                if not res["llm"]["passed"]:
                    issue = (res["llm"]["verdict"] or {}).get("issues")
                    res["issues"].append(f"LLM-рецензия: {issue or 'не пройдена'}")
            except LLMError as exc:
                if "недоступна" in str(exc):
                    raise SystemExit(f"LLM недоступна, проверка остановлена: {exc}")
                status = "llm_error"
                res["issues"].append(str(exc))
        res["status"] = status
        done += 1
        if done % 20 == 0 or done == len(candidates):
            print(f"  проверено {done}/{len(candidates)}", file=sys.stderr, flush=True)
        return {**cand, "verification": res}

    if workers <= 1:
        out = [work(c) for c in candidates]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(work, candidates))
    mark_duplicates(out)
    return out


def mark_duplicates(items: list[dict]) -> None:
    """Помечает почти совпадающие вопросы (по всем наборам); оставляет первый по candidate_id.
    Повторный вызов на объединённом списке пересчитывает пометки с нуля."""
    for it in items:  # снять прежние пометки
        v = it["verification"]
        if v.get("status") == "duplicate" and "status_before_dedup" in v:
            v["status"] = v.pop("status_before_dedup")
            v["issues"] = [i for i in v["issues"] if not i.startswith("почти дубликат")]
    kept: list[dict] = []
    for it in sorted(items, key=lambda x: x["candidate_id"]):
        v = it["verification"]
        if v["status"] not in ("passed", "auto_passed"):
            continue
        # Вопросы с разными числами («Правило 88» и «Правило 115») дубликатами не считаются.
        dup = next(
            (k for k in kept
             if numbers(k["question"]) == numbers(it["question"])
             and jaccard(k["question"], it["question"]) >= DUPLICATE_JACCARD),
            None,
        )
        if dup:
            v["status_before_dedup"] = v["status"]
            v["status"] = "duplicate"
            v["issues"].append(f"почти дубликат {dup['candidate_id']}")
        else:
            kept.append(it)
