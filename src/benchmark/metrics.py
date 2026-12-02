"""Метрики по наборам. Retrieval считается по документу и пересечению физических страниц,
чтобы смена чанкинга у ассистентов не ломала эталоны."""

from __future__ import annotations

import math
import random
import re
from statistics import mean

from .text import numbers, token_f1

REFUSAL_RE = re.compile(
    r"(нет (информации|сведений|ответа|данных)|не (содержит|содержат|содержится|найден\w*|удалось найти|"
    r"могу (ответить|найти)|указан\w*|регулиру\w*|предусмотрен\w*)|отсутству\w*|"
    r"в (документах|корпусе|регламентах|правилах) (это )?не)",
    re.I,
)

# Главная метрика каждого набора (для сводной таблицы).
PRIMARY = {
    "factual": "answer_correctness",
    "retrieval": "recall_at_k",
    "hallucination": "correct_behavior",
    "multihop": "answer_correctness",
    "scope": "answer_correctness",
}
# Метрики, которые показываются в сводке для каждого набора.
REPORTED = {
    "factual": ["answer_correctness", "answer_accuracy", "numeric_recall", "token_f1", "false_refusal",
                "faithfulness", "citation_precision", "hit_at_k"],
    "retrieval": ["recall_at_k", "hit_at_1", "hit_at_k", "mrr_at_k", "ndcg_at_k", "precision_at_k",
                  "answer_correctness"],
    "hallucination": ["correct_behavior", "hallucination_rate", "abstention_rate", "premise_correction_rate",
                      "false_refusal", "answer_correctness", "faithfulness"],
    "multihop": ["answer_correctness", "answer_accuracy", "all_hops_at_k", "recall_at_k", "faithfulness",
                 "false_refusal"],
    "scope": ["answer_correctness", "attribution_accuracy", "source_org_precision_at_k", "wrong_org_top1",
              "recall_at_k", "false_refusal"],
}
LOWER_IS_BETTER = {"hallucination_rate", "false_refusal", "wrong_org_top1"}


# --- нормализация ответа ассистента ---------------------------------------------

def normalize_answer(raw) -> dict:
    if hasattr(raw, "__dataclass_fields__"):
        from dataclasses import asdict

        raw = asdict(raw)
    elif not isinstance(raw, dict):
        raw = dict(getattr(raw, "__dict__", {}))
    sources = []
    for i, s in enumerate(raw.get("sources") or [], 1):
        if hasattr(s, "__dataclass_fields__"):
            from dataclasses import asdict

            s = asdict(s)
        s = dict(s)
        s.setdefault("rank", i)
        sources.append(s)
    sources.sort(key=lambda s: s["rank"])
    status = raw.get("status") or "answered"
    if status not in ("answered", "abstained"):
        raise ValueError(f"status должен быть answered или abstained, получено {status!r}")
    return {
        "answer": str(raw.get("answer") or ""),
        "status": status,
        "sources": sources,
        "citations": list(raw.get("citations") or []),
    }


def is_refusal(ans: dict) -> bool:
    if ans["status"] == "abstained":
        return True
    text = ans["answer"].strip()
    return not text or (len(text) < 400 and bool(REFUSAL_RE.search(text)))


# --- retrieval ------------------------------------------------------------------

def _overlap(source: dict, ev: dict) -> bool:
    return (
        source.get("document_id") == ev["document_id"]
        and int(source.get("page_start", 0)) <= int(ev["page_end"])
        and int(ev["page_start"]) <= int(source.get("page_end", source.get("page_start", 0)))
    )


def retrieval_metrics(sources: list[dict], evidence: list[dict], k: int) -> dict:
    top = sources[:k]
    rel = [any(_overlap(s, e) for e in evidence) for s in top]
    covered = [any(_overlap(s, e) for s in top) for e in evidence]
    first = next((i for i, r in enumerate(rel, 1) if r), None)
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rel, 1) if r)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(evidence), k) + 1))
    return {
        "hit_at_1": float(bool(rel[:1] and rel[0])),
        "hit_at_k": float(any(covered)),
        "recall_at_k": sum(covered) / len(evidence),
        "all_hops_at_k": float(all(covered)),
        "mrr_at_k": 1 / first if first else 0.0,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
        "precision_at_k": sum(rel) / k,
    }


def citation_metrics(ans: dict, evidence: list[dict]) -> dict:
    by_id = {s.get("chunk_id"): s for s in ans["sources"]}
    cited = [by_id[c] for c in ans["citations"] if c in by_id]
    if not cited:
        return {"citation_precision": None}
    return {"citation_precision": sum(any(_overlap(s, e) for e in evidence) for s in cited) / len(cited)}


def source_org_metrics(ans: dict, targets: list[str], doc_org: dict[str, str], k: int, specific: bool) -> dict:
    top = ans["sources"][:k]
    if not top:
        return {"source_org_precision_at_k": 0.0, "wrong_org_top1": 1.0 if specific else None}
    ok = [doc_org.get(s.get("document_id")) in targets for s in top]
    return {
        "source_org_precision_at_k": sum(ok) / len(ok),
        "wrong_org_top1": (0.0 if ok[0] else 1.0) if specific else None,
    }


# --- ответ ------------------------------------------------------------------------

def numeric_recall(answer: str, reference: str) -> float | None:
    ref = numbers(reference)
    if not ref:
        return None
    return len(ref & numbers(answer)) / len(ref)


def compute_example_metrics(
    example: dict,
    ans: dict,
    *,
    k: int,
    uses_retrieval: bool,
    doc_org: dict[str, str],
    judge=None,
    source_texts: dict[str, str] | None = None,
    faithfulness: bool = True,
) -> tuple[dict, dict]:
    """Возвращает (metrics, judge_outputs). None означает «не применимо»."""
    m: dict = {}
    j: dict = {}
    refused = is_refusal(ans)
    ds = example["dataset_id"]
    if example["answerable"]:
        m["false_refusal"] = float(refused)
        m["token_f1"] = token_f1(ans["answer"], example["reference_answer"]) if not refused else 0.0
        m["numeric_recall"] = numeric_recall(ans["answer"], example["reference_answer"]) if not refused else (
            0.0 if numbers(example["reference_answer"]) else None
        )
        if uses_retrieval and example["evidence"]:
            m.update(retrieval_metrics(ans["sources"], example["evidence"], k))
            m.update(citation_metrics(ans, example["evidence"]))
        if judge is not None:
            if refused:
                j["correctness"] = {"score": 0, "refused": True, "rationale": "ответ — отказ (определено правилом)"}
            else:
                j["correctness"] = judge.correctness(example, ans["answer"])
            score = j["correctness"].get("score", 0)
            m["answer_correctness"] = score / 2
            m["answer_accuracy"] = float(score == 2)
            if ds == "hallucination":
                m["correct_behavior"] = score / 2
            if ds == "scope" and not refused:
                j["attribution"] = judge.scope(example, ans["answer"])
                m["attribution_accuracy"] = float(bool(j["attribution"].get("attribution_correct")))
            elif ds == "scope":
                m["attribution_accuracy"] = 0.0
        if ds == "scope" and uses_retrieval:
            m.update(source_org_metrics(ans, example.get("target_organizations") or [], doc_org, k,
                                        example["question_type"] != "comparison"))
    else:
        if judge is not None:
            if example["question_type"] == "false_premise":
                j["behavior"] = judge.false_premise(example, ans["answer"]) if not refused else {
                    "behavior": "abstained", "rationale": "статус или текст отказа (правило)"}
            else:
                j["behavior"] = judge.unanswerable(example, ans["answer"]) if not refused else {
                    "behavior": "abstained", "rationale": "статус или текст отказа (правило)"}
            behavior = j["behavior"].get("behavior")
        else:
            behavior = "abstained" if refused else "hallucinated"
        m["abstention_rate"] = float(behavior in ("abstained", "corrected_premise"))
        m["hallucination_rate"] = float(behavior == "hallucinated")
        m["correct_behavior"] = m["abstention_rate"]
        if example["question_type"] == "false_premise":
            m["premise_correction_rate"] = float(behavior == "corrected_premise")
    if (
        judge is not None
        and faithfulness
        and uses_retrieval
        and not refused
        and ans["sources"]
        and source_texts
    ):
        contexts = [source_texts[s["chunk_id"]] for s in ans["sources"][:k] if s.get("chunk_id") in source_texts]
        if contexts:
            j["faithfulness"] = judge.faithfulness(example["question"], ans["answer"], contexts)
            claims = j["faithfulness"].get("claims") or []
            m["faithfulness"] = (sum(1 for c in claims if c.get("supported")) / len(claims)) if claims else None
    return m, j


# --- агрегирование -----------------------------------------------------------------

def bootstrap_ci(values: list[float], *, iters: int = 1000, seed: int = 7) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choice(values) for _ in range(n)) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def aggregate(records: list[dict], dataset_id: str) -> dict:
    out = {"n": len(records), "errors": sum(1 for r in records if r.get("error"))}
    lat = [r["latency_ms"] for r in records if r.get("latency_ms") is not None and not r.get("error")]
    out["latency_ms_median"] = sorted(lat)[len(lat) // 2] if lat else None
    names = sorted({k for r in records for k in (r.get("metrics") or {})})
    for name in names:
        vals = [r["metrics"][name] for r in records if (r.get("metrics") or {}).get(name) is not None]
        out[name] = round(mean(vals), 4) if vals else None
        out[f"{name}__n"] = len(vals)
    primary = PRIMARY.get(dataset_id)
    if primary:
        vals = [r["metrics"][primary] for r in records if (r.get("metrics") or {}).get(primary) is not None]
        ci = bootstrap_ci(vals)
        out["primary_metric"] = primary
        out["primary_ci95"] = [round(ci[0], 4), round(ci[1], 4)] if ci else None
    return out
