"""Сборка итоговых наборов: отбор по квотам, детерминированное разбиение dev/test, манифест."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import BENCHMARK_SCHEMA_VERSION
from .config import BENCHMARK_VERSION, DATASETS, SEED
from .corpus import Corpus, sha256_file, write_jsonl
from .prompts import PROMPTS_VERSION


def _h(text: str) -> str:
    return hashlib.sha256(f"{SEED}:{text}".encode()).hexdigest()


def _eligible(item: dict, reviews: dict, require_review: bool) -> bool:
    status = item["verification"]["status"]
    review = reviews.get(item["candidate_id"])
    if review:
        return review["decision"] in ("approve", "edit")
    if require_review:
        return False
    return status == "passed"


def _allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Распределение total по стратам пропорционально counts (метод наибольшего остатка)."""
    n = sum(counts.values())
    if n == 0:
        return {k: 0 for k in counts}
    raw = {k: total * v / n for k, v in counts.items()}
    out = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - out[k]))[: total - sum(out.values())]:
        out[k] += 1
    return out


def to_example(item: dict, review: dict | None) -> dict:
    v = item["verification"]
    question = item["question"]
    answer = item.get("reference_answer")
    if review and review["decision"] == "edit":
        question = review["question_edit"] or question
        answer = review["answer_edit"] or answer
    evidence = [
        {
            "document_id": e["document_id"],
            "page_start": e["page_start"],
            "page_end": e["page_end"],
            "unit_id": e["unit_id"],
            "chunk_id": e.get("chunk_id"),
            "quotes": e.get("quotes", []),
        }
        for e in v.get("evidence", [])
    ]
    ex = {
        "dataset_id": item["dataset_id"],
        "example_id": None,
        "split": None,
        "question": question,
        "answerable": bool(item.get("answerable")),
        "reference_answer": answer if item.get("answerable") else None,
        "evidence": evidence if item.get("answerable") else [],
        "question_type": item["question_type"],
        "stratum": item["stratum"],
        "candidate_id": item["candidate_id"],
        "generation": item.get("generation"),
        "review": {
            "auto_status": v["status"],
            "llm_verdict": (v.get("llm") or {}).get("verdict"),
            "human": review,
        },
    }
    if item.get("target_organizations"):
        ex["target_organizations"] = item["target_organizations"]
    notes = item.get("notes") or {}
    if item["question_type"] == "false_premise":
        ex["false_premise"] = notes.get("false_premise")
        ex["correct_fact"] = notes.get("correct_fact")
        ex["premise_evidence"] = evidence
    elif not item.get("answerable"):
        ex["unanswerable_note"] = notes.get("why_unanswerable")
    return ex


def build_release(
    corpus: Corpus,
    verified: list[dict],
    reviews: dict[str, dict],
    out_dir: Path,
    *,
    require_review: bool = True,
    generation_info: dict | None = None,
) -> dict:
    report: dict = {"datasets": {}, "shortfalls": {}}
    files = {}
    for ds_id, spec in DATASETS.items():
        pool = [it for it in verified if it["dataset_id"] == ds_id and _eligible(it, reviews, require_review)]
        chosen: list[dict] = []
        for stratum, quota in spec.quotas.items():
            items = sorted((it for it in pool if it["stratum"] == stratum), key=lambda it: _h(it["candidate_id"]))
            chosen.extend(items[:quota])
            if len(items) < quota:
                report["shortfalls"][f"{ds_id}/{stratum}"] = quota - len(items)
        by_stratum = Counter(it["stratum"] for it in chosen)
        dev_total = round(len(chosen) * spec.dev_size / spec.target_size)
        dev_quota = _allocate(dict(by_stratum), dev_total)
        examples = []
        taken: Counter = Counter()
        for it in sorted(chosen, key=lambda it: (it["stratum"], _h("split:" + it["candidate_id"]))):
            ex = to_example(it, reviews.get(it["candidate_id"]))
            ex["split"] = "dev" if taken[it["stratum"]] < dev_quota[it["stratum"]] else "test"
            taken[it["stratum"]] += 1
            examples.append(ex)
        examples.sort(key=lambda e: _h("order:" + e["candidate_id"]))
        for i, ex in enumerate(examples, 1):
            ex["example_id"] = f"{ds_id}-{i:03d}"
        for split in ("dev", "test"):
            path = out_dir / ds_id / f"{split}.jsonl"
            write_jsonl(path, [e for e in examples if e["split"] == split])
            files[f"{ds_id}/{split}.jsonl"] = sha256_file(path)
        report["datasets"][ds_id] = {
            "title": spec.title,
            "size": len(examples),
            "target_size": spec.target_size,
            "splits": dict(Counter(e["split"] for e in examples)),
            "strata": {s: dict(Counter(e["split"] for e in examples if e["stratum"] == s)) for s in spec.quotas},
            "documents": dict(Counter(ev["document_id"] for e in examples for ev in e["evidence"])),
            "human_reviewed": sum(1 for e in examples if e["review"]["human"]),
        }
    manifest = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "require_review": require_review,
        "corpus": corpus.version,
        "prompts_version": PROMPTS_VERSION,
        "seed": SEED,
        "generation": generation_info or {},
        "files_sha256": files,
        **report,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
