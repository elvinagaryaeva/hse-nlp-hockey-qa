"""Ручная проверка эталонов через CSV: экспорт кандидатов и импорт решений рецензента."""

from __future__ import annotations

import csv
import json
from pathlib import Path

DECISIONS = {"approve", "edit", "reject"}
COLUMNS = [
    "candidate_id", "dataset_id", "stratum", "status", "question", "reference_answer",
    "evidence", "quotes", "notes", "issues",
    "decision", "question_edit", "answer_edit", "reviewer", "comment",
]


def _fmt_evidence(ev: list[dict]) -> str:
    return "; ".join(
        f"{e['document_id']} с. {e['page_start']}" + (f"–{e['page_end']}" if e["page_end"] != e["page_start"] else "")
        for e in ev
    )


def export_csv(items: list[dict], path: Path, *, include_failed: bool = False, previous: dict | None = None) -> int:
    """Пишет CSV для Excel/Google Sheets (UTF-8 с BOM, разделитель ';'). Возвращает число строк."""
    previous = previous or {}
    rows = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter=";")
        w.writeheader()
        for it in sorted(items, key=lambda x: (x["dataset_id"], x["candidate_id"])):
            v = it["verification"]
            if not include_failed and v["status"] not in ("passed", "auto_passed"):
                continue
            prev = previous.get(it["candidate_id"], {})
            quotes = " | ".join(q for e in v.get("evidence", []) for q in e.get("quotes", []))
            w.writerow(
                {
                    "candidate_id": it["candidate_id"],
                    "dataset_id": it["dataset_id"],
                    "stratum": it["stratum"],
                    "status": v["status"],
                    "question": it.get("question", ""),
                    "reference_answer": it.get("reference_answer") or "",
                    "evidence": _fmt_evidence(v.get("evidence", [])),
                    "quotes": quotes,
                    "notes": json.dumps(it.get("notes") or {}, ensure_ascii=False),
                    "issues": " | ".join(v.get("issues", [])),
                    "decision": prev.get("decision", ""),
                    "question_edit": prev.get("question_edit", ""),
                    "answer_edit": prev.get("answer_edit", ""),
                    "reviewer": prev.get("reviewer", ""),
                    "comment": prev.get("comment", ""),
                }
            )
            rows += 1
    return rows


def import_csv(path: Path) -> dict[str, dict]:
    """Читает решения. Пустое решение пропускается; неизвестное — ошибка."""
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        delimiter = ";" if sample.count(";") >= sample.count(",") else ","
        for row in csv.DictReader(fh, delimiter=delimiter):
            decision = (row.get("decision") or "").strip().lower()
            if not decision:
                continue
            if decision not in DECISIONS:
                raise SystemExit(f"{row['candidate_id']}: решение '{decision}' не из {sorted(DECISIONS)}")
            if decision == "edit" and not (row.get("question_edit") or row.get("answer_edit")):
                raise SystemExit(f"{row['candidate_id']}: decision=edit без question_edit/answer_edit")
            out[row["candidate_id"]] = {
                "decision": decision,
                "question_edit": (row.get("question_edit") or "").strip(),
                "answer_edit": (row.get("answer_edit") or "").strip(),
                "reviewer": (row.get("reviewer") or "").strip(),
                "comment": (row.get("comment") or "").strip(),
            }
    return out
