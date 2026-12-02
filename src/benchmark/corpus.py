"""Загрузка корпуса блока 1 и привязка цитат к физическим страницам."""

from __future__ import annotations

import bisect
import difflib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .config import CONTENT_KINDS, DATA_DIR
from .text import normalize

REQUIRED_FILES = ("documents.jsonl", "chunks.jsonl", "manifest.json")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    """Атомарная запись: параллельный читатель видит либо старый, либо новый файл целиком."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_corpus_dir(explicit: str | Path | None = None) -> Path:
    """data/processed или единственная вложенная папка с корпусом (как после распаковки архива)."""
    if explicit:
        path = Path(explicit)
        if not all((path / f).exists() for f in REQUIRED_FILES):
            raise SystemExit(f"В {path} нет файлов корпуса {REQUIRED_FILES}")
        return path
    base = DATA_DIR / "processed"
    candidates = [base] + sorted(p for p in base.glob("*") if p.is_dir())
    for cand in candidates:
        if all((cand / f).exists() for f in REQUIRED_FILES):
            return cand
    raise SystemExit(
        "Корпус не найден в data/processed. Распакуйте hockey-qa-corpus-v1.zip (см. README)."
    )


def _squash(text: str) -> str:
    return normalize(text).replace(" ", "")


@dataclass
class QuoteMatch:
    unit_id: str
    document_id: str
    page_start: int
    page_end: int
    matched_text: str  # фрагмент источника в нормализованной форме без пробелов
    mode: str  # exact | fuzzy
    ratio: float


class _PageIndex:
    """Текст записи без пробелов с отображением смещений на физические страницы."""

    def __init__(self, unit: dict):
        parts, starts, pages = [], [], []
        pos = 0
        for block in unit.get("blocks") or [{"page": unit["page_start"], "text": unit["text"]}]:
            sq = _squash(block["text"])
            starts.append(pos)
            pages.append(block["page"])
            parts.append(sq)
            pos += len(sq)
        self.text = "".join(parts)
        self.starts = starts
        self.pages = pages

    def pages_for(self, start: int, end: int) -> tuple[int, int]:
        i = max(0, bisect.bisect_right(self.starts, start) - 1)
        j = max(0, bisect.bisect_right(self.starts, max(start, end - 1)) - 1)
        return self.pages[i], self.pages[j]


class Corpus:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.units = {u["unit_id"]: u for u in read_jsonl(self.dir / "documents.jsonl")}
        self.chunks = {c["chunk_id"]: c for c in read_jsonl(self.dir / "chunks.jsonl")}
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.documents = {d["document_id"]: d for d in self.manifest["documents"]}
        self.chunks_by_unit: dict[str, list[str]] = {}
        for cid, c in self.chunks.items():
            self.chunks_by_unit.setdefault(c["unit_id"], []).append(cid)
        self._index: dict[str, _PageIndex] = {}
        positioned = self.dir / "positioned_pages.jsonl"
        self.complex_pages: set[tuple[str, int]] = set()
        if positioned.exists():
            for row in read_jsonl(positioned):
                self.complex_pages.add((row["document_id"], int(row["page"])))

    # --- версия -------------------------------------------------------------
    @property
    def version(self) -> dict:
        repo_manifest = DATA_DIR / "manifest.json"
        local = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        info = {
            "corpus_dir": str(self.dir),
            "manifest_sha256": sha256_file(self.dir / "manifest.json"),
            "documents_sha256": sha256_file(self.dir / "documents.jsonl"),
            "chunks_sha256": sha256_file(self.dir / "chunks.jsonl"),
        }
        if repo_manifest.exists():
            info["matches_repo_manifest"] = local == json.loads(repo_manifest.read_text(encoding="utf-8"))
        return info

    # --- выборки -------------------------------------------------------------
    def unit_of(self, chunk_id: str) -> dict:
        return self.units[self.chunks[chunk_id]["unit_id"]]

    def content_chunks(self, document_id: str | None = None, *, allow_complex: bool = False) -> list[dict]:
        out = []
        for c in self.chunks.values():
            unit = self.units[c["unit_id"]]
            if unit["kind"] not in CONTENT_KINDS:
                continue
            if document_id and c["document_id"] != document_id:
                continue
            if not allow_complex and any((c["document_id"], p) in self.complex_pages for p in c["pages"]):
                continue
            out.append(c)
        out.sort(key=lambda c: c["chunk_id"])
        return out

    def is_main_body(self, unit: dict) -> bool:
        section = (unit.get("section") or "").lower()
        return "приложени" not in section

    # --- цитаты -------------------------------------------------------------
    def _page_index(self, unit_id: str) -> _PageIndex:
        if unit_id not in self._index:
            self._index[unit_id] = _PageIndex(self.units[unit_id])
        return self._index[unit_id]

    def locate_quote(
        self,
        quote: str,
        unit_ids: list[str],
        *,
        fuzzy_threshold: float = 0.9,
    ) -> QuoteMatch | None:
        """Находит цитату в указанных записях. Сначала точно (без учёта пробелов, регистра,
        вида тире и кавычек), затем приближённо по чанкам этих записей."""
        q = _squash(quote)
        if len(q) < 8:
            return None
        for uid in unit_ids:
            idx = self._page_index(uid)
            pos = idx.text.find(q)
            if pos >= 0:
                ps, pe = idx.pages_for(pos, pos + len(q))
                return QuoteMatch(uid, self.units[uid]["document_id"], ps, pe, q, "exact", 1.0)
        best: QuoteMatch | None = None
        for uid in unit_ids:
            idx = self._page_index(uid)
            for cid in self.chunks_by_unit.get(uid, []) or [None]:
                hay = _squash(self.chunks[cid]["text"]) if cid else idx.text
                sm = difflib.SequenceMatcher(None, q, hay, autojunk=False)
                blocks = [b for b in sm.get_matching_blocks() if b.size >= 3]
                if not blocks:
                    continue
                matched = sum(b.size for b in blocks)
                ratio = matched / len(q)
                if ratio < fuzzy_threshold:
                    continue
                span = hay[blocks[0].b : blocks[-1].b + blocks[-1].size]
                if len(span) > 1.3 * len(q):
                    continue
                pos = idx.text.find(span)
                if pos < 0:
                    continue
                ps, pe = idx.pages_for(pos, pos + len(span))
                cand = QuoteMatch(uid, self.units[uid]["document_id"], ps, pe, span, "fuzzy", ratio)
                if best is None or cand.ratio > best.ratio:
                    best = cand
        return best

    def page_text(self, document_id: str, page: int) -> str:
        parts = []
        for u in self.units.values():
            if u["document_id"] != document_id or page not in u.get("pages", []):
                continue
            for b in u.get("blocks", []):
                if b["page"] == page:
                    parts.append(b["text"])
        return "\n".join(parts)

    def chunk_label(self, chunk: dict) -> str:
        unit = self.units[chunk["unit_id"]]
        doc = self.documents[chunk["document_id"]]
        where = []
        if unit.get("section"):
            where.append(unit["section"])
        if unit.get("article"):
            where.append(("Правило " if chunk["document_id"] == "iihf-rules" else "Статья ") + unit["article"])
        pages = f"с. {chunk['page_start']}" + (
            f"–{chunk['page_end']}" if chunk["page_end"] != chunk["page_start"] else ""
        )
        return f"{doc['document_title']} ({doc['document_version']}); {'; '.join(where)}; {pages}"
