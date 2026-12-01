from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from src.ingestion.pipeline import (
    TABLE_LINE,
    break_block,
    chunks_for,
    correct_glossary,
    read_verified,
    reflow,
    structure,
    validate,
)


SPEC = {
    "document_id": "sample",
    "document_title": "Демонстрационный документ",
    "document_version": "fixture",
    "source_url": "https://example.org/sample.pdf",
    "organization": "KHL",
    "toc_pages": [2, 2],
}


def page(number, *lines, printed=None):
    return {"number": number, "printed": printed, "section": None, "lines": list(lines)}


class IngestionTests(unittest.TestCase):
    def test_hash_and_size_reject_replaced_pdf(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            original = b"expected"
            spec = {"file_name": "demo.pdf", "size_bytes": len(original),
                    "sha256": sha256(original).hexdigest()}
            path = root / "demo.pdf"
            with self.assertRaisesRegex(ValueError, "Missing original"):
                read_verified(root, spec)
            path.write_bytes(original)
            self.assertEqual(read_verified(root, spec), path)
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_verified(root, spec)

    def test_toc_does_not_create_article_and_continuation_keeps_physical_pages(self):
        pages = [page(1, "Обложка"), page(2, "Статья 1. Оглавление", printed="i"),
                 page(3, "ГЛАВА 1. Пример", "Статья 1. Основное", "1. Начало", printed="2"),
                 page(4, "продолжение пункта.", "Статья 2. Завершение", "2. Конец", printed="3")]
        units = structure(SPEC, pages)
        self.assertEqual([u["kind"] for u in units],
                         ["cover", "contents", "section", "article", "article"])
        self.assertEqual(units[3]["pages"], [3, 4])
        self.assertEqual(units[3]["printed_pages"], {"3": "2", "4": "3"})
        chunks = list(chunks_for(SPEC, pages, units))
        self.assertEqual(len([c for c in chunks if c["article"] == "1"]), 1)
        self.assertEqual(chunks, list(chunks_for(SPEC, pages, structure(SPEC, pages))))
        self.assertTrue(all(c["page_start"] >= 3 for c in chunks))

    def test_long_text_keeps_words_and_limit(self):
        text = " ".join(["Хоккей"] * 960)
        parts = list(break_block(text))
        self.assertTrue(all(len(part) <= 2000 for part in parts))
        self.assertEqual(" ".join(parts), text)

    def test_numeric_rows_and_lists_remain_separate(self):
        rows = ["1. Правило", "и продолжение", "2. Ограничение",
                TABLE_LINE + "2.1 | 5+20 | 0…3 | 50 000"]
        self.assertEqual(reflow(rows), "1. Правило и продолжение\n2. Ограничение\n2.1 | 5+20 | 0…3 | 50 000")

    def test_rejects_duplicate_ids_and_out_of_range_pages(self):
        pages = [page(1, "Обложка"), page(2, "Оглавление"), page(3, "Статья 1. Основное")]
        units = structure(SPEC, pages)
        counts = {SPEC["document_id"]: 3}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate(units + units[:1], "unit_id", counts)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            validate([{**units[-1], "pages": [4], "page_start": 4, "page_end": 4}], "unit_id", counts)

    def test_known_glossary_correction_requires_pdf_anchors(self):
        row = {"chunk_id": "KHL-TERM-036", "page": 6, "term": "Демонстрационный термин"}
        with self.assertRaisesRegex(ValueError, "Unable to verify correction"):
            correct_glossary(row, {6: ("", "иной отрывок"), 7: ("", "иной отрывок")})
