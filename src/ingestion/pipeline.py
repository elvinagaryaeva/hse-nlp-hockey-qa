import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import tempfile

import pypdfium2 as pdf


ROOT = Path(__file__).resolve().parents[2]
MAX_CHARS = 2000
TARGET_CHARS = 1300
PARAGRAPH = re.compile(r"^(?:\d+(?:\.\d+)*[.)]\s|[а-яa-z]\)\s|[•▪–—-]\s|➔)")
ARTICLES = {
    "KHL": re.compile(r"^Статья\s+(\d+(?:[.-]\d+)*)(?:[.\s]|$)", re.I),
    "IIHF": re.compile(r"^ПРАВИЛО\s+(\d+)(?:[.\s]|$)"),
}
DIVISION = re.compile(r"^(РАЗДЕЛ|ГЛАВА|ПРИЛОЖЕНИЕ)\s+([IVXLCDMІХ]+|\d+)(?:[.\s]|$)", re.I)
IIHF_HEADER = "ОФИЦИАЛЬНАЯ КНИГА ПРАВИЛ ИИХФ 2026/27"
KHL_HEADERS = {
    "khl-disciplinary": "ДИСЦИПЛИНАРНЫЙ РЕГЛАМЕНТ КХЛ",
    "khl-sport": "СПОРТИВНЫЙ РЕГЛАМЕНТ КХЛ",
    "khl-terms": "ТЕРМИНЫ, ОПРЕДЕЛЕНИЯ И СОКРАЩЕНИЯ",
}
METADATA = ("document_id", "document_title", "organization", "document_version", "source_url")


def clean(text):
    return text.replace("\x02", "-").replace("\u00ad", "").replace("\u00a0", " ").strip()


def normalize_for_comparison(text):
    return re.sub(r"[^\w]+", "", text.casefold())


def file_digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read_verified(raw, spec):
    file = raw / spec["file_name"]
    if not file.is_file():
        raise ValueError(f"Missing original: {file}")
    if file.stat().st_size != spec["size_bytes"] or file_digest(file) != spec["sha256"]:
        raise ValueError(f"Original does not match manifest: {file}")
    return file


def rows_with_columns(textpage):
    """Retain the approximate horizontal positions of words on table pages."""
    rows = {}
    word = []
    word_x = word_y = right = 0

    def flush():
        if word:
            baseline = next((y for y in rows if abs(y - word_y) <= 2), word_y)
            rows.setdefault(baseline, []).append((word_x, "".join(word)))
            word.clear()

    for index in range(textpage.count_chars()):
        char = chr(pdf.raw.FPDFText_GetUnicode(textpage, index)).replace("\x02", "-")
        if not char.isprintable() or char.isspace():
            flush()
            continue
        if char == "\u00ad":
            continue
        x, y, x_right, _ = textpage.get_charbox(index, loose=True)
        if word and (abs(y - word_y) > 2 or x < word_x or x - right > 4):
            flush()
        if not word:
            word_x, word_y = x, y
        word.append(char)
        right = x_right
    flush()

    lines = []
    for y in sorted(rows, reverse=True):
        line = ""
        for x, word_text in sorted(rows[y], key=lambda part: part[0]):
            line += " " * max(bool(line), round(x / 4.2) - len(line)) + word_text
        lines.append(line.rstrip())
    return "\n".join(lines)


SANCTION_COLUMNS = (51, 109.2, 312, 376.2, 448.2, 559)
TABLE_LINE = "\u241f"


def sanctions_table(page, textpage):
    horizontal = set()
    vertical = []
    for obj in page.get_objects(filter=[pdf.raw.FPDF_PAGEOBJ_PATH]):
        left, bottom, right, top = obj.get_bounds()
        if 51 <= left <= 52 and 56 <= right - left <= 58 and 0.3 <= top - bottom <= 0.8:
            horizontal.add(round((top + bottom) / 2, 1))
        if 0.3 <= right - left <= 0.8 and top - bottom > 3:
            vertical.append(((left + right) / 2, bottom, top))
    levels = sorted(horizontal, reverse=True)
    if len(levels) < 3:
        raise ValueError("Unrecognized KHL sanction table geometry")
    rows = []
    for top, bottom in zip(levels, levels[1:]):
        center = (top + bottom) / 2
        columns = [SANCTION_COLUMNS[0]]
        for nominal in SANCTION_COLUMNS[1:-1]:
            actual = next((edge for edge, first, last in vertical
                           if abs(edge - nominal) <= 1.6 and first < center < last), None)
            if actual is not None:
                columns.append(actual)
        columns.append(SANCTION_COLUMNS[-1])
        values = []
        for left, right in zip(columns, columns[1:]):
            value = clean(textpage.get_text_bounded(left + 0.8, bottom + 0.3, right - 0.8, top - 0.3))
            values.append(" ".join(value.split()))
        if len(values) == 4 and not any(abs(x - 312) < 1.6 for x in columns):
            values.insert(2, "")
        if not rows and len(values) == 5 and not any(re.search(r"\d", value) for value in values):
            values = ["Номер нарушения", "Нарушение правил", "Штраф (мин.)",
                      "Дисквалификация (количество Матчей)", "Денежный штраф (руб.)"]
        if any(values):
            rows.append(" | ".join(values))
    before = textpage.get_text_bounded(0, levels[0], page.get_width(), page.get_height())
    after = textpage.get_text_bounded(0, 0, page.get_width(), levels[-1])
    table_original = textpage.get_text_bounded(0, levels[-1], page.get_width(), levels[0])
    if Counter(re.findall(r"\d", table_original)) != Counter(re.findall(r"\d", "".join(rows))):
        raise ValueError("Numeric discrepancy while reconstructing KHL sanctions table")
    return before + "\n" + "\n".join(TABLE_LINE + row for row in rows) + "\n" + after


def use_layout(doc_id, page):
    return (
        doc_id == "khl-disciplinary" and 11 <= page <= 17
        or doc_id == "khl-sport" and page >= 70
        or doc_id == "iihf-rules" and 230 <= page <= 281
    )


def page_body(text, spec, page):
    lines = [clean(line) for line in text.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    header = IIHF_HEADER if spec["organization"] == "IIHF" else KHL_HEADERS[spec["document_id"]]
    printed = None
    section = None

    if page > 1 and lines and (lines[0] == header or lines[0].startswith(header + " – РАЗДЕЛ ")):
        lines.pop(0)
    if page > 1 and lines and lines[0] == str(page):
        printed = lines.pop(0)
    if page > 1 and lines and lines[0].startswith(header):
        running = re.fullmatch(re.escape(header) + r" – ((?:РАЗДЕЛ \d+)|(?:ПРИЛОЖЕНИЕ [IVX]+))", lines[0])
        if running:
            section = running.group(1)
            lines.pop(0)
            if lines and lines[0].isupper() and not DIVISION.match(lines[0]) and not ARTICLES["IIHF"].match(lines[0]):
                section += " · " + lines[0]
        elif lines[0] == header:
            lines.pop(0)
    # A running navigation label also occurs on the IIHF table of contents itself.
    if spec["organization"] == "IIHF" and page >= 32:
        while lines and (not lines[-1] or lines[-1] == "СОДЕРЖАНИЕ" or " РАЗДЕЛ · " in lines[-1]):
            lines.pop()
    return lines, printed, section


def collect_pages(file, spec):
    pages = []
    with pdf.PdfDocument(file) as document:
        if len(document) != spec["page_count"]:
            raise ValueError(f"Unexpected page count in {file}")
        for number in range(1, len(document) + 1):
            with closing(document[number - 1]) as page, closing(page.get_textpage()) as textpage:
                raw_text = textpage.get_text_bounded()
                source_text = (sanctions_table(page, textpage)
                               if spec["document_id"] == "khl-disciplinary" and 11 <= number <= 17
                               else raw_text)
                lines, printed, section = page_body(source_text, spec, number)
                if source_text != raw_text:
                    _, printed, _ = page_body(raw_text, spec, number)
                    if printed:
                        lines = [line for line in lines if line != printed]
                layout = use_layout(spec["document_id"], number)
                if layout and any(lines):
                    # Prefer the same text stream for identifying running headers and articles.
                    # The parallel positioned representation preserves table column alignment.
                    positioned = rows_with_columns(textpage)
                else:
                    positioned = None
                pages.append({"number": number, "printed": printed, "section": section,
                              "lines": lines, "raw_text": raw_text, "positioned": positioned})
    missing = [marker for marker in spec["cover_markers"] if marker not in pages[0]["raw_text"]]
    if missing:
        raise ValueError(f"Unexpected cover revision in {file}: {missing}")
    return pages


def reflow(lines):
    paragraphs = []
    buffer = []
    for line in lines:
        if not line or PARAGRAPH.match(line) or line.startswith(TABLE_LINE):
            if buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
        if line.startswith(TABLE_LINE):
            paragraphs.append(line.removeprefix(TABLE_LINE))
            continue
        if line:
            if buffer and buffer[-1].endswith("-"):
                # Keep the original hard hyphen and the line boundary for ambiguous compounds.
                paragraphs.append(" ".join(buffer))
                buffer = []
            buffer.append(line)
    if buffer:
        paragraphs.append(" ".join(buffer))
    return "\n".join(paragraphs)


def build_record(spec, pages, fragments, **fields):
    used = sorted({block["page"] for block in fragments})
    return {
        **{key: spec[key] for key in METADATA},
        "page_start": used[0],
        "page_end": used[-1],
        "pages": used,
        "printed_pages": {str(n): pages[n - 1]["printed"] for n in used if pages[n - 1]["printed"]},
        **fields,
        "text": "\n".join(block["text"] for block in fragments),
    }


def structure(spec, pages):
    units = []
    blocks = []
    lines = []
    section = None
    article = None
    kind = "front_matter"
    toc = spec["toc_pages"]
    org = spec["organization"]

    def append_page(number):
        text = reflow(lines)
        if text:
            blocks.append({"page": number, "text": text})
        lines.clear()

    def flush():
        if blocks:
            unit_id = f'{spec["document_id"]}:u{len(units) + 1:04d}'
            units.append(build_record(spec, pages, blocks.copy(), unit_id=unit_id,
                                      kind=kind, section=section, article=article,
                                      blocks=blocks.copy()))
            blocks.clear()

    for page in pages:
        number = page["number"]
        if number == 1 or (toc and toc[0] <= number <= toc[1]):
            flush()
            kind = "cover" if number == 1 else "contents"
            lines.extend(page["lines"])
            append_page(number)
            flush()
            kind = "front_matter"
            continue

        if page["section"] and page["section"] != section:
            old_base = section.split(" · ", 1)[0] if section else None
            if page["section"].split(" · ", 1)[0] != old_base:
                flush()
                article = None
                kind = "section"
            section = page["section"]

        if spec["document_id"] == "khl-terms":
            flush()
            blocks.append({"page": number, "text": "\n".join(page["lines"])})
            kind = "glossary_page"
            flush()
            continue

        for line in page["lines"]:
            division = DIVISION.match(line)
            article_heading = ARTICLES[org].match(line)
            if division or article_heading:
                append_page(number)
                flush()
                if division:
                    old_base = section.split(" · ", 1)[0] if section else None
                    if org != "IIHF" or not old_base or not old_base.startswith(division[0].strip()):
                        section = line
                    article = None
                    kind = "section"
                else:
                    article = article_heading[1]
                    kind = "rule" if org == "IIHF" else "article"
            lines.append(line)
        append_page(number)
        if kind == "front_matter":
            flush()
    flush()
    return units


def break_block(text):
    while len(text) > MAX_CHARS:
        boundary = text.rfind("\n", TARGET_CHARS, MAX_CHARS + 1)
        if boundary < 0:
            boundary = text.rfind(" ", TARGET_CHARS, MAX_CHARS + 1)
        if boundary < 0:
            # Search earlier for sparse paragraphs. Hard split only an oversized token.
            boundary = max(text.rfind("\n", 0, MAX_CHARS + 1),
                           text.rfind(" ", 0, MAX_CHARS + 1), 0) or MAX_CHARS
        yield text[:boundary].rstrip()
        text = text[boundary:].lstrip()
    if text:
        yield text


def chunks_for(spec, pages, units):
    for unit in units:
        # Keep covers and contents available for dataset authors, outside retrieval.
        if unit["kind"] in {"cover", "contents", "glossary_page"}:
            continue
        pending = []
        length = 0
        index = 0

        def emit():
            nonlocal index
            index += 1
            return build_record(spec, pages, pending,
                                chunk_id=f'{unit["unit_id"]}:c{index:03d}',
                                unit_id=unit["unit_id"], section=unit["section"],
                                article=unit["article"])

        for block in unit["blocks"]:
            for part in break_block(block["text"]):
                if pending and length + len(part) + 1 > MAX_CHARS:
                    yield emit()
                    pending = []
                    length = 0
                pending.append({"page": block["page"], "text": part})
                length += len(part) + (len(pending) > 1)
        if pending:
            yield emit()


def strip_number(text, page):
    lines = text.splitlines()
    return "\n".join(line for line in lines if line.strip() != str(page))


# Two rows in the supplied glossary skip part of a definition at a page break.
# Scope the replacement to the checksum-verified PDF and exact boundary anchors.
GLOSSARY_CORRECTIONS = {
    "KHL-TERM-036": ("Команда клуба ВХЛ, принимающая участие в Чемпионате",
                     "находящихся на Контракте с Клубом КХЛ"),
    "KHL-TERM-052": ("Специально выделенное помещение в Спортсооружении",
                     "медицинской помощи"),
}


def correct_glossary(row, columns):
    anchors = GLOSSARY_CORRECTIONS.get(row["chunk_id"])
    if not anchors:
        return None
    start, end = anchors
    page = row["page"]
    first = columns[page][1]
    second = columns[page + 1][1]
    if first.count(start) != 1 or end not in second:
        raise ValueError(f"Unable to verify correction: {row['chunk_id']}")
    return [
        {"page": page, "text": row["term"] + "\n" + reflow(first[first.index(start):].splitlines())},
        {"page": page + 1, "text": reflow(second[:second.index(end) + len(end)].splitlines())},
    ]


def audit_terms(file, spec, pages):
    terms = [json.loads(line) for line in file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    duplicates = [key for key, n in Counter(row["chunk_id"] for row in terms).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate glossary identifiers: {duplicates}")
    columns = {}
    with pdf.PdfDocument(file.with_name(spec["file_name"])) as doc:
        for i in range(2, len(doc) + 1):
            with closing(doc[i - 1]) as p, closing(p.get_textpage()) as tp:
                height = p.get_height()
                columns[i] = tuple(strip_number(tp.get_text_bounded(*box), i) for box in
                                      [(51, 42, 209, height - 46), (208, 42, 546, height - 46)])
    normalized = {i: tuple(map(normalize_for_comparison, parts)) for i, parts in columns.items()}
    records = []
    review = []
    corrected = []
    for row in terms:
        n = row["page"]
        # 'page' in the existing glossary marks an editorial reference and can be
        # the ending page for a definition printed across a page break.
        if not 2 <= n <= len(pages) or row["doc_id"] != "khl_terms" or row["edition"] != spec["document_version"]:
            raise ValueError(f"Unexpected glossary source: {row['chunk_id']}")
        term, definition = (normalize_for_comparison(row[key]) for key in ("term", "definition"))
        candidates = [(n, n), (n - 1, n), (n, n + 1)]
        matches = [(a, b) for a, b in candidates if a in normalized and b in normalized
                   and term in "".join(normalized[i][0] for i in range(a, b + 1))
                   and definition in "".join(normalized[i][1] for i in range(a, b + 1))]
        if not matches:
            evidence = correct_glossary(row, columns)
            if evidence is None:
                review.append({"legacy_chunk_id": row["chunk_id"], "legacy_page": n})
                continue
            corrected.append({"legacy_chunk_id": row["chunk_id"], "pages": [n, n + 1]})
        else:
            a, b = matches[0]
            by_page = {a: [], b: []}
            for column, key in enumerate(("term", "definition")):
                value = row[key]
                letters = list(re.finditer(r"\w", value))
                left = normalized[a][column]
                full = left + (normalized[b][column] if a != b else "")
                index = full.index(normalize_for_comparison(value))
                cut = len(left) - index
                if a == b or cut >= len(letters):
                    by_page[a].append(value)
                elif cut <= 0:
                    by_page[b].append(value)
                else:
                    boundary = letters[cut].start()
                    by_page[a].append(value[:boundary].rstrip())
                    by_page[b].append(value[boundary:].lstrip())
            evidence = [{"page": n, "text": "\n".join(by_page[n])} for n in sorted(by_page) if by_page[n]]
        result = build_record(spec, pages, evidence, unit_id=f'{spec["document_id"]}:{row["chunk_id"]}',
                              kind="definition", section="Термины, определения и сокращения",
                              article=None, blocks=evidence, aliases=row["aliases"],
                              legacy_chunk_id=row["chunk_id"],
                              amendments=row["amendments"], abbr=row["abbr"])
        records.append(result)
    return records, {"entries": len(terms), "verified_legacy": len(records) - len(corrected),
                     "corrected_from_pdf": corrected, "review": review}


def write_jsonl(file, rows):
    with file.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate(rows, ids, page_counts):
    by_id = {}
    for row in rows:
        key = row[ids]
        pages = row["pages"]
        if key in by_id:
            raise ValueError(f"Duplicate identifier: {key}")
        if (not row["text"].strip() or not all(row.get(k) for k in METADATA)
                or not pages or pages != sorted(set(pages))
                or row["page_start"] != pages[0] or row["page_end"] != pages[-1]
                or not 1 <= pages[0] <= pages[-1] <= page_counts[row["document_id"]]
                or not set(row["printed_pages"]).issubset({str(n) for n in pages})
                or not row["source_url"].startswith("https://")):
            raise ValueError(f"Invalid record: {key}")
        by_id[key] = row
    return by_id


def ingest(manifest, raw, output):
    spec_list = manifest["documents"]
    terms_file = read_verified(raw, manifest["terms"])
    all_units = []
    all_chunks = []
    layouts = []
    stats = []
    glossary_audit = {}
    for spec in spec_list:
        pages = collect_pages(read_verified(raw, spec), spec)
        units = structure(spec, pages)
        chunks = list(chunks_for(spec, pages, units))
        candidates = [p for p in pages if p["positioned"]]
        for p in candidates:
            layouts.append({"document_id": spec["document_id"], "page": p["number"],
                            "source_url": spec["source_url"], "text": p["positioned"]})
        if spec["document_id"] == "khl-terms":
            definitions, glossary_audit = audit_terms(terms_file, spec, pages)
            units.extend(definitions)
            chunks.extend(chunks_for(spec, pages, definitions))
            # A page fallback preserves access to all original text and provides
            # retrieval for rows that could not be verified against both columns.
            review_pages = {n for x in glossary_audit["review"]
                            for n in range(x["legacy_page"] - 1, x["legacy_page"] + 2)}
            for unit in units:
                if unit["kind"] == "glossary_page" and unit["page_start"] in review_pages:
                    chunks.extend(chunks_for(spec, pages, [{**unit, "kind": "glossary_review"}]))
        covered = {p for unit in units for p in unit["pages"]}
        missing = [p["number"] for p in pages if p["number"] not in covered]
        blank = [p["number"] for p in pages if not p["raw_text"].strip()]
        if set(missing) - set(blank):
            raise ValueError(f"Unexpected loss of pages for {spec['document_id']}: {missing}")
        stats.append({"document_id": spec["document_id"], "pdf_pages": len(pages),
                      "pages_with_text_layer": len(pages) - len(blank), "empty_pdf_pages": blank,
                      "pages_in_documents": len(covered), "pages_missing_from_documents": missing,
                      "pages_with_printed_number": sum(bool(p["printed"]) for p in pages),
                      "units": len(units), "chunks": len(chunks), "positioned_pages": len(candidates),
                      "unit_kinds": dict(sorted(Counter(u["kind"] for u in units).items()))})
        all_units.extend(units)
        all_chunks.extend(chunks)

    counts = {spec["document_id"]: spec["page_count"] for spec in spec_list}
    units_by_id = validate(all_units, "unit_id", counts)
    validate(all_chunks, "chunk_id", counts)
    chunks_by_unit = {}
    for chunk in all_chunks:
        unit = units_by_id[chunk["unit_id"]]
        chunks_by_unit.setdefault(chunk["unit_id"], []).append(chunk["text"])
        if (len(chunk["text"]) > MAX_CHARS or chunk["document_id"] != unit["document_id"]
                or not set(chunk["pages"]).issubset(unit["pages"])):
            raise ValueError(f"Invalid chunk relationship: {chunk['chunk_id']}")
    for unit_id, chunks in chunks_by_unit.items():
        if "".join("".join(chunks).split()) != "".join(units_by_id[unit_id]["text"].split()):
            raise ValueError(f"Chunks omit or duplicate text: {unit_id}")
    duplicate_chunks = Counter(normalize_for_comparison(row["text"]) for row in all_chunks)
    lengths = sorted(len(row["text"]) for row in all_chunks)
    quality = {"documents": stats, "glossary": glossary_audit,
               "total_pdf_pages": sum(counts.values()), "units": len(all_units), "chunks": len(all_chunks),
               "chunk_chars": {"min": lengths[0], "median": median(lengths),
                               "p90": lengths[(9 * len(lengths) - 1) // 10], "max": lengths[-1]},
               "duplicate_chunk_groups": sum(n > 1 for n in duplicate_chunks.values())}
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".ingestion-") as directory:
        tmp = Path(directory)
        write_jsonl(tmp / "documents.jsonl", all_units)
        write_jsonl(tmp / "chunks.jsonl", all_chunks)
        write_jsonl(tmp / "positioned_pages.jsonl", layouts)
        (tmp / "quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
        for file in sorted(tmp.iterdir()):
            file.replace(output / file.name)
    return quality


def main():
    parser = argparse.ArgumentParser(description="Build the hockey QA corpus from verified PDF editions")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.json")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    try:
        stats = ingest(manifest, args.raw, args.out)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{stats['total_pdf_pages']} PDF pages, {stats['units']} units, {stats['chunks']} chunks")
