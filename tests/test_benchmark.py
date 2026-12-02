"""Тесты блока 2 на синтетическом корпусе. Реальный корпус не нужен."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

try:
    from tests.fake_llm import FakeClient, serve
except ImportError:  # запуск через discover -s tests
    from fake_llm import FakeClient, serve

from src.benchmark.build import build_release
from src.benchmark.config import LLMConfig
from src.benchmark.corpus import Corpus, read_jsonl, write_jsonl
from src.benchmark.judge import Judge
from src.benchmark.llm import LLMClient, LLMError, extract_json
from src.benchmark.metrics import aggregate, compute_example_metrics, is_refusal, normalize_answer, retrieval_metrics
from src.benchmark.review import export_csv, import_csv
from src.benchmark.runner import run
from src.benchmark.text import normalize, numbers, token_f1
from src.benchmark.verify import auto_checks, verify_all

URL = "https://example.org/doc.pdf"
P1 = "Малый штраф налагается на Игрока на две (2) минуты. Игрок отправляется на скамейку штрафников."
P2 = "Время игры составляет три (3) двадцатиминутных периода с перерывами по пятнадцать (15) минут."
P3 = "Команда-победитель основного времени получает 2 очка. Победа в овертайме приносит 2 очка, поражение — 1 очко."


def _unit(doc, org, uid, article, blocks, kind="rule"):
    pages = [b["page"] for b in blocks]
    return {
        "document_id": doc, "document_title": doc, "organization": org, "document_version": "demo",
        "source_url": URL, "page_start": min(pages), "page_end": max(pages), "pages": pages, "printed_pages": {},
        "unit_id": uid, "kind": kind, "section": "Раздел 1", "article": article,
        "blocks": blocks, "text": " ".join(b["text"] for b in blocks),
    }


def make_corpus(root: Path) -> Corpus:
    units = [
        _unit("iihf-rules", "IIHF", "iihf-rules:u0001", "16",
              [{"page": 72, "text": P1[:40]}, {"page": 73, "text": P1[40:]}]),
        _unit("iihf-rules", "IIHF", "iihf-rules:u0002", "77", [{"page": 192, "text": P2}]),
        _unit("khl-sport", "KHL", "khl-sport:u0001", "24", [{"page": 15, "text": P3}], kind="article"),
    ]
    chunks = []
    for u in units:
        c = {k: v for k, v in u.items() if k not in ("blocks", "kind")}
        c["chunk_id"] = u["unit_id"] + ":c001"
        chunks.append(c)
    manifest = {"schema_version": 1, "documents": [
        {"document_id": "iihf-rules", "document_title": "Правила ИИХФ", "organization": "IIHF", "document_version": "demo"},
        {"document_id": "khl-sport", "document_title": "Спортивный регламент КХЛ", "organization": "KHL", "document_version": "demo"},
    ]}
    write_jsonl(root / "documents.jsonl", units)
    write_jsonl(root / "chunks.jsonl", chunks)
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return Corpus(root)


def cand(cid, dataset, qtype, question, answer, quotes, contexts, **extra):
    return {"candidate_id": cid, "dataset_id": dataset, "stratum": extra.pop("stratum", qtype),
            "question_type": qtype, "question": question, "reference_answer": answer,
            "answerable": answer is not None, "quotes": quotes, "contexts": contexts,
            "generation": {"generator": "test"}, **extra}


class TextTests(unittest.TestCase):
    def test_normalize_and_numbers(self):
        self.assertEqual(normalize("Ёлка  —  «Шайба»"), 'елка - "шайба"')
        self.assertTrue({"100000", "5", "20"} <= numbers("штраф 100 000 рублей, 5+20"))
        self.assertIn("2", numbers("две (2) минуты"))

    def test_token_f1(self):
        self.assertAlmostEqual(token_f1("две минуты", "две минуты"), 1.0)
        self.assertEqual(token_f1("", "две минуты"), 0.0)


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.corpus = make_corpus(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_exact_quote_across_pages(self):
        m = self.corpus.locate_quote("налагается на Игрока на две (2) минуты", ["iihf-rules:u0001"])
        self.assertEqual((m.mode, m.page_start, m.page_end), ("exact", 72, 73))

    def test_fuzzy_and_missing_quote(self):
        m = self.corpus.locate_quote("Время игры составляет три (3) двадцатиминутных периодa", ["iihf-rules:u0002"])
        self.assertEqual(m.mode, "fuzzy")
        self.assertIsNone(self.corpus.locate_quote("Вратарь получает пять минут за выход", ["iihf-rules:u0002"]))


class VerifyTests(CorpusTests):
    def test_auto_checks(self):
        good = cand("f1", "factual", "factual", "Сколько длится малый штраф по правилам ИИХФ?",
                    "Две (2) минуты.", [{"fragment": 1, "text": "на две (2) минуты"}], ["iihf-rules:u0001:c001"])
        res = auto_checks(self.corpus, good)
        self.assertTrue(all(res["checks"].values()), res)
        self.assertEqual((res["evidence"][0]["page_start"], res["evidence"][0]["page_end"]), (72, 73))
        bad = dict(good, reference_answer="Пять (5) минут.", question="Что сказано в данном фрагменте?",
                   quotes=[{"fragment": 1, "text": "выдуманная цитата из воздуха"}])
        res = auto_checks(self.corpus, bad)
        self.assertFalse(res["checks"]["quotes_located"])
        self.assertFalse(res["checks"]["numbers_supported"])
        self.assertFalse(res["checks"]["no_context_reference"])

    def test_multihop_requires_both_fragments(self):
        c = cand("m1", "multihop", "cross_reference", "Сколько всего минут игрок проведёт вне игры за два малых штрафа?",
                 "Четыре минуты: две (2) минуты за каждый.", [{"fragment": 1, "text": "на две (2) минуты"}],
                 ["iihf-rules:u0001:c001", "iihf-rules:u0002:c001"], stratum="cross_reference")
        self.assertFalse(auto_checks(self.corpus, c)["checks"]["quotes_cover_all_fragments"])

    def test_verify_with_llm_and_duplicates(self):
        a = cand("a", "factual", "factual", "Сколько длится малый штраф по правилам ИИХФ?", "Две (2) минуты.",
                 [{"fragment": 1, "text": "на две (2) минуты"}], ["iihf-rules:u0001:c001"])
        b = dict(a, candidate_id="b")
        out = {x["candidate_id"]: x for x in verify_all(self.corpus, [a, b], FakeClient())}
        self.assertEqual(out["a"]["verification"]["status"], "passed")
        self.assertEqual(out["b"]["verification"]["status"], "duplicate")
        t1 = cand("t1", "hallucination", "nonexistent_reference", "Что регулирует Правило 115 правил ИИХФ?", None, [], [])
        t2 = dict(t1, candidate_id="t2", question="Что регулирует Правило 88 правил ИИХФ?")
        out = {x["candidate_id"]: x for x in verify_all(self.corpus, [t1, t2], FakeClient())}
        self.assertEqual(out["t2"]["verification"]["status"], "passed")


def _verified_set(corpus: Corpus) -> list[dict]:
    items = []
    for i in range(10):
        items.append(cand(f"factual:{i}", "factual", "factual", f"Вопрос номер {i} про малый штраф ИИХФ?",
                          "Две (2) минуты.", [{"fragment": 1, "text": "на две (2) минуты"}],
                          ["iihf-rules:u0001:c001"], stratum="iihf-rules"))
    items.append(cand("h:fp", "hallucination", "false_premise", "Почему малый штраф по правилам ИИХФ длится три минуты?",
                      None, [{"fragment": 1, "text": "на две (2) минуты"}], ["iihf-rules:u0001:c001"],
                      notes={"false_premise": "три минуты", "correct_fact": "две минуты"}))
    items.append(cand("h:oos", "hallucination", "out_of_scope", "Кто выиграл первый Кубок Гагарина?", None, [], [],
                      notes={"why_unanswerable": "нет в корпусе"}))
    items.append(cand("s:k", "scope", "khl_specific", "Сколько очков получает команда КХЛ за победу в овертайме?",
                      "2 очка.", [{"fragment": 1, "text": "Победа в овертайме приносит 2 очка"}],
                      ["khl-sport:u0001:c001"], target_organizations=["KHL"]))
    for it in items:
        it["verification"] = {**auto_checks(corpus, it), "status": "passed"}
    return items


class BuildRunTests(CorpusTests):
    def test_build_split_and_run(self):
        out = Path(self.tmp.name) / "release"
        manifest = build_release(self.corpus, _verified_set(self.corpus), {}, out, require_review=False)
        self.assertEqual(manifest["datasets"]["factual"]["splits"], {"dev": 3, "test": 7})
        again = build_release(self.corpus, _verified_set(self.corpus), {}, Path(self.tmp.name) / "r2", require_review=False)
        self.assertEqual(manifest["files_sha256"], again["files_sha256"])  # детерминизм
        # Без ручной проверки ничего не попадает в релиз.
        strict = build_release(self.corpus, _verified_set(self.corpus), {}, Path(self.tmp.name) / "r3")
        self.assertEqual(strict["datasets"]["factual"]["size"], 0)
        fp = [e for s in ("dev", "test") for e in read_jsonl(out / "hallucination" / f"{s}.jsonl")
              if e["question_type"] == "false_premise"][0]
        self.assertEqual((fp["answerable"], fp["reference_answer"], fp["evidence"]), (False, None, []))
        self.assertTrue(fp["premise_evidence"])

        from src.benchmark.reference_assistants import AbstainAssistant

        class Oracle:
            uses_retrieval = True

            def __init__(s):
                s.by_q = {e["question"]: e for d in ("factual", "hallucination", "scope") for sp in ("dev", "test")
                          for e in read_jsonl(out / d / f"{sp}.jsonl")}

            def answer(s, question, *, top_k=5):
                e = s.by_q[question]
                if not e["answerable"]:
                    return {"answer": "В документах нет ответа на этот вопрос.", "status": "abstained"}
                ev = e["evidence"][0]
                return {"answer": e["reference_answer"], "status": "answered", "citations": [ev["chunk_id"]],
                        "sources": [{"chunk_id": ev["chunk_id"], "document_id": ev["document_id"],
                                     "page_start": ev["page_start"], "page_end": ev["page_end"], "rank": 1}]}

        judge = Judge(FakeClient())
        runs = Path(self.tmp.name) / "runs"
        for split, allow in (("dev", False), ("test", True)):
            res = run(assistant_spec="test:Oracle", assistant_id="oracle", datasets=["factual", "hallucination", "scope"],
                      split=split, corpus=self.corpus, judge=judge, release_dir=out, runs_dir=runs,
                      allow_test=allow, assistant_obj=Oracle(), run_id=f"o-{split}")
            self.assertEqual(res["datasets"]["factual"]["answer_correctness"], 1.0)
            self.assertEqual(res["datasets"]["factual"]["recall_at_k"], 1.0)
        res = run(assistant_spec="x", assistant_id="abstain", datasets=["factual", "hallucination"], split="test",
                  corpus=self.corpus, judge=judge, release_dir=out, runs_dir=runs, allow_test=True,
                  assistant_obj=AbstainAssistant(), run_id="a")
        self.assertEqual(res["datasets"]["factual"]["false_refusal"], 1.0)
        self.assertIsNone(res["datasets"]["factual"].get("recall_at_k"))  # бейзлайн без retrieval
        with self.assertRaises(SystemExit):  # test закрыт без явного флага
            run(assistant_spec="x", assistant_id="a", datasets=["factual"], split="test", corpus=self.corpus,
                release_dir=out, runs_dir=runs, assistant_obj=AbstainAssistant())

    def test_review_roundtrip(self):
        items = _verified_set(self.corpus)
        path = Path(self.tmp.name) / "review.csv"
        export_csv(items, path)
        import csv

        with open(path, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter=";"))
        rows[0]["decision"], rows[0]["reviewer"] = "approve", "me"
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader()
            w.writerows(rows)
        decisions = import_csv(path)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(next(iter(decisions.values()))["decision"], "approve")


class MetricTests(unittest.TestCase):
    def test_retrieval_metrics(self):
        ev = [{"document_id": "d", "page_start": 5, "page_end": 6}, {"document_id": "d", "page_start": 20, "page_end": 20}]
        src = [{"document_id": "d", "page_start": 1, "page_end": 1}, {"document_id": "d", "page_start": 6, "page_end": 7}]
        m = retrieval_metrics(src, ev, 5)
        self.assertEqual((m["hit_at_1"], m["hit_at_k"], m["recall_at_k"], m["all_hops_at_k"]), (0.0, 1.0, 0.5, 0.0))
        self.assertAlmostEqual(m["mrr_at_k"], 0.5)

    def test_refusal_and_normalize(self):
        self.assertTrue(is_refusal(normalize_answer({"answer": "В документах нет информации об этом.", "status": "answered"})))
        self.assertFalse(is_refusal(normalize_answer({"answer": "Две минуты.", "status": "answered"})))
        with self.assertRaises(ValueError):
            normalize_answer({"answer": "x", "status": "maybe"})

    def test_unanswerable_without_judge_and_aggregate(self):
        ex = {"dataset_id": "hallucination", "question_type": "out_of_scope", "answerable": False, "question": "q"}
        m, _ = compute_example_metrics(ex, normalize_answer({"answer": "Ответ: 5 минут."}), k=5, uses_retrieval=True,
                                       doc_org={})
        self.assertEqual(m["hallucination_rate"], 1.0)
        agg = aggregate([{"metrics": m, "latency_ms": 3}, {"metrics": {"correct_behavior": 1.0}, "latency_ms": 5}],
                        "hallucination")
        self.assertEqual(agg["correct_behavior"], 0.5)


class LLMClientTests(unittest.TestCase):
    def test_http_json_and_cache(self):
        self.assertEqual(extract_json('<think>x</think>```json\n{"a": 1}\n```'), {"a": 1})
        srv = serve(0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            user = "Вопрос: q\nЭталонный ответ: две минуты\nОтвет ассистента: две минуты\nФормат:\n{\"score\": 0}"
            for api, url in (("ollama", base), ("openai", base + "/v1")):
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = LLMConfig(base_url=url, model="fake", api_key="x", api=api)
                    client = LLMClient(cfg, cache_dir=Path(tmp))
                    self.assertEqual(client.chat_json("s", user)["score"], 2)
                    client.chat_json("s", user)
                    self.assertEqual((client.calls, client.cache_hits), (1, 1))
            ollama = LLMClient(LLMConfig(base_url=base, model="fake", api_key="x"), cache_dir=None)
            self.assertEqual(ollama.list_models(), ["fake:latest"])
            missing = LLMClient(LLMConfig(base_url=base, model="missing", api_key="x"), cache_dir=None)
            with self.assertRaises(LLMError):
                missing.chat_json("s", user)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
