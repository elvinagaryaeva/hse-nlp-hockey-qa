import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
from src.assistants import REGISTRY, create_assistant
from src.assistants.retrieval import Index, fuse
from src.benchmark.runner import load_assistant


def fixture(folder):
    examples = [
        ("KHL", "Пример КХЛ", "В учебном протоколе цвет жетона синий."),
        ("IIHF", "Пример ИИХФ", "В учебном протоколе цвет жетона красный."),
        ("KHL", "Пример КХЛ", "Секретарь заполняет учебную ведомость."),
    ]
    rows = [
        dict(
            chunk_id=f"demo-{i}",
            text=text,
            document_id=org.lower(),
            organization=org,
            document_title=title,
            document_version="demo",
            source_url="https://example.org/doc.pdf",
            page_start=i + 1,
            page_end=i + 1,
        )
        for i, (org, title, text) in enumerate(examples)
    ]
    (Path(folder) / "chunks.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


class MockEncoder:
    def encode(self, texts):
        return np.array(
            [[1.0, 0.0] if "жетон" in text else [0.0, 1.0] for text in texts]
        )


class Client:
    def chat_json(self, system, user):
        rows = json.loads(user).get("chunks", [])
        ids = [r["chunk_id"] for r in rows]
        if "ranking" in system:
            return {"ranking": list(reversed(ids))}
        return {"status": "answered", "answer": "Учебный ответ", "citations": ids[:1]}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        fixture(self.folder)

    def test_all_via_runner(self):
        with (
            patch.object(
                Index, "encoder", new_callable=PropertyMock, return_value=MockEncoder()
            ),
            patch("src.assistants.retrieval.ROOT", Path(self.folder)),
        ):
            for name, cls in REGISTRY.items():
                with self.subTest(name=name):
                    assistant = load_assistant(
                        "src.assistants:" + cls.__name__,
                        {"corpus_dir": self.folder, "client": Client()},
                    )
                    answer = assistant.answer("Какой цвет жетона в КХЛ?", top_k=2)
                    self.assertEqual(answer["status"], "answered")
                    if assistant.uses_retrieval:
                        self.assertTrue(answer["citations"])
                        self.assertLessEqual(len(answer["sources"]), 2)
                        for rank, src in enumerate(answer["sources"], 1):
                            self.assertEqual(src["rank"], rank)
                            self.assertTrue(
                                src["source_url"].endswith(
                                    "#page=" + str(src["page_start"])
                                )
                            )
                            if name == "routed":
                                self.assertEqual(src["document_id"], "khl")
                    else:
                        self.assertEqual(
                            (answer["citations"], answer["sources"]), ([], [])
                        )

    def test_unsupported_citation(self):
        class Bad(Client):
            def chat_json(self, *args):
                return {
                    "answer": "Ответ",
                    "status": "answered",
                    "citations": ["missing"],
                }

        a = create_assistant("bm25", corpus_dir=self.folder, client=Bad())
        self.assertEqual(a.answer("жетон")["status"], "abstained")
        self.assertEqual(a.answer("xyz")["sources"], [])
        with self.assertRaises(ValueError):
            a.answer(" ", top_k=0)

    def test_retries_invalid_answer_format(self):
        client = Mock()
        client.chat_json.side_effect = [
            {"answer": "Синий", "status": "ok"},
            {"answer": "Синий", "status": "answered", "citations": ["demo-0"]},
        ]
        assistant = create_assistant("bm25", corpus_dir=self.folder, client=client)
        with patch.object(assistant.index, "search", return_value=["demo-0"]):
            answer = assistant.answer("жетон")
        self.assertEqual(answer["answer"], "Синий")
        self.assertEqual(answer["citations"], ["demo-0"])
        self.assertIn("поле status", client.chat_json.call_args.args[0])

    def test_rerank_repairs_invalid_ids_using_positions(self):
        client = Mock()
        client.chat_json.side_effect = [{"ranking": ["unknown"]}, {"ranking": [2, 2, 99]}]
        assistant = create_assistant("rerank", corpus_dir=self.folder, client=client)
        with patch.object(assistant.index, "search", return_value=["demo-0", "demo-1"]):
            self.assertEqual(assistant.retrieve("жетон", 2), ["demo-1", "demo-0"])

    def test_fusion(self):
        self.assertEqual(fuse(["a", "b"], ["b", "c"])[0], "b")
