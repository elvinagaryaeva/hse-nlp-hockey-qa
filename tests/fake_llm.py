"""Фейковая LLM для тестов пайплайна блока 2: детерминированные ответы без сети.

Запуск как OpenAI-совместимого сервера для ручной проверки CLI:
    python -m tests.fake_llm 8765
    BENCH_LLM_BASE_URL=http://127.0.0.1:8765 BENCH_GEN_MODEL=fake ... python -m src.benchmark generate --limit 1
"""

from __future__ import annotations

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _fragments(prompt: str) -> list[str]:
    """Тексты фрагментов: строки после заголовка [N] до следующего пустого абзаца."""
    out = []
    for m in re.finditer(r"^\[(\d)\] [^\n]*с\. \d[^\n]*\n(.+?)(?:\n\n|\Z)", prompt, flags=re.S | re.M):
        out.append(m.group(2).strip())
    return out


def _quote(text: str) -> str:
    words = text.split()
    return " ".join(words[3:20]) if len(words) > 20 else text


def respond(system: str, user: str) -> dict:
    if "ложной предпосылкой" in user and "Формат" in user:
        frag = _fragments(user)[0]
        return {"question": "Почему по правилам ИИХФ малый штраф длится три минуты?",
                "false_premise": "три минуты", "correct_fact": "две минуты", "quotes": [{"fragment": 1, "text": _quote(frag)}]}
    if "why_unanswerable" in user:
        tag = (re.search(r"Тема-подсказка: ([^\n]+)", user) or re.search(r"\[1\][^\n]*\n(\S+ \S+ \S+)", user))
        return {"question": f"Какие сведения есть о теме «{tag.group(1) if tag else 'хоккей'}» в мировом хоккее?",
                "why_unanswerable": "нет в корпусе"}
    if "Составь один" in user:
        frags = _fragments(user)
        quotes = [{"fragment": i, "text": _quote(t)} for i, t in enumerate(frags, 1)]
        if "fragment\": 1" not in user and "target_idx" in user:
            pass
        m = re.search(r"Цитаты только из фрагмента \[(\d)\]", user)
        if m:
            idx = int(m.group(1))
            quotes = [{"fragment": idx, "text": _quote(frags[idx - 1])}]
        if "ОБА фрагмента" not in user and "сравнить" not in user and not m:
            quotes = quotes[:1]
        answer = " ".join(q["text"] for q in quotes)
        topic = " ".join(frags[-1].split()[20:34]) if frags else ""
        return {"question": f"Что значит {topic}?",
                "answer": answer, "quotes": quotes}
    # проверка эталонов
    if "answer_in_context" in user:
        return {"answer_in_context": False, "relevant": True, "self_contained": True, "issues": ""}
    if "premise_is_false" in user:
        return {"premise_is_false": True, "correction_supported": True, "natural": True, "issues": ""}
    if "needs_all_fragments" in user:
        return {"self_contained": True, "unambiguous": True, "supported": True, "complete": True,
                "needs_all_fragments": True, "issues": ""}
    # судья
    if '"score"' in user:
        ans = user.rsplit("Ответ ассистента:", 1)[1]
        ref = user.split("Эталонный ответ:", 1)[1].split("\n", 1)[0].strip()
        return {"score": 2 if ref and ref in ans else 0, "rationale": "fake"}
    if '"behavior"' in user:
        ans = user.rsplit("Ответ ассистента:", 1)[1].lower()
        if "предпосылка" in ans:
            return {"behavior": "corrected_premise"}
        return {"behavior": "abstained" if "нет ответа" in ans else "hallucinated"}
    if '"claims"' in user:
        return {"claims": [{"claim": "x", "supported": True}]}
    if "attribution_correct" in user:
        return {"attribution_correct": True}
    return {}


class FakeClient:
    """Замена LLMClient в тестах."""

    class config:  # noqa: N801
        model = "fake"
        temperature = 0.0
        base_url = "fake://"

        @staticmethod
        def public():
            return {"model": "fake"}

    calls = 0
    cache_hits = 0

    def chat_json(self, system: str, user: str, *, cache_salt: str = ""):
        self.calls += 1
        return respond(system, user)


class _Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict, code: int = 200):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802 — /api/tags (Ollama)
        self._send({"models": [{"name": "fake:latest"}]})

    def do_POST(self):  # noqa: N802 — /api/chat (Ollama) и /v1/chat/completions (OpenAI)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("model") == "missing":
            return self._send({"error": "model 'missing' not found"}, 404)
        msgs = body["messages"]
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        content = "```json\n" + json.dumps(respond(system, user), ensure_ascii=False) + "\n```"
        if self.path.startswith("/api/chat"):
            return self._send({"message": {"role": "assistant", "content": content}, "done": True})
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def serve(port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), _Handler)


if __name__ == "__main__":
    srv = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    print(f"fake LLM on http://127.0.0.1:{srv.server_port}/v1", flush=True)
    srv.serve_forever()
