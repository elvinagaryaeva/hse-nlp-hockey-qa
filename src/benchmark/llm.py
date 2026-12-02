"""Клиент OpenAI-совместимого Chat Completions API (Ollama, vLLM, OpenAI) с дисковым кэшем."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import LLM_CACHE_DIR, LLMConfig


class LLMError(RuntimeError):
    pass


def extract_json(text: str):
    """Достаёт первый JSON-объект или массив из ответа модели (с учётом ```json и <think>)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"Не удалось разобрать JSON: {text[:300]!r}")


class LLMClient:
    def __init__(self, config: LLMConfig, *, cache_dir: Path | None = LLM_CACHE_DIR, retries: int = 3):
        self.config = config
        self.cache_dir = cache_dir
        self.retries = retries
        self.calls = 0
        self.cache_hits = 0

    def _key(self, messages: list[dict], extra: dict) -> str:
        payload = json.dumps(
            {"cfg": self.config.public(), "messages": messages, "extra": extra},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], *, json_mode: bool = True, cache_salt: str = "") -> str:
        key = self._key(messages, {"json": json_mode, "salt": cache_salt})
        path = self.cache_dir / key[:2] / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["content"]
        cfg = self.config
        if cfg.api == "ollama":
            url = f"{cfg.base_url}/api/chat"
            body = {
                "model": cfg.model,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {"temperature": cfg.temperature, "seed": cfg.seed, "num_ctx": cfg.num_ctx,
                            "num_predict": cfg.max_tokens},
            }
            if cfg.think is not None:
                body["think"] = cfg.think
            if json_mode:
                body["format"] = "json"
        else:
            url = f"{cfg.base_url}/chat/completions"
            body = {
                "model": cfg.model,
                "messages": messages,
                "temperature": cfg.temperature,
                "seed": cfg.seed,
                "max_tokens": cfg.max_tokens,
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}"},
        )
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if cfg.api == "ollama":
                    content = data["message"]["content"]
                else:
                    content = data["choices"][0]["message"]["content"]
                self.calls += 1
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(
                        json.dumps({"config": self.config.public(), "messages": messages, "content": content},
                                   ensure_ascii=False),
                        encoding="utf-8",
                    )
                return content
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                if exc.code < 500:  # 404 — модель не скачана, 400 — неверный запрос: повтор не поможет
                    raise LLMError(f"LLM недоступна ({cfg.base_url}, {cfg.model}): HTTP {exc.code} {detail}") from exc
                last = exc
                time.sleep(2 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last = exc
                reason = getattr(exc, "reason", None)
                if isinstance(reason, (ConnectionRefusedError, OSError)) and not isinstance(reason, TimeoutError):
                    break  # сервер не запущен — повторять бессмысленно
                time.sleep(2 * (attempt + 1))
        raise LLMError(f"LLM недоступна ({self.config.base_url}, {self.config.model}): {last}")

    def list_models(self) -> list[str] | None:
        """Модели, скачанные в Ollama (None для OpenAI-совместимого API или при ошибке)."""
        if self.config.api != "ollama":
            return None
        try:
            with urllib.request.urlopen(f"{self.config.base_url}/api/tags", timeout=10) as resp:
                return [m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            raise LLMError(f"LLM недоступна ({self.config.base_url}): {exc}") from exc

    def chat_json(self, system: str, user: str, *, cache_salt: str = ""):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        content = self.chat(messages, cache_salt=cache_salt)
        try:
            return extract_json(content)
        except LLMError:
            # Одна повторная попытка с другим ключом кэша.
            content = self.chat(messages, cache_salt=cache_salt + ":retry")
            return extract_json(content)
