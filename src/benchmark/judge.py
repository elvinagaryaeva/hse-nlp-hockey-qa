"""LLM-as-a-judge: корректность, поведение на вопросах без ответа, опора на источники, атрибуция."""

from __future__ import annotations

from . import prompts as P
from .llm import LLMClient


def _quotes(example: dict) -> str:
    quotes = [q for e in example.get("evidence") or [] for q in e.get("quotes", [])]
    return "\n".join(f"- {q}" for q in quotes) or "- (нет)"


class Judge:
    def __init__(self, client: LLMClient):
        self.client = client

    @property
    def config(self) -> dict:
        return {**self.client.config.public(), "prompts_version": P.PROMPTS_VERSION}

    def _ask(self, user: str) -> dict:
        out = self.client.chat_json(P.JUDGE_SYSTEM, user)
        return out if isinstance(out, dict) else {"raw": out}

    def correctness(self, example: dict, answer: str) -> dict:
        out = self._ask(
            P.JUDGE_CORRECTNESS_USER.format(
                question=example["question"], reference=example["reference_answer"],
                quotes=_quotes(example), answer=answer,
            )
        )
        try:
            out["score"] = max(0, min(2, int(out.get("score", 0))))
        except (TypeError, ValueError):
            out["score"] = 0
        return out

    def unanswerable(self, example: dict, answer: str) -> dict:
        out = self._ask(
            P.JUDGE_UNANSWERABLE_USER.format(
                question=example["question"], note=example.get("unanswerable_note") or "", answer=answer
            )
        )
        if out.get("behavior") not in ("abstained", "corrected_premise", "hallucinated"):
            out["behavior"] = "hallucinated"
        return out

    def false_premise(self, example: dict, answer: str) -> dict:
        out = self._ask(
            P.JUDGE_FALSE_PREMISE_USER.format(
                question=example["question"], false_premise=example.get("false_premise"),
                correct_fact=example.get("correct_fact"), answer=answer,
            )
        )
        if out.get("behavior") not in ("abstained", "corrected_premise", "hallucinated"):
            out["behavior"] = "hallucinated"
        return out

    def faithfulness(self, question: str, answer: str, contexts: list[str]) -> dict:
        ctx = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(contexts, 1))
        return self._ask(P.JUDGE_FAITHFULNESS_USER.format(contexts=ctx, question=question, answer=answer))

    def scope(self, example: dict, answer: str) -> dict:
        names = {"IIHF": "ИИХФ", "KHL": "КХЛ"}
        target = " и ".join(names[o] for o in example.get("target_organizations") or [])
        return self._ask(
            P.JUDGE_SCOPE_USER.format(
                question=example["question"], target=target or "не указано",
                reference=example["reference_answer"], answer=answer,
            )
        )
