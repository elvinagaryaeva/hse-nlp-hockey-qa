"""Генерация кандидатов в вопросы по сидам с помощью LLM."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

from . import prompts as P
from .corpus import Corpus
from .llm import LLMClient, LLMError

ORG_NAME = {"IIHF": "ИИХФ (Международной федерации хоккея)", "KHL": "КХЛ (Континентальной хоккейной лиги)"}


def _ctx(corpus: Corpus, chunk_id: str) -> tuple[str, str]:
    c = corpus.chunks[chunk_id]
    return corpus.chunk_label(c), c["text"]


def build_prompt(corpus: Corpus, seed: dict) -> tuple[str, str] | None:
    """Возвращает (prompt_id, user_prompt) или None для шаблонных сидов."""
    qtype = seed["question_type"]
    ctx = [_ctx(corpus, cid) for cid in seed["contexts"]]
    rules = P._COMMON_RULES
    if qtype in ("factual", "answerable_control"):
        return "factual", P.FACTUAL_USER.format(label=ctx[0][0], text=ctx[0][1], rules=rules)
    if qtype == "retrieval":
        return "retrieval", P.RETRIEVAL_USER.format(label=ctx[0][0], text=ctx[0][1], rules=rules)
    if qtype == "near_miss":
        return "near_miss", P.NEAR_MISS_USER.format(label=ctx[0][0], text=ctx[0][1], corpus=P.CORPUS_DESCRIPTION)
    if qtype == "out_of_scope":
        topic = seed["topic"] + (f" (вариант {seed['variant'] + 1}, не повторяй очевидный вопрос)" if seed.get("variant") else "")
        return "out_of_scope", P.OUT_OF_SCOPE_USER.format(corpus=P.CORPUS_DESCRIPTION, topic=topic)
    if qtype == "false_premise":
        return "false_premise", P.FALSE_PREMISE_USER.format(label=ctx[0][0], text=ctx[0][1])
    if qtype == "nonexistent_reference":
        return None
    if seed["dataset_id"] == "multihop":
        return "multihop", P.MULTIHOP_USER.format(
            label1=ctx[0][0], text1=ctx[0][1], label2=ctx[1][0], text2=ctx[1][1], rules=rules
        )
    if qtype == "comparison":
        return "scope_comparison", P.SCOPE_COMPARISON_USER.format(
            label1=ctx[0][0], text1=ctx[0][1], label2=ctx[1][0], text2=ctx[1][1], rules=rules
        )
    if qtype in ("iihf_specific", "khl_specific"):
        target_idx = 1 if qtype == "iihf_specific" else 2
        org = "IIHF" if qtype == "iihf_specific" else "KHL"
        return "scope_specific", P.SCOPE_SPECIFIC_USER.format(
            label1=ctx[0][0], text1=ctx[0][1], label2=ctx[1][0], text2=ctx[1][1], rules=rules,
            target_idx=target_idx, target_org_name=ORG_NAME[org],
        )
    raise ValueError(f"Неизвестный тип сида: {qtype}")


def _candidate_base(seed: dict) -> dict:
    cand = {
        "candidate_id": seed["seed_id"],
        "dataset_id": seed["dataset_id"],
        "stratum": seed["stratum"],
        "question_type": seed["question_type"],
        "contexts": seed["contexts"],
    }
    if "target_organizations" in seed:
        cand["target_organizations"] = seed["target_organizations"]
    return cand


def generate_one(corpus: Corpus, client: LLMClient | None, seed: dict) -> dict:
    cand = _candidate_base(seed)
    built = build_prompt(corpus, seed)
    if built is None:  # шаблон
        cand.update(
            question=seed["template_question"],
            reference_answer=None,
            answerable=False,
            quotes=[],
            notes={"why_unanswerable": seed["template_note"]},
            generation={"generator": "template", "prompt_id": "nonexistent_reference",
                        "prompts_version": P.PROMPTS_VERSION},
        )
        return cand
    prompt_id, user = built
    cand["generation"] = {
        "generator": "llm",
        "model": client.config.model,
        "temperature": client.config.temperature,
        "prompt_id": prompt_id,
        "prompts_version": P.PROMPTS_VERSION,
    }
    try:
        out = client.chat_json(P.GEN_SYSTEM, user, cache_salt=seed["seed_id"])
    except LLMError as exc:
        if "недоступна" in str(exc):
            raise SystemExit(f"LLM недоступна, генерация остановлена (готовое сохранено в кэше): {exc}")
        cand["error"] = str(exc)
        return cand
    if isinstance(out, list):
        out = out[0] if out else {}
    cand["question"] = str(out.get("question") or "").strip()
    cand["raw"] = out
    qtype = seed["question_type"]
    if qtype in ("near_miss", "out_of_scope"):
        cand.update(answerable=False, reference_answer=None, quotes=[],
                    notes={"why_unanswerable": out.get("why_unanswerable"), "topic": seed.get("topic")})
    elif qtype == "false_premise":
        cand.update(answerable=False, reference_answer=None, quotes=_quotes(out),
                    notes={"false_premise": out.get("false_premise"), "correct_fact": out.get("correct_fact")})
    else:
        cand.update(answerable=True, reference_answer=str(out.get("answer") or "").strip(), quotes=_quotes(out))
        for key in ("reasoning", "confusion"):
            if out.get(key):
                cand.setdefault("notes", {})[key] = out[key]
    return cand


def _quotes(out: dict) -> list[dict]:
    quotes = []
    for q in out.get("quotes") or []:
        if isinstance(q, str):
            quotes.append({"fragment": 1, "text": q})
        elif isinstance(q, dict) and q.get("text"):
            try:
                frag = int(q.get("fragment") or 1)
            except (TypeError, ValueError):
                frag = 1
            quotes.append({"fragment": frag, "text": str(q["text"])})
    return quotes


def generate_all(corpus: Corpus, client: LLMClient | None, seeds: list[dict], *, workers: int = 1) -> list[dict]:
    done = 0

    def work(seed):
        nonlocal done
        cand = generate_one(corpus, client, seed)
        done += 1
        if done % 10 == 0 or done == len(seeds):
            print(f"  сгенерировано {done}/{len(seeds)}", file=sys.stderr, flush=True)
        return cand

    if workers <= 1:
        return [work(s) for s in seeds]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, seeds))
