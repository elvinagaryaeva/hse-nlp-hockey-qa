"""CLI блока 2.  Запуск: python -m src.benchmark <команда> --help"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .config import BENCH_RELEASE_DIR, BENCH_WORK_DIR, DATASETS, RESULTS_DIR, RUNS_DIR, llm_config
from .corpus import Corpus, find_corpus_dir, read_jsonl, write_jsonl

SEEDS = BENCH_WORK_DIR / "seeds.jsonl"
CANDIDATES = BENCH_WORK_DIR / "candidates.jsonl"
VERIFIED = BENCH_WORK_DIR / "verified.jsonl"
REVIEW_CSV = BENCH_WORK_DIR / "review.csv"
DECISIONS = BENCH_WORK_DIR / "review_decisions.json"


class _work_lock:
    """Межпроцессная блокировка рабочих файлов: generate и verify могут идти параллельно."""

    def __enter__(self):
        import fcntl

        BENCH_WORK_DIR.mkdir(parents=True, exist_ok=True)
        self.fh = open(BENCH_WORK_DIR / ".lock", "w")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def _datasets(arg: str | None) -> list[str]:
    if not arg or arg == "all":
        return list(DATASETS)
    out = [d.strip() for d in arg.split(",")]
    unknown = set(out) - set(DATASETS)
    if unknown:
        raise SystemExit(f"Неизвестные наборы: {unknown}. Доступны: {list(DATASETS)}")
    return out


def _client(role: str, model: str | None):
    from .llm import LLMClient

    return LLMClient(llm_config(role, model))


def cmd_seeds(args, corpus: Corpus):
    from .seeds import build_seeds, extend_multihop, extend_seeds

    if args.extend:
        per = {k: int(v) for k, v in (x.split("=") for x in args.extend.split(","))}
        new = extend_seeds(corpus, per)
        with _work_lock():
            existing = read_jsonl(SEEDS)
            have = {s["seed_id"] for s in existing}
            extra = [s for s in new if s["seed_id"] not in have]
            write_jsonl(SEEDS, existing + extra)
        print(f"Добавлено сидов: {len(extra)} {dict(Counter(s['dataset_id'] + '/' + s['stratum'] for s in extra))} → {SEEDS}")
        return
    if args.extend_multihop:
        per = dict(zip(("cross_reference", "term_usage", "same_document"),
                       (int(x) for x in args.extend_multihop.split(","))))
        new = extend_multihop(corpus, per, read_jsonl(SEEDS))
        with _work_lock():
            existing = read_jsonl(SEEDS)
            have = {s["seed_id"] for s in existing}
            extra = [s for s in new if s["seed_id"] not in have]
            write_jsonl(SEEDS, existing + extra)
        print(f"Добавлено сидов multihop: {len(extra)} {dict(Counter(s['stratum'] for s in extra))} → {SEEDS}")
        return
    seeds = build_seeds(corpus)
    write_jsonl(SEEDS, seeds)
    counts = Counter((s["dataset_id"], s["stratum"]) for s in seeds)
    print(f"Сиды: {len(seeds)} → {SEEDS}")
    for (ds, st), n in sorted(counts.items()):
        quota = DATASETS[ds].quotas.get(st)
        print(f"  {ds:14s} {st:24s} {n:4d}  (квота {quota})")


def cmd_generate(args, corpus: Corpus):
    from .generate import generate_all

    seeds = [s for s in read_jsonl(SEEDS) if s["dataset_id"] in _datasets(args.datasets)]
    if args.strata:
        wanted = set(args.strata.split(","))
        seeds = [s for s in seeds if s["stratum"] in wanted or f"{s['dataset_id']}/{s['stratum']}" in wanted]
    if args.oversample:
        # Берём ceil(квота × oversample) сидов на страту в стабильном псевдослучайном порядке,
        # чтобы выборка не смещалась к первому документу. Догенерация с большим oversample
        # добавляет новые сиды, а уже сделанные берутся из кэша.
        import hashlib
        import math

        by = defaultdict(list)
        for s in seeds:
            by[(s["dataset_id"], s["stratum"])].append(s)
        chosen = []
        for (ds, st), group in by.items():
            group.sort(key=lambda s: hashlib.sha256(s["seed_id"].encode()).hexdigest())
            quota = DATASETS[ds].quotas.get(st, len(group))
            chosen.extend(group[: math.ceil(quota * args.oversample)])
        seeds = sorted(chosen, key=lambda s: s["seed_id"])
    if args.limit:
        per = defaultdict(int)
        limited = []
        for s in seeds:
            if per[(s["dataset_id"], s["stratum"])] < args.limit:
                per[(s["dataset_id"], s["stratum"])] += 1
                limited.append(s)
        seeds = limited
    if getattr(args, "only_new", False) and CANDIDATES.exists():
        done = {c["candidate_id"] for c in read_jsonl(CANDIDATES)}
        seeds = [s for s in seeds if s["seed_id"] not in done]
    needs_llm = any(s["question_type"] != "nonexistent_reference" for s in seeds)
    client = _client("gen", args.model) if needs_llm else None
    print(f"Генерация {len(seeds)} кандидатов моделью {client.config.model if client else 'template'}", file=sys.stderr)
    cands = generate_all(corpus, client, seeds, workers=args.workers)
    with _work_lock():
        existing = {c["candidate_id"]: c for c in read_jsonl(CANDIDATES)} if CANDIDATES.exists() else {}
        existing.update({c["candidate_id"]: c for c in cands})
        write_jsonl(CANDIDATES, sorted(existing.values(), key=lambda c: c["candidate_id"]))
    errors = sum(1 for c in cands if c.get("error"))
    print(f"Готово: {len(cands)} кандидатов, ошибок {errors} → {CANDIDATES}")
    if client:
        print(f"Вызовов LLM: {client.calls}, из кэша: {client.cache_hits}")


def cmd_verify(args, corpus: Corpus):
    from .verify import verify_all

    cands = [c for c in read_jsonl(CANDIDATES) if c["dataset_id"] in _datasets(args.datasets)]
    client = None if args.no_llm else _client("verify", args.model)
    if args.until_quota is None:
        verified = verify_all(corpus, cands, client, workers=args.workers)
    else:
        verified = _verify_until_quota(corpus, cands, client, args.workers, args.until_quota)
    from .verify import mark_duplicates

    with _work_lock():
        existing = {c["candidate_id"]: c for c in read_jsonl(VERIFIED)} if VERIFIED.exists() else {}
        existing.update({c["candidate_id"]: c for c in verified})
        allv = sorted(existing.values(), key=lambda c: c["candidate_id"])
        mark_duplicates(allv)  # дубликаты ищутся по всем наборам, а не только по текущему запуску
        write_jsonl(VERIFIED, allv)
    report = verification_report(allv)
    (BENCH_WORK_DIR / "verification_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
    for ds, rows in report["by_stratum"].items():
        print(ds)
        for st, c in rows.items():
            quota = DATASETS[ds].quotas.get(st)
            print(f"  {st:24s} {json.dumps(c, ensure_ascii=False)}  квота {quota}")
    print(f"→ {VERIFIED}")


def _verify_until_quota(corpus, cands, client, workers: int, margin: float) -> list[dict]:
    """Проверяет кандидатов каждой страты в том же порядке, в каком их берёт build, и останавливается,
    когда прошедших стало ceil(квота × (1 + margin)). Непроверенные кандидаты в релиз не попадают."""
    import math

    from .build import _h
    from .verify import verify_all

    groups = defaultdict(list)
    for c in cands:
        groups[(c["dataset_id"], c["stratum"])].append(c)
    out = []
    for (ds, st), group in sorted(groups.items()):
        group.sort(key=lambda c: _h(c["candidate_id"]))
        need = math.ceil(DATASETS[ds].quotas.get(st, len(group)) * (1 + margin))
        passed, i, step = 0, 0, max(4, workers * 2)
        while i < len(group) and passed < need:
            batch = verify_all(corpus, group[i : i + step], client, workers=workers)
            out.extend(batch)
            passed += sum(1 for b in batch if b["verification"]["status"] == "passed")
            i += step
        print(f"  {ds}/{st}: прошло {passed} (нужно {need}), проверено {i if i < len(group) else len(group)}"
              f" из {len(group)}", file=sys.stderr)
    return out


def verification_report(items: list[dict]) -> dict:
    by = defaultdict(lambda: defaultdict(Counter))
    issues = Counter()
    for it in items:
        v = it["verification"]
        by[it["dataset_id"]][it["stratum"]][v["status"]] += 1
        for k, ok in v["checks"].items():
            if not ok:
                issues[f"auto:{k}"] += 1
        if v.get("llm") and not v["llm"]["passed"]:
            for k, val in (v["llm"].get("verdict") or {}).items():
                if isinstance(val, bool) and ((k == "answer_in_context" and val) or (k != "answer_in_context" and not val)):
                    issues[f"llm:{k}"] += 1
    return {
        "by_stratum": {ds: {st: dict(c) for st, c in rows.items()} for ds, rows in by.items()},
        "failure_reasons": dict(issues.most_common()),
    }


def cmd_review_export(args, corpus: Corpus):
    from .review import export_csv

    prev = json.loads(DECISIONS.read_text(encoding="utf-8")) if DECISIONS.exists() else {}
    items = [c for c in read_jsonl(VERIFIED) if c["dataset_id"] in _datasets(args.datasets)]
    n = export_csv(items, Path(args.out or REVIEW_CSV), include_failed=args.include_failed, previous=prev)
    print(f"{n} строк → {args.out or REVIEW_CSV}. Заполните decision: approve | edit | reject.")


def cmd_review_import(args, corpus: Corpus):
    from .review import import_csv

    prev = json.loads(DECISIONS.read_text(encoding="utf-8")) if DECISIONS.exists() else {}
    new = import_csv(Path(args.path))
    prev.update(new)
    DECISIONS.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Импортировано решений: {len(new)}; всего: {len(prev)} → {DECISIONS}")
    print(dict(Counter(d["decision"] for d in prev.values())))


def cmd_build(args, corpus: Corpus):
    from .build import build_release

    verified = read_jsonl(VERIFIED)
    reviews = json.loads(DECISIONS.read_text(encoding="utf-8")) if DECISIONS.exists() else {}
    gen_models = Counter((c.get("generation") or {}).get("model") or "template" for c in verified)
    ver_models = Counter(
        "llm" if c["verification"].get("llm") else "auto-only" for c in verified
    )
    manifest = build_release(
        corpus, verified, reviews, Path(args.out or BENCH_RELEASE_DIR),
        require_review=not args.draft,
        generation_info={"generator_models": dict(gen_models), "verification": dict(ver_models)},
    )
    for ds, info in manifest["datasets"].items():
        print(f"{ds:14s} {info['size']:4d}/{info['target_size']}  {info['splits']}  ручная проверка: {info['human_reviewed']}")
    if manifest["shortfalls"]:
        print("Не хватает примеров:", manifest["shortfalls"])
    print(f"→ {args.out or BENCH_RELEASE_DIR}")


def cmd_shortfalls(args, corpus: Corpus):
    """Печатает наборы с нехваткой примеров после build (для догенерации в скрипте)."""
    manifest = json.loads((Path(args.release or BENCH_RELEASE_DIR) / "manifest.json").read_text(encoding="utf-8"))
    keys = sorted(manifest.get("shortfalls", {}))
    print(",".join(keys) if args.strata else " ".join(sorted({k.split("/")[0] for k in keys})))


def cmd_examples(args, corpus: Corpus):
    """Хорошие и отклонённые вопросы по каждому набору — материал для презентации."""
    items = read_jsonl(VERIFIED)
    lines = ["# Примеры сгенерированных вопросов\n"]
    for ds in DATASETS:
        lines.append(f"## {DATASETS[ds].title} (`{ds}`)\n")
        good = [i for i in items if i["dataset_id"] == ds and i["verification"]["status"] == "passed"][: args.n]
        bad = [i for i in items if i["dataset_id"] == ds and i["verification"]["status"] not in ("passed", "auto_passed")][: args.n]
        lines.append("**Принятые**\n")
        for i in good:
            lines.append(f"- {i['question']}  \n  Эталон: {i.get('reference_answer') or '— (нет ответа в корпусе)'}")
        lines.append("\n**Отклонённые**\n")
        for i in bad:
            lines.append(f"- {i.get('question') or '(пусто)'}  \n  Причина: {'; '.join(i['verification']['issues'])}")
        lines.append("")
    out = BENCH_WORK_DIR / "examples_for_slides.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {out}")


def cmd_run(args, corpus: Corpus):
    from .runner import run

    judge = None
    if not args.no_judge:
        from .judge import Judge

        judge = Judge(_client("judge", args.judge_model))
    kwargs = json.loads(args.assistant_kwargs) if args.assistant_kwargs else None
    result = run(
        assistant_spec=args.assistant, assistant_id=args.id, datasets=_datasets(args.datasets),
        split="test" if args.final else "dev", corpus=corpus, top_k=args.top_k, judge=judge,
        faithfulness=not args.no_faithfulness, limit=args.limit, allow_test=args.final,
        release_dir=Path(args.release or BENCH_RELEASE_DIR), assistant_kwargs=kwargs, run_id=args.run_id,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_check_llm(args, corpus):
    """Проверяет, что сервер отвечает, модели скачаны и возвращают корректный JSON. Ничего не генерирует."""
    import time

    from .llm import LLMClient, LLMError

    ok = True
    seen = set()
    for role in ("gen", "verify", "judge"):
        try:
            cfg = llm_config(role)
        except SystemExit as exc:
            print(f"[{role}] {exc}")
            ok = False
            continue
        key = (cfg.base_url, cfg.model)
        print(f"[{role}] {cfg.api} {cfg.base_url} модель={cfg.model} think={cfg.think} num_ctx={cfg.num_ctx}")
        if key in seen:
            continue
        seen.add(key)
        client = LLMClient(cfg, cache_dir=None, retries=1)
        try:
            models = client.list_models()
            if models is not None and cfg.model not in models and f"{cfg.model}:latest" not in models:
                print(f"  ✗ модель не скачана. Выполните: ollama pull {cfg.model}\n    Доступны: {models}")
                ok = False
                continue
            t0 = time.perf_counter()
            out = client.chat_json("Отвечай только JSON.", 'Верни {"ok": true, "lang": "ru"}')
            dt = time.perf_counter() - t0
            print(f"  ✓ ответ {out} за {dt:.1f} с (первый вызов включает загрузку модели)")
        except LLMError as exc:
            print(f"  ✗ {exc}")
            ok = False
    if not ok:
        raise SystemExit(1)


def cmd_summarize(args, corpus):
    from .runner import summarize

    path = summarize(Path(args.runs or RUNS_DIR), Path(args.out or RESULTS_DIR), split=args.split)
    print(path.read_text(encoding="utf-8"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.benchmark", description=__doc__)
    p.add_argument("--corpus", help="папка корпуса (по умолчанию data/processed или её подпапка)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sd = sub.add_parser("seeds", help="выбрать фрагменты-сиды (детерминированно, без LLM)")
    sd.add_argument("--extend-multihop", metavar="XR,TU,SD",
                    help="добавить сиды multihop: число для cross_reference,term_usage,same_document")
    sd.add_argument("--extend", metavar="DS/STRATUM=N,...",
                    help="добавить сиды: scope/comparison, hallucination/near_miss, hallucination/false_premise")
    sub.add_parser("check-llm", help="проверить доступность и ответы моделей из .env")

    g = sub.add_parser("generate", help="сгенерировать кандидатов LLM")
    g.add_argument("--datasets", default="all")
    g.add_argument("--model")
    g.add_argument("--limit", type=int, help="не больше N сидов на страту (пилот)")
    g.add_argument("--oversample", type=float, help="сидов на страту = ceil(квота × X), например 1.35")
    g.add_argument("--strata", help="только эти страты: stratum или dataset/stratum через запятую")
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--only-new", action="store_true", help="пропустить сиды, по которым кандидат уже есть")

    v = sub.add_parser("verify", help="автопроверки + LLM-рецензия эталонов")
    v.add_argument("--datasets", default="all")
    v.add_argument("--model")
    v.add_argument("--no-llm", action="store_true", help="только автоматические проверки")
    v.add_argument("--workers", type=int, default=1)
    v.add_argument("--until-quota", type=float, metavar="MARGIN",
                   help="проверять страту, пока прошедших не станет квота×(1+MARGIN), например 0.05")

    re_ = sub.add_parser("review-export", help="CSV для ручной проверки")
    re_.add_argument("--datasets", default="all")
    re_.add_argument("--out")
    re_.add_argument("--include-failed", action="store_true")

    ri = sub.add_parser("review-import", help="загрузить решения рецензента из CSV")
    ri.add_argument("path")

    b = sub.add_parser("build", help="собрать dev/test по квотам")
    b.add_argument("--out")
    b.add_argument("--draft", action="store_true", help="брать прошедшие LLM-рецензию без ручной проверки")

    sf = sub.add_parser("shortfalls", help="наборы, где после build не хватает примеров")
    sf.add_argument("--release")
    sf.add_argument("--strata", action="store_true", help="вывести dataset/stratum через запятую")

    e = sub.add_parser("examples", help="примеры хороших и плохих вопросов для слайдов")
    e.add_argument("-n", type=int, default=5)

    r = sub.add_parser("run", help="прогнать ассистента на наборах")
    r.add_argument("--assistant", required=True, help="module:attr, например src.assistants.bm25:Assistant")
    r.add_argument("--id", required=True, help="assistant_id в протоколе")
    r.add_argument("--assistant-kwargs", help="JSON с аргументами конструктора")
    r.add_argument("--datasets", default="all")
    r.add_argument("--top-k", type=int, default=5)
    r.add_argument("--final", action="store_true", help="оценка на test (только после фиксации конфигураций)")
    r.add_argument("--judge-model")
    r.add_argument("--no-judge", action="store_true")
    r.add_argument("--no-faithfulness", action="store_true")
    r.add_argument("--limit", type=int)
    r.add_argument("--release")
    r.add_argument("--run-id")

    s = sub.add_parser("summarize", help="сводная таблица assistant × dataset")
    s.add_argument("--split", choices=["dev", "test"])
    s.add_argument("--runs")
    s.add_argument("--out")

    args = p.parse_args(argv)
    corpus = Corpus(find_corpus_dir(args.corpus)) if args.cmd not in ("summarize", "check-llm") else None
    {
        "seeds": cmd_seeds, "check-llm": cmd_check_llm, "generate": cmd_generate, "verify": cmd_verify,
        "review-export": cmd_review_export, "review-import": cmd_review_import, "build": cmd_build,
        "examples": cmd_examples, "shortfalls": cmd_shortfalls, "run": cmd_run, "summarize": cmd_summarize,
    }[args.cmd](args, corpus)


if __name__ == "__main__":
    main()
