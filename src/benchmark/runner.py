"""Прогон ассистентов на наборах, протокол запуска и сводная таблица assistant × dataset."""

from __future__ import annotations

import csv
import datetime as dt
import importlib
import inspect
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from .config import BENCH_RELEASE_DIR, DATASETS, RESULTS_DIR, RUNS_DIR, ROOT
from .corpus import Corpus, read_jsonl, sha256_file
from .llm import LLMError
from .metrics import LOWER_IS_BETTER, PRIMARY, REPORTED, aggregate, compute_example_metrics, normalize_answer


def load_assistant(spec: str, kwargs: dict | None = None):
    """spec = 'package.module:attr'. attr — класс, фабрика или готовый объект с методом answer()."""
    module_name, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(module_name), attr or "assistant")
    if inspect.isclass(obj) or (callable(obj) and not hasattr(obj, "answer") and kwargs is not None):
        obj = obj(**(kwargs or {}))
    if not hasattr(obj, "answer") and not callable(obj):
        raise SystemExit(f"{spec}: объект без метода answer()")
    return obj


def describe_assistant(obj) -> dict:
    for name in ("describe", "config"):
        val = getattr(obj, name, None)
        if callable(val):
            try:
                return val()
            except TypeError:
                continue
        if isinstance(val, dict):
            return val
    return {"class": type(obj).__name__}


def load_examples(dataset_id: str, split: str, release_dir: Path = BENCH_RELEASE_DIR) -> list[dict]:
    path = release_dir / dataset_id / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"Нет файла {path}. Соберите наборы командой build.")
    return read_jsonl(path)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def run(
    *,
    assistant_spec: str,
    assistant_id: str,
    datasets: list[str],
    split: str,
    corpus: Corpus,
    top_k: int = 5,
    judge=None,
    faithfulness: bool = True,
    limit: int | None = None,
    allow_test: bool = False,
    release_dir: Path = BENCH_RELEASE_DIR,
    runs_dir: Path = RUNS_DIR,
    run_id: str | None = None,
    assistant_kwargs: dict | None = None,
    assistant_obj=None,
) -> dict:
    if split == "test" and not allow_test:
        raise SystemExit("Финальный test открывается только с флагом --final после фиксации конфигураций (AGENTS.md, п. 6).")
    assistant = assistant_obj if assistant_obj is not None else load_assistant(assistant_spec, assistant_kwargs)
    answer_fn = assistant.answer if hasattr(assistant, "answer") else assistant
    uses_retrieval = bool(getattr(assistant, "uses_retrieval", True))
    run_id = run_id or f"{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{assistant_id}-{split}"
    out_dir = runs_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_org = {d: meta["organization"] for d, meta in corpus.documents.items()}
    source_texts = {cid: c["text"] for cid, c in corpus.chunks.items()}
    bench_manifest = release_dir / "manifest.json"
    config = {
        "run_id": run_id,
        "assistant_id": assistant_id,
        "assistant_spec": assistant_spec,
        "assistant_config": describe_assistant(assistant),
        "uses_retrieval": uses_retrieval,
        "top_k": top_k,
        "split": split,
        "datasets": datasets,
        "limit": limit,
        "benchmark": {
            "release_dir": str(release_dir),
            "manifest_sha256": sha256_file(bench_manifest) if bench_manifest.exists() else None,
            "benchmark_version": json.loads(bench_manifest.read_text(encoding="utf-8")).get("benchmark_version")
            if bench_manifest.exists() else None,
        },
        "corpus": corpus.version,
        "judge": judge.config if judge is not None else None,
        "faithfulness": faithfulness,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    pred_path = out_dir / "predictions.jsonl"
    done = {}
    if pred_path.exists():  # продолжение прерванного запуска
        for r in read_jsonl(pred_path):
            done[(r["dataset_id"], r["example_id"])] = r
    summary = {}
    with open(pred_path, "a", encoding="utf-8") as fh:
        for ds in datasets:
            examples = load_examples(ds, split, release_dir)[: limit or None]
            records = []
            for i, ex in enumerate(examples, 1):
                key = (ds, ex["example_id"])
                if key in done:
                    records.append(done[key])
                    continue
                rec = {
                    "run_id": run_id, "assistant_id": assistant_id, "dataset_id": ds,
                    "example_id": ex["example_id"], "split": split, "question_type": ex.get("question_type"),
                    "latency_ms": None, "metrics": {}, "error": None,
                }
                t0 = time.perf_counter()
                try:
                    ans = normalize_answer(answer_fn(ex["question"], top_k=top_k))
                    rec["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                    rec["response"] = ans
                except Exception as exc:  # ошибка исполнения ассистента — отдельно в протоколе
                    rec["latency_ms"] = round((time.perf_counter() - t0) * 1000)
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                if rec["error"] is None:
                    try:
                        rec["metrics"], rec["judge"] = compute_example_metrics(
                            ex, rec["response"], k=top_k, uses_retrieval=uses_retrieval, doc_org=doc_org,
                            judge=judge, source_texts=source_texts, faithfulness=faithfulness,
                        )
                    except LLMError as exc:
                        if "недоступна" in str(exc):
                            raise SystemExit(f"Судья недоступен, прогон остановлен (можно продолжить тем же --run-id): {exc}")
                        rec["judge_error"] = f"{type(exc).__name__}: {exc}"
                    except Exception as exc:
                        rec["judge_error"] = f"{type(exc).__name__}: {exc}"
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                records.append(rec)
                print(f"  {assistant_id} {ds} {i}/{len(examples)}", file=sys.stderr, end="\r", flush=True)
            print(file=sys.stderr)
            summary[ds] = aggregate(records, ds)
    config["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"run_id": run_id, "assistant_id": assistant_id, "split": split, "top_k": top_k, "datasets": summary}
    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def summarize(runs_dir: Path = RUNS_DIR, results_dir: Path = RESULTS_DIR, split: str | None = None) -> Path:
    """Собирает последние запуски каждого ассистента в общую таблицу (CSV + Markdown)."""
    latest: dict[tuple[str, str, str], dict] = {}
    for summary_path in sorted(runs_dir.glob("*/summary.json")):
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        cfg = json.loads((summary_path.parent / "config.json").read_text(encoding="utf-8"))
        if split and s["split"] != split:
            continue
        for ds, agg in s["datasets"].items():
            key = (s["assistant_id"], ds, s["split"])
            prev = latest.get(key)
            if prev is None or cfg.get("finished_at", "") >= prev["finished_at"]:
                latest[key] = {"finished_at": cfg.get("finished_at", ""), "run_id": s["run_id"],
                               "top_k": s["top_k"], **agg}
    results_dir.mkdir(parents=True, exist_ok=True)
    long_path = results_dir / "summary_long.csv"
    with open(long_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["assistant_id", "dataset_id", "split", "run_id", "top_k", "n", "errors", "metric", "value", "n_valid"])
        for (aid, ds, sp), agg in sorted(latest.items()):
            for metric in REPORTED.get(ds, []):
                w.writerow([aid, ds, sp, agg["run_id"], agg["top_k"], agg["n"], agg["errors"], metric,
                            agg.get(metric), agg.get(f"{metric}__n")])
    # Матрица по главным метрикам.
    assistants = sorted({k[0] for k in latest})
    splits = sorted({k[2] for k in latest})
    lines = []
    for sp in splits:
        lines.append(f"## Split: {sp}\n")
        header = ["Ассистент"] + [f"{DATASETS[d].title} · {PRIMARY[d]}" for d in DATASETS]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for aid in assistants:
            row = [aid]
            for d in DATASETS:
                agg = latest.get((aid, d, sp))
                if not agg or agg.get(PRIMARY[d]) is None:
                    row.append("—")
                    continue
                ci = agg.get("primary_ci95")
                cell = f"{agg[PRIMARY[d]]:.3f}"
                if ci:
                    cell += f" [{ci[0]:.2f}; {ci[1]:.2f}]"
                cell += f" (n={agg['n']}" + (f", err={agg['errors']}" if agg["errors"] else "") + ")"
                row.append(cell)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        for d in DATASETS:
            metrics = REPORTED[d]
            lines.append(f"### {DATASETS[d].title} ({sp})\n")
            lines.append("| Ассистент | " + " | ".join(
                m + (" ↓" if m in LOWER_IS_BETTER else "") for m in metrics) + " |")
            lines.append("|---|" + "---|" * len(metrics))
            for aid in assistants:
                agg = latest.get((aid, d, sp))
                if not agg:
                    continue
                vals = ["—" if agg.get(m) is None else f"{agg[m]:.3f}" for m in metrics]
                lines.append(f"| {aid} | " + " | ".join(vals) + " |")
            lines.append("")
    md_path = results_dir / "summary.md"
    md_path.write_text("# Сводная таблица ассистентов\n\n" + "\n".join(lines), encoding="utf-8")
    return md_path
