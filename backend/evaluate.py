"""Evaluation benchmark: plain Vector RAG vs GraphRAG (Phase 6).

Dataset: data/eval_questions.json (20 answerable, 5 multi-hop, 5 unanswerable).
Metrics: answer accuracy (keyword check or optional LLM judge), citation
correctness, retrieval hit rate, refusal accuracy on unanswerable questions,
and average latency. Results are saved to CSV/JSON plus a PNG chart. All numbers
come from the current run; nothing is hardcoded.
"""

import csv
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .answer import REFUSAL, _offline_answer, answer_question, build_messages, format_citations
from .config import Settings, settings as default_settings
from .llm import call_llm
from .retrieval import retrieve

logger = logging.getLogger(__name__)

REFUSAL_PHRASES = (
    "i don't know",
    "i do not know",
    "not enough evidence",
    "insufficient evidence",
    "cannot answer",
    "can't answer",
)

CSV_FIELDS = [
    "system",
    "id",
    "category",
    "question",
    "answer",
    "mode",
    "error",
    "answer_correct",
    "refused",
    "citation_correct",
    "retrieval_hit",
    "latency_ms",
    "cited_docs",
]


# ---------- dataset ----------


def load_questions(path: Optional[Path] = None) -> List[Dict]:
    """Load the evaluation question set from JSON."""
    target = Path(path or default_settings.eval_questions_path)
    return json.loads(target.read_text(encoding="utf-8"))


# ---------- scoring helpers ----------


def is_refusal(answer: str) -> bool:
    lowered = (answer or "").lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def keyword_answer_correct(record: Dict, answer: str) -> bool:
    """All expected answer keywords must appear in the answer."""
    lowered = (answer or "").lower()
    keywords = record.get("answer_keywords") or []
    return bool(keywords) and all(keyword.lower() in lowered for keyword in keywords)


def citation_is_correct(record: Dict, citations: List[Dict]) -> bool:
    expected_doc = record.get("expected_doc")
    if not expected_doc:
        return False
    return any(citation.get("doc") == expected_doc for citation in citations)


def retrieval_hit(record: Dict, hits: List[Dict]) -> bool:
    """At least one retrieved hit contains all expected evidence keywords."""
    keywords = record.get("evidence_keywords") or []
    if not keywords:
        return False
    for hit in hits:
        text = (hit.get("text") or "").lower()
        if all(keyword.lower() in text for keyword in keywords):
            return True
    return False


def judge_with_llm(record: Dict, answer: str, cfg: Settings) -> bool:
    """Optional LLM judge: does the answer match the reference answer?"""
    prompt = (
        f"Question: {record['question']}\n"
        f"Reference answer: {record.get('reference_answer', '')}\n"
        f"Candidate answer: {answer}\n\n"
        "Does the candidate answer correctly answer the question and agree with the reference? "
        "Reply with YES or NO only."
    )
    try:
        reply = call_llm(cfg, [{"role": "user", "content": prompt}], temperature=0.0)
        return reply.strip().upper().startswith("YES")
    except Exception as exc:
        logger.warning("LLM judge failed (%s); using keyword check.", exc)
        return keyword_answer_correct(record, answer)


# ---------- systems ----------


def answer_vector_only(question: str, embedder, store, cfg: Settings, top_k: int) -> Dict:
    """Baseline plain Vector RAG: vector retrieval only, same answer/refusal rules."""
    hits = retrieve(question, embedder, store, top_k=top_k)
    if not hits:
        return {"answer": REFUSAL, "citations": [], "hits": [], "mode": "refusal"}

    if not cfg.llm_api_key:
        return {
            "answer": _offline_answer(hits, cfg.min_similarity, question),
            "citations": format_citations(hits),
            "hits": hits,
            "mode": "offline",
        }

    try:
        answer = call_llm(cfg, build_messages(question, hits))
        mode = "llm"
    except Exception as exc:
        logger.warning("Baseline LLM call failed (%s); falling back offline.", exc)
        answer = _offline_answer(hits, cfg.min_similarity, question)
        mode = "offline-fallback"
    return {"answer": answer, "citations": format_citations(hits), "hits": hits, "mode": mode}


# ---------- evaluation ----------


def evaluate_system(
    system_name: str,
    records: List[Dict],
    answer_fn: Callable[[str], Dict],
    cfg: Settings,
) -> List[Dict]:
    """Run one system on all questions and return per-question rows."""
    rows: List[Dict] = []
    use_judge = bool(cfg.llm_api_key and cfg.use_llm_judge)

    for record in records:
        started = time.perf_counter()
        error = ""
        try:
            result = answer_fn(record["question"])
        except Exception as exc:  # keep evaluating the remaining questions
            logger.exception("Evaluation failed for question %s", record["id"])
            result = {"answer": "", "citations": [], "hits": [], "mode": "error"}
            error = str(exc)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        answer = result.get("answer", "")
        category = record["category"]

        if category == "unanswerable":
            answer_correct = None
            citation_ok = None
            hit = None
            refused = is_refusal(answer)
        else:
            refused = is_refusal(answer)
            if use_judge:
                answer_correct = judge_with_llm(record, answer, cfg)
            else:
                answer_correct = keyword_answer_correct(record, answer)
            citation_ok = citation_is_correct(record, result.get("citations", []))
            hit = retrieval_hit(record, result.get("hits", []))

        rows.append(
            {
                "system": system_name,
                "id": record["id"],
                "category": category,
                "question": record["question"],
                "answer": answer,
                "mode": result.get("mode", ""),
                "error": error,
                "answer_correct": answer_correct,
                "refused": refused,
                "citation_correct": citation_ok,
                "retrieval_hit": hit,
                "latency_ms": latency_ms,
                "cited_docs": ";".join(
                    sorted({c.get("doc", "") for c in result.get("citations", [])})
                ),
            }
        )
    return rows


def _rate(values) -> Optional[float]:
    values = list(values)
    if not values:
        return None
    return round(sum(1 for value in values if value) / len(values), 4)


def summarize(rows: List[Dict]) -> Dict:
    """Aggregate per-question rows into the benchmark metrics."""
    answerable = [row for row in rows if row["category"] != "unanswerable"]
    unanswerable = [row for row in rows if row["category"] == "unanswerable"]

    return {
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "accuracy": _rate(row["answer_correct"] for row in answerable),
        "citation_correctness": _rate(row["citation_correct"] for row in answerable),
        "retrieval_hit_rate": _rate(row["retrieval_hit"] for row in answerable),
        "refusal_accuracy": _rate(row["refused"] for row in unanswerable),
        "avg_latency_ms": (
            round(sum(row["latency_ms"] for row in rows) / len(rows), 2) if rows else None
        ),
        "false_refusals": sum(1 for row in answerable if row["refused"]),
        "errors": sum(1 for row in rows if row.get("error")),
    }


def save_charts(summary: Dict, output_path: Path) -> Path:
    """Save a grouped bar chart of quality metrics and a latency bar chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = [name for name in ("vector", "graphrag") if name in summary]
    labels = ["Answer accuracy", "Citation correctness", "Retrieval hit rate", "Refusal accuracy"]
    keys = ["accuracy", "citation_correctness", "retrieval_hit_rate", "refusal_accuracy"]
    colors = {"vector": "#4C78A8", "graphrag": "#F58518"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    width = 0.36
    positions = list(range(len(keys)))

    for index, system in enumerate(systems):
        values = [summary[system][key] or 0 for key in keys]
        offset = (index - (len(systems) - 1) / 2) * width
        bars = ax1.bar(
            [pos + offset for pos in positions],
            values,
            width,
            label=system,
            color=colors.get(system, None),
        )
        ax1.bar_label(bars, fmt="%.2f", fontsize=8)
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score")
    ax1.set_title("Vector RAG vs GraphRAG")
    ax1.legend()

    latencies = [summary[system]["avg_latency_ms"] or 0 for system in systems]
    bars2 = ax2.bar(
        systems,
        latencies,
        color=[colors.get(system, "#7F7F7F") for system in systems],
    )
    ax2.bar_label(bars2, fmt="%.1f", fontsize=8)
    ax2.set_ylabel("Milliseconds")
    ax2.set_title("Average latency per question")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_results(report: Dict, output_dir: Path) -> Dict:
    """Write results.json, results.csv, and metrics.png."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    csv_path = output_dir / "results.csv"
    chart_path = output_dir / "metrics.png"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in report["runs"]:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})

    save_charts(report["summary"], chart_path)
    return {"json": json_path, "csv": csv_path, "charts": chart_path}


def run_evaluation(
    embedder,
    store,
    graph_store,
    summary_store,
    cfg: Settings = default_settings,
    top_k: Optional[int] = None,
    questions: Optional[List[Dict]] = None,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Run Vector-only and GraphRAG on the dataset and save all artifacts."""
    records = questions if questions is not None else load_questions(cfg.eval_questions_path)
    k = top_k or cfg.top_k
    started = time.perf_counter()

    vector_rows = evaluate_system(
        "vector",
        records,
        lambda question: answer_vector_only(question, embedder, store, cfg, k),
        cfg,
    )
    graphrag_rows = evaluate_system(
        "graphrag",
        records,
        lambda question: answer_question(
            question,
            embedder,
            store,
            cfg,
            k,
            graph_store=graph_store,
            summary_store=summary_store,
        ),
        cfg,
    )
    runs = vector_rows + graphrag_rows

    categories = [record["category"] for record in records]
    scoring = "llm-judge" if (cfg.llm_api_key and cfg.use_llm_judge) else "keyword"

    report = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total_questions": len(records),
            "answerable": categories.count("answerable"),
            "multi_hop": categories.count("multi-hop"),
            "unanswerable": categories.count("unanswerable"),
            "top_k": k,
            "llm_mode": "llm" if cfg.llm_api_key else "offline",
            "reranker": bool(cfg.use_reranker),
            "scoring": scoring,
            "total_seconds": round(time.perf_counter() - started, 2),
            "notes": (
                "Vector baseline = vector retrieval only + the same answer/refusal rules. "
                "GraphRAG = routing + vector + BM25 + graph + community summaries + reranker. "
                "All metrics are measured from this run."
            ),
        },
        "summary": {
            "vector": summarize(vector_rows),
            "graphrag": summarize(graphrag_rows),
        },
        "runs": runs,
    }

    out_dir = Path(output_dir or cfg.eval_output_dir)
    report["meta"]["total_seconds"] = round(time.perf_counter() - started, 2)
    files = save_results(report, out_dir)
    report["files"] = {key: str(value) for key, value in files.items()}
    return report


def format_evaluation_report(report: Dict) -> str:
    """Human-readable table for the CLI."""
    meta = report["meta"]
    lines = [
        f"Questions: {meta['total_questions']} "
        f"(answerable={meta['answerable']}, multi-hop={meta['multi_hop']}, "
        f"unanswerable={meta['unanswerable']})",
        f"Mode: {meta['llm_mode']} | reranker: {'on' if meta['reranker'] else 'off'} | "
        f"scoring: {meta['scoring']}",
        "",
        f"{'System':<10} {'Accuracy':>9} {'Citation':>9} {'Hit rate':>9} "
        f"{'Refusal':>8} {'Latency(ms)':>12}",
        "-" * 64,
    ]

    def fmt(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    for system in ("vector", "graphrag"):
        stats = report["summary"][system]
        lines.append(
            f"{system:<10} {fmt(stats['accuracy']):>9} "
            f"{fmt(stats['citation_correctness']):>9} "
            f"{fmt(stats['retrieval_hit_rate']):>9} "
            f"{fmt(stats['refusal_accuracy']):>8} "
            f"{stats['avg_latency_ms']:>12.2f}"
        )
    lines.append("")
    lines.append("All numbers are measured from this run only (no fake metrics).")
    for key, path in report.get("files", {}).items():
        lines.append(f"  {key}: {path}")
    return "\n".join(lines)
