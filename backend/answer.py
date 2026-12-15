"""Grounded answer generation with citations, graph reasoning paths, and refusal.

Builds an evidence-only prompt from retrieved chunks and graph paths, asks the
LLM to cite each claim as [doc p.N], and refuses with a fixed sentence when the
evidence is weak or missing. Offline mode returns the best passage with a
citation plus similarity and lexical-overlap refusal guards."""

import logging
import re
from typing import Dict, List, Optional

from .config import Settings, settings as default_settings
from .llm import call_llm
from .retrieval import hybrid_retrieve

logger = logging.getLogger(__name__)

REFUSAL = "I don't know based on the provided documents."

STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "he", "she",
    "they", "we", "you", "i", "in", "on", "at", "for", "and", "or", "but", "if",
    "of", "to", "is", "are", "was", "were", "be", "been", "being", "do", "does",
    "did", "have", "has", "had", "can", "could", "will", "would", "should",
    "must", "may", "might", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "many", "much", "from", "by", "as", "with", "about",
    "into", "than", "then", "there", "here", "not", "no", "yes", "all", "any",
    "each", "some", "only", "own", "same", "very", "just", "also", "more",
    "most", "other", "such", "up", "down", "out", "over", "under", "again",
}


def _content_words(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if len(word) > 2 and word not in STOPWORDS}


def _has_lexical_overlap(question: str, hits: List[Dict]) -> bool:
    """Offline relevance guard: the evidence must share a content word with the question."""
    question_words = _content_words(question)
    if not question_words:
        return True
    evidence_words: set = set()
    for hit in hits:
        evidence_words |= _content_words(hit.get("text", ""))
    return bool(question_words & evidence_words)

SYSTEM_PROMPT = """You are a careful question-answering assistant.
Answer ONLY from the evidence passages and knowledge graph paths provided by the user.
Rules:
1. Every factual claim must end with a citation like [filename p.3].
2. Use the knowledge graph paths to connect facts across chunks, but cite the passage evidence.
3. Do not use outside knowledge and do not guess.
4. If the evidence is not enough, reply exactly: "I don't know based on the provided documents."
5. Keep the answer short and clear."""


def chunk_label(chunk_id: str) -> str:
    """Turn an internal chunk id like 'doc.pdf::p3::c0' into 'doc.pdf p.3'."""
    try:
        doc, page_part, _ = chunk_id.split("::")
        return f"{doc} p.{page_part.lstrip('p')}"
    except ValueError:
        return chunk_id


def format_evidence(hits: List[Dict]) -> str:
    """Turn retrieved chunks into numbered evidence lines for the LLM prompt."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"[{i}] Source: {hit['doc']} p.{hit['page']}\n{hit['text']}")
    return "\n\n".join(blocks)


def format_paths(paths: List[Dict]) -> str:
    """Format graph relation triples as 'A --relation--> B (source: doc p.N)'."""
    lines = []
    for path in paths:
        sources = ", ".join(chunk_label(cid) for cid in path.get("chunks", []))
        suffix = f" (source: {sources})" if sources else ""
        lines.append(f"- {path['source']} --{path['relation']}--> {path['target']}{suffix}")
    return "\n".join(lines)


def build_messages(
    question: str,
    hits: List[Dict],
    paths: Optional[List[Dict]] = None,
) -> List[Dict[str, str]]:
    """Build the chat messages sent to the LLM."""
    graph_section = ""
    if paths:
        graph_section = f"Knowledge graph paths:\n{format_paths(paths)}\n\n"

    user_prompt = (
        f"Evidence:\n{format_evidence(hits)}\n\n"
        f"{graph_section}"
        f"Question: {question}\n"
        "Answer using only the evidence above and cite each claim."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def format_citations(hits: List[Dict]) -> List[Dict]:
    """Citation objects shown in CLI/UI; can be expanded to the full chunk text."""
    citations = []
    for hit in hits:
        similarity = hit.get("similarity")
        citations.append(
            {
                "doc": hit["doc"],
                "page": hit["page"],
                "chunk_id": hit["chunk_id"],
                "similarity": round(similarity, 3) if similarity is not None else None,
                "source": hit.get("source", "vector"),
                "sources": hit.get("sources", [hit.get("source", "vector")]),
                "rerank_score": hit.get("rerank_score"),
                "text": hit["text"],
            }
        )
    return citations


def _offline_answer(
    hits: List[Dict],
    min_similarity: float,
    question: Optional[str] = None,
) -> str:
    """No API key / LLM failure: return the best matching passage with a citation.

    This is clearly labelled as offline mode, so it is never mistaken for an
    LLM-generated answer. Two simple refusal guards are used: a minimum vector
    similarity and a lexical overlap check between the question and the
    retrieved passages.
    """
    best = hits[0]
    similarities = [hit.get("similarity") for hit in hits if hit.get("similarity") is not None]
    if similarities and max(similarities) < min_similarity:
        return REFUSAL
    if question and not _has_lexical_overlap(question, hits):
        return REFUSAL

    return (
        "(Offline mode: no LLM_API_KEY configured) Best matching passage:\n"
        f"{best['text']} [{best['doc']} p.{best['page']}]"
    )


def answer_question(
    question: str,
    embedder,
    store,
    cfg: Settings = default_settings,
    top_k: int = None,
    graph_store=None,
    summary_store=None,
    hops: int = None,
) -> Dict:
    """Hybrid retrieve (vector + BM25 + graph + community summaries) and answer."""
    retrieval = hybrid_retrieve(
        question,
        embedder,
        store,
        cfg=cfg,
        top_k=top_k,
        graph_store=graph_store,
        summary_store=summary_store,
        hops=hops,
    )
    hits = retrieval["hits"]
    paths = retrieval["paths"]
    route = retrieval["route"]

    if not hits:
        return {
            "answer": REFUSAL,
            "citations": [],
            "hits": [],
            "paths": [],
            "mode": "refusal",
            "route": route,
            "retrieval": retrieval["counts"],
        }

    if not cfg.llm_api_key:
        return {
            "answer": _offline_answer(hits, cfg.min_similarity, question),
            "citations": format_citations(hits),
            "hits": hits,
            "paths": paths,
            "mode": "offline",
            "route": route,
            "retrieval": retrieval["counts"],
        }

    try:
        answer = call_llm(cfg, build_messages(question, hits, paths))
        mode = "llm"
    except Exception as exc:  # timeout, bad key, network error -> stay usable
        logger.warning("LLM call failed (%s); falling back to offline mode.", exc)
        answer = _offline_answer(hits, cfg.min_similarity, question)
        mode = "offline-fallback"

    return {
        "answer": answer,
        "citations": format_citations(hits),
        "hits": hits,
        "paths": paths,
        "mode": mode,
        "route": route,
        "retrieval": retrieval["counts"],
    }
