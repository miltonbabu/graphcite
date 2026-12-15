"""Hybrid retrieval (Phase 4): routing + vector + BM25 + graph + community summaries.

1. Query routing   -> local (entity question), multi-hop, or global (theme/summary)
2. Vector search   -> semantic similarity ("car" ~ "automobile")
3. BM25 search     -> exact keyword match, good for names and rare terms
4. Graph search    -> follow relations from entities in the question
5. Global search   -> retrieve community summaries (GraphRAG global search)
6. Merge + dedupe  -> one hit per chunk, remembering which methods found it
7. Rerank          -> cross-encoder orders the final candidates
"""

import re
from typing import Dict, List, Optional

from rank_bm25 import BM25Plus

from .config import Settings, settings as default_settings
from .rerank import rerank_hits

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

GLOBAL_CUES = (
    "summary",
    "summarize",
    "overview",
    "overall",
    "main theme",
    "main themes",
    "key theme",
    "key themes",
    "key topics",
    "what is this document about",
    "what are the documents about",
    "across the documents",
    "across all documents",
    "all documents",
)
MULTIHOP_CUES = (
    "relationship between",
    "connection between",
    "how does",
    "why does",
    "compare",
    "relate",
    "relates to",
    "through",
    "affect",
    "influence",
)


def classify_question(question: str, graph_store=None) -> str:
    """Small rule-based query router: 'global', 'multi-hop', or 'local'."""
    lowered = question.lower()
    if any(cue in lowered for cue in GLOBAL_CUES):
        return "global"
    if any(cue in lowered for cue in MULTIHOP_CUES):
        return "multi-hop"
    if graph_store is not None and len(graph_store.find_entities(question)) >= 2:
        return "multi-hop"
    return "local"


def tokenize(text: str) -> List[str]:
    """Simple lowercase word tokenizer used by BM25."""
    return TOKEN_PATTERN.findall(text.lower())


def retrieve(question: str, embedder, store, top_k: int = 4) -> List[Dict]:
    """Vector search: embed the question and return similar chunks."""
    if store.count() == 0:
        return []
    query_embedding = embedder.embed_query(question)
    hits = store.search(query_embedding, top_k=top_k)
    for hit in hits:
        hit["source"] = "vector"
    return hits


def bm25_retrieve(question: str, chunks: List[Dict], top_k: int = 4) -> List[Dict]:
    """Keyword search with BM25 over all chunks."""
    if not chunks:
        return []
    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    query_tokens = tokenize(question)
    if not query_tokens:
        return []

    # BM25Plus keeps scores positive even on tiny demo corpora (BM25Okapi can
    # return zero when a term appears in half of a 2-document collection).
    bm25 = BM25Plus(corpus)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)

    hits: List[Dict] = []
    for chunk, score in ranked[:top_k]:
        if score <= 0:
            break
        hit = dict(chunk)
        hit["bm25_score"] = round(float(score), 4)
        hit["similarity"] = None
        hit["source"] = "bm25"
        hits.append(hit)
    return hits


def summary_retrieve(
    question: str,
    embedder,
    summary_store,
    top_k: int = 3,
) -> List[Dict]:
    """Global search: find the most relevant community summaries."""
    if summary_store is None or summary_store.count() == 0:
        return []
    hits = summary_store.search(embedder.embed_query(question), top_k=top_k)
    for hit in hits:
        hit["source"] = "community"
    return hits


def graph_retrieve(
    question: str,
    graph_store,
    store,
    hops: int = 2,
    max_paths: int = 12,
    max_chunks: int = 4,
) -> Dict:
    """Follow graph relations from entities in the question.

    Returns:
      paths: relation triples (source, relation, target, chunks)
      hits:  evidence chunks referenced by those relations
    """
    if graph_store is None or graph_store.stats()["entities"] == 0:
        return {"paths": [], "hits": []}

    entity_keys = graph_store.find_entities(question)
    if not entity_keys:
        return {"paths": [], "hits": []}

    paths: List[Dict] = []
    seen_paths = set()
    for key in entity_keys:
        for edge in graph_store.neighbors(key, hops=hops):
            signature = (edge["source"], edge["relation"], edge["target"])
            if signature in seen_paths:
                continue
            seen_paths.add(signature)
            paths.append(edge)
            if len(paths) >= max_paths:
                break
        if len(paths) >= max_paths:
            break

    hits: List[Dict] = []
    seen_chunks = set()
    for path in paths:
        for chunk_id in path.get("chunks", []):
            if chunk_id in seen_chunks:
                continue
            seen_chunks.add(chunk_id)
            chunk = store.get_by_id(chunk_id)
            if chunk:
                chunk["similarity"] = None
                chunk["source"] = "graph"
                hits.append(chunk)
            if len(hits) >= max_chunks:
                break
        if len(hits) >= max_chunks:
            break

    return {"paths": paths, "hits": hits}


def merge_hits(*groups: List[Dict]) -> List[Dict]:
    """Merge hit lists by chunk key, keeping one hit and all matched sources."""
    merged: List[Dict] = []
    by_key: Dict[tuple, Dict] = {}

    for hits in groups:
        for hit in hits:
            key = (hit["doc"], hit["page"], hit["chunk_id"])
            source = hit.get("source", "vector")
            if key in by_key:
                existing = by_key[key]
                if source not in existing["sources"]:
                    existing["sources"].append(source)
                if hit.get("bm25_score") is not None:
                    existing["bm25_score"] = hit["bm25_score"]
                if hit.get("similarity") is not None and existing.get("similarity") is None:
                    existing["similarity"] = hit["similarity"]
            else:
                new_hit = dict(hit)
                new_hit["source"] = source
                new_hit["sources"] = [source]
                by_key[key] = new_hit
                merged.append(new_hit)
    return merged


def hybrid_retrieve(
    question: str,
    embedder,
    store,
    cfg: Settings = default_settings,
    top_k: Optional[int] = None,
    graph_store=None,
    summary_store=None,
    hops: Optional[int] = None,
    encoder=None,
) -> Dict:
    """Route the question, run hybrid retrieval, merge, and rerank."""
    k = top_k or cfg.top_k
    route = classify_question(question, graph_store)

    vector_hits = retrieve(question, embedder, store, top_k=k)
    bm25_hits = bm25_retrieve(question, store.all_chunks(), top_k=k)

    paths: List[Dict] = []
    graph_hits: List[Dict] = []
    if graph_store is not None and graph_store.stats()["entities"] > 0:
        graph_result = graph_retrieve(
            question,
            graph_store,
            store,
            hops=hops or cfg.graph_hops,
        )
        paths = graph_result["paths"]
        graph_hits = graph_result["hits"]

    summary_hits: List[Dict] = []
    if route == "global":
        summary_hits = summary_retrieve(
            question,
            embedder,
            summary_store,
            top_k=min(3, k),
        )

    # Global questions lead with community summaries; others lead with chunks.
    if route == "global":
        merged = merge_hits(summary_hits, vector_hits, bm25_hits, graph_hits)
    else:
        merged = merge_hits(vector_hits, bm25_hits, graph_hits)

    reranked = False
    if cfg.use_reranker and merged:
        hits = rerank_hits(
            question,
            merged,
            top_n=k,
            model_name=cfg.rerank_model,
            encoder=encoder,
        )
        reranked = True
    else:
        hits = merged[:k]

    counts = {
        "vector": len(vector_hits),
        "bm25": len(bm25_hits),
        "graph": len(graph_hits),
        "community": len(summary_hits),
        "merged": len(merged),
        "final": len(hits),
    }
    return {
        "hits": hits,
        "paths": paths,
        "reranked": reranked,
        "counts": counts,
        "route": route,
    }
