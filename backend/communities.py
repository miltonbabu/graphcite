"""Community detection and summaries (Phase 4, Microsoft GraphRAG style).

Louvain groups closely connected graph entities into communities. For each
community we build a grounded fact sheet, ask the LLM for a short summary, and
store the summary as a retrievable document. Global questions ("what are the
main themes?") then retrieve these summaries instead of single chunks.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from networkx.algorithms.community import louvain_communities

from .config import Settings, settings as default_settings
from .llm import call_llm

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """You summarize one entity community from a knowledge graph.
Use ONLY the facts provided. Do not add outside knowledge.
Write 2-4 clear sentences mentioning the most important entities and how they are related.
No markdown, no bullet points."""


def detect_communities(graph_store) -> List[List[str]]:
    """Run Louvain community detection; return sorted lists of node keys."""
    graph = graph_store.graph
    if graph.number_of_nodes() == 0:
        return []
    if graph.number_of_edges() == 0:
        return [[node] for node in sorted(graph.nodes())]

    try:
        communities = louvain_communities(graph.to_undirected(), seed=42)
    except Exception as exc:
        logger.warning("Louvain failed (%s); using one community.", exc)
        return [sorted(graph.nodes())]

    result = [sorted(community) for community in communities]
    result.sort(key=lambda nodes: (-len(nodes), nodes[0]))
    return result


def _relation_lines(graph, keys: List[str]) -> List[str]:
    key_set = set(keys)
    lines = []
    for source, target, attrs in graph.edges(data=True):
        if source in key_set and target in key_set:
            relation = ", ".join(attrs.get("relations", []))
            evidence = (attrs.get("evidence", "") or "")[:160].replace("\n", " ")
            line = f"- {graph.nodes[source]['name']} --{relation}--> {graph.nodes[target]['name']}"
            if evidence:
                line += f" (evidence: {evidence})"
            lines.append(line)
    return lines


def describe_community(graph_store, keys: List[str], index: int) -> str:
    """Grounded fact sheet used as input for the LLM summary."""
    graph = graph_store.graph
    names = [graph.nodes[k]["name"] for k in keys]

    lines = [f"Community {index + 1} has {len(keys)} entities: {', '.join(names)}.", "Entities:"]
    for key in keys:
        node = graph.nodes[key]
        description = (node.get("description") or "")[:200]
        if description:
            lines.append(f"- {node['name']} ({node.get('type', 'ENTITY')}): {description}")
        else:
            lines.append(f"- {node['name']} ({node.get('type', 'ENTITY')})")

    relations = _relation_lines(graph, keys)
    if relations:
        lines.append("Relations:")
        lines.extend(relations)
    return "\n".join(lines)


def heuristic_summary(graph_store, keys: List[str], index: int) -> str:
    """Offline template summary (used when LLM_API_KEY is missing)."""
    graph = graph_store.graph
    names = [graph.nodes[k]["name"] for k in keys]

    noun = "entity" if len(names) == 1 else "entities"
    parts = [f"Community {index + 1} groups {len(names)} {noun}: {', '.join(names)}."]
    relations = _relation_lines(graph, keys)
    if relations:
        short = [line[2:].split(" (evidence:")[0] for line in relations[:6]]
        parts.append("Key relations: " + "; ".join(short) + ".")

    descriptions = []
    for key in keys:
        node = graph.nodes[key]
        if node.get("description"):
            descriptions.append(f"{node['name']}: {node['description']}")
    if descriptions:
        parts.append(" ".join(descriptions[:4]))
    return " ".join(parts)


def summarize_community(facts: str, fallback_summary: str, cfg: Settings) -> str:
    """Ask the LLM for a summary; fall back to the template on any failure."""
    if cfg.llm_api_key:
        try:
            text = call_llm(
                cfg,
                [
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": facts},
                ],
                temperature=0.0,
            )
            if text:
                return text
        except Exception as exc:
            logger.warning("LLM community summary failed (%s); using template.", exc)
    return fallback_summary


def build_communities(
    graph_store,
    embedder,
    summary_store,
    cfg: Settings = default_settings,
    rebuild: bool = True,
    communities_path: Optional[Path] = None,
) -> List[Dict]:
    """Detect communities, summarize them, store summaries in Chroma + JSON."""
    path = Path(communities_path or cfg.communities_path)
    if rebuild:
        summary_store.clear()

    communities = detect_communities(graph_store)
    records: List[Dict] = []
    summary_chunks: List[Dict] = []

    for index, keys in enumerate(communities):
        facts = describe_community(graph_store, keys, index)
        fallback = heuristic_summary(graph_store, keys, index)
        summary = summarize_community(facts, fallback, cfg)
        entity_names = [graph_store.graph.nodes[k]["name"] for k in keys]
        key_set = set(keys)

        record = {
            "id": f"community::{index}",
            "index": index,
            "title": f"Community {index + 1}",
            "entities": entity_names,
            "entity_count": len(keys),
            "relation_count": sum(
                1 for s, t in graph_store.graph.edges() if s in key_set and t in key_set
            ),
            "summary": summary,
            "facts": facts,
            "method": "llm" if cfg.llm_api_key else "heuristic",
        }
        records.append(record)
        summary_chunks.append(
            {
                "id": record["id"],
                "doc": record["title"],
                "page": 1,
                "chunk_id": index,
                "text": summary,
            }
        )

    if summary_chunks:
        embeddings = embedder.embed_texts([chunk["text"] for chunk in summary_chunks])
        summary_store.add(summary_chunks, embeddings)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def load_communities(path: Optional[Path] = None) -> List[Dict]:
    """Read saved community records from JSON."""
    target = Path(path or default_settings.communities_path)
    if not target.exists():
        return []
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
