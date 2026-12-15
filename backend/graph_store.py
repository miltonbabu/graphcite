"""Knowledge graph store backed by NetworkX, saved as a simple JSON file.

Nodes are entities (normalized key -> display name, type, description).
Edges are relations with relation type, confidence, evidence text, and source
chunk ids. Supports neighbor traversal up to N hops and simple JSON persistence
in data/graph.json."""

import json
from pathlib import Path
from typing import Dict, List

import networkx as nx

from .extraction import normalize_name


class GraphStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.graph = nx.DiGraph()
        self.load()

    # ---------- build ----------

    def clear(self) -> None:
        self.graph = nx.DiGraph()

    def add_entity(self, name: str, entity_type: str = "ENTITY", description: str = "", chunk_id: str = None) -> str:
        """Add or merge an entity node; returns the normalized node key."""
        key = normalize_name(name)
        if not key:
            return ""

        if key in self.graph:
            node = self.graph.nodes[key]
            node["mentions"] += 1
            if description and len(description) > len(node.get("description", "")):
                node["description"] = description
            if entity_type and node.get("type") in ("", "ENTITY"):
                node["type"] = entity_type
            if chunk_id and chunk_id not in node["chunks"]:
                node["chunks"].append(chunk_id)
        else:
            self.graph.add_node(
                key,
                name=name.strip(),
                type=entity_type or "ENTITY",
                description=description or "",
                mentions=1,
                chunks=[chunk_id] if chunk_id else [],
            )
        return key

    def add_relation(
        self,
        source: str,
        relation: str,
        target: str,
        chunk_id: str = None,
        confidence: float = 0.4,
        evidence: str = "",
    ) -> None:
        """Add a directed relation edge between two entities (creating nodes if needed)."""
        source_key = normalize_name(source)
        target_key = normalize_name(target)
        if not source_key or not target_key or source_key == target_key:
            return

        if source_key not in self.graph:
            self.add_entity(source, "ENTITY", chunk_id=chunk_id)
        if target_key not in self.graph:
            self.add_entity(target, "ENTITY", chunk_id=chunk_id)

        if self.graph.has_edge(source_key, target_key):
            edge = self.graph.edges[source_key, target_key]
            if relation and relation not in edge["relations"]:
                edge["relations"].append(relation)
            edge["confidence"] = max(edge["confidence"], confidence)
            if chunk_id and chunk_id not in edge["chunks"]:
                edge["chunks"].append(chunk_id)
            if evidence and len(evidence) > len(edge.get("evidence", "")):
                edge["evidence"] = evidence
        else:
            self.graph.add_edge(
                source_key,
                target_key,
                relations=[relation],
                confidence=confidence,
                chunks=[chunk_id] if chunk_id else [],
                evidence=evidence,
            )

    def add_extraction(self, data: Dict, chunk: Dict, confidence: float = 0.4) -> None:
        """Add entities and relations extracted from one chunk."""
        chunk_id = chunk["id"]
        for entity in data.get("entities", []):
            self.add_entity(
                entity["name"],
                entity.get("type", "ENTITY"),
                entity.get("description", ""),
                chunk_id=chunk_id,
            )
        for rel in data.get("relations", []):
            self.add_relation(
                rel["source"],
                rel.get("relation", "related_to"),
                rel["target"],
                chunk_id=chunk_id,
                confidence=confidence,
                evidence=rel.get("evidence", ""),
            )

    # ---------- query ----------

    def stats(self) -> Dict:
        return {
            "entities": self.graph.number_of_nodes(),
            "relations": self.graph.number_of_edges(),
            "method": self.graph.graph.get("method", "extraction"),
        }

    def find_entities(self, text: str) -> List[str]:
        """Node keys whose display name appears in the text (longest names first)."""
        lowered = text.lower()
        matches = [
            key
            for key, node in self.graph.nodes(data=True)
            if node["name"].lower() in lowered
        ]
        return sorted(matches, key=lambda k: len(self.graph.nodes[k]["name"]), reverse=True)

    def search_entity(self, query: str) -> List[Dict]:
        """Partial-name search for one entity (used by the CLI / graph tab)."""
        lowered = query.lower()
        return [
            {"key": key, **node}
            for key, node in self.graph.nodes(data=True)
            if lowered in node["name"].lower() or lowered in key
        ]

    def neighbors(self, key: str, hops: int = 1, max_edges: int = 40) -> List[Dict]:
        """Collect relations reachable within `hops` hops in either direction."""
        if key not in self.graph:
            return []

        frontier = {key}
        visited = {key}
        collected: List[Dict] = []
        seen_edges = set()

        for _ in range(max(1, hops)):
            next_frontier = set()
            for node in frontier:
                for source, target in self.graph.in_edges(node):
                    edge_id = (source, target)
                    if edge_id not in seen_edges:
                        seen_edges.add(edge_id)
                        collected.append(self._edge_dict(source, target))
                    next_frontier.add(source)
                for source, target in self.graph.out_edges(node):
                    edge_id = (source, target)
                    if edge_id not in seen_edges:
                        seen_edges.add(edge_id)
                        collected.append(self._edge_dict(source, target))
                    next_frontier.add(target)
                if len(collected) >= max_edges:
                    return collected[:max_edges]
            frontier = next_frontier - visited
            visited |= frontier
            if not frontier:
                break
        return collected[:max_edges]

    def _edge_dict(self, source: str, target: str) -> Dict:
        edge = self.graph.edges[source, target]
        return {
            "source": self.graph.nodes[source]["name"],
            "relation": ", ".join(edge["relations"]),
            "target": self.graph.nodes[target]["name"],
            "confidence": edge["confidence"],
            "evidence": edge.get("evidence", ""),
            "chunks": list(edge.get("chunks", [])),
        }

    def all_edges(self) -> List[Dict]:
        return [self._edge_dict(s, t) for s, t in self.graph.edges()]

    # ---------- persistence ----------

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [{"key": k, **attrs} for k, attrs in self.graph.nodes(data=True)],
            "edges": [
                {
                    "source": s,
                    "target": t,
                    "relations": attrs["relations"],
                    "confidence": attrs["confidence"],
                    "chunks": attrs.get("chunks", []),
                    "evidence": attrs.get("evidence", ""),
                }
                for s, t, attrs in self.graph.edges(data=True)
            ],
        }
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def load(self) -> None:
        """Load graph JSON if it exists; otherwise start empty."""
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return

        self.graph = nx.DiGraph()
        for node in data.get("nodes", []):
            key = node.pop("key")
            self.graph.add_node(key, **node)
        for edge in data.get("edges", []):
            self.graph.add_edge(
                edge["source"],
                edge["target"],
                relations=edge.get("relations", []),
                confidence=edge.get("confidence", 0.4),
                chunks=edge.get("chunks", []),
                evidence=edge.get("evidence", ""),
            )
