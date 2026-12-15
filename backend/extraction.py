"""Entity / relation extraction from chunks and knowledge graph construction.

Two modes:
- LLM mode (when LLM_API_KEY is set): asks the LLM for strict JSON.
- Offline fallback: capitalized phrases become entities and entities in the
  same sentence get a co_occurs_with relation so the pipeline still runs.
build_graph() runs extraction over all chunks and returns a NetworkX graph."""

import json
import logging
import re
from typing import Dict, List

from .config import Settings, settings as default_settings
from .llm import call_llm

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You extract a knowledge graph from one text passage.
Return ONLY valid JSON with this exact shape:
{
  "entities": [{"name": "exact name from text", "type": "PERSON|ORG|CONCEPT|PLACE|TECH", "description": "short description"}],
  "relations": [{"source": "entity name", "relation": "short verb phrase", "target": "entity name", "evidence": "short quote from text"}]
}
Rules:
- Use exact entity names from the text.
- Relation should be a short verb phrase such as "combines", "studies_at", "researches".
- Only include relations supported by the text.
- No markdown, no comments, no extra text outside the JSON."""

OS_STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "he", "she",
    "they", "we", "you", "i", "in", "on", "at", "for", "and", "or", "but", "if",
    "when", "while", "first", "second", "third", "fourth", "finally", "then",
    "next", "also", "however", "answer", "question", "evidence",
    "profile", "skills", "research", "current", "project", "vector", "graph",
}

ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9-]+(?:[ \t]+[A-Z][A-Za-z0-9-]+){0,3}|GraphRAG|RAG|LLM|AI)\b"
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize_name(name: str) -> str:
    """Normalization used for entity de-duplication (case and spaces)."""
    return re.sub(r"\s+", " ", name.strip().strip(".,;:()[]{}\"'")).lower()


def _clean_entity(item: Dict) -> Dict:
    name = str(item.get("name", "")).strip()
    return {
        "name": name,
        "type": str(item.get("type", "CONCEPT")).upper(),
        "description": str(item.get("description", "")).strip(),
    }


def _clean_relation(item: Dict) -> Dict:
    return {
        "source": str(item.get("source", "")).strip(),
        "relation": str(item.get("relation", "related_to")).strip(),
        "target": str(item.get("target", "")).strip(),
        "evidence": str(item.get("evidence", "")).strip(),
    }


def parse_extraction(raw: str) -> Dict:
    """Parse and validate the LLM JSON answer; return empty lists on bad output."""
    text = raw.strip()
    # Models sometimes wrap JSON in ```json ... ``` fences.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {"entities": [], "relations": [], "method": "llm"}

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {"entities": [], "relations": [], "method": "llm"}

    entities = [_clean_entity(e) for e in data.get("entities", []) if isinstance(e, dict)]
    relations = [_clean_relation(r) for r in data.get("relations", []) if isinstance(r, dict)]
    entities = [e for e in entities if e["name"]]
    relations = [r for r in relations if r["source"] and r["target"]]
    return {"entities": entities, "relations": relations, "method": "llm"}


def heuristic_extract(text: str) -> Dict:
    """Offline fallback: capitalized phrases + co-occurrence relations."""
    entities: Dict[str, Dict] = {}
    relations: List[Dict] = []

    for sentence in SENTENCE_SPLIT.split(text):
        names: List[str] = []
        for match in ENTITY_PATTERN.findall(sentence):
            name = match.strip()
            if name.lower() in OS_STOPWORDS:
                continue
            if len(name) <= 2 and not name.isupper():
                continue
            key = normalize_name(name)
            if key not in entities:
                entities[key] = {"name": name, "type": "ENTITY", "description": ""}
            if name not in names:
                names.append(name)

        # Simple fallback relation: entities mentioned in the same sentence.
        for i in range(len(names) - 1):
            relations.append(
                {
                    "source": names[i],
                    "relation": "co_occurs_with",
                    "target": names[i + 1],
                    "evidence": sentence.strip()[:200],
                }
            )

    return {"entities": list(entities.values()), "relations": relations, "method": "heuristic"}


def extract_chunk(chunk: Dict, cfg: Settings = default_settings) -> Dict:
    """Extract entities and relations for one chunk."""
    if cfg.llm_api_key:
        try:
            raw = call_llm(
                cfg,
                [
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": chunk["text"]},
                ],
                temperature=0.0,
            )
            data = parse_extraction(raw)
            if data["entities"] or data["relations"]:
                return data
            logger.warning("LLM returned unusable JSON for %s; using heuristic.", chunk["id"])
        except Exception as exc:  # API failure should not break graph building
            logger.warning("LLM extraction failed (%s); using heuristic.", exc)

    return heuristic_extract(chunk["text"])


def build_graph(
    chunks: List[Dict],
    graph_store,
    cfg: Settings = default_settings,
    rebuild: bool = True,
) -> Dict:
    """Run extraction over all chunks and add them to the graph store."""
    if rebuild:
        graph_store.clear()

    for chunk in chunks:
        data = extract_chunk(chunk, cfg)
        confidence = 0.9 if data.get("method") == "llm" else 0.4
        graph_store.add_extraction(data, chunk, confidence=confidence)

    return graph_store.stats()
