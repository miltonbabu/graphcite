"""Optional Neo4j export (Phase 5).

NetworkX remains the default zero-dependency graph store. If NEO4J_URI is set
(for example after `docker compose up -d`), the graph is also exported to Neo4j
so it can be explored in Neo4j Browser. Any connection error falls back to
NetworkX without breaking the app.
"""

import logging
import re
from typing import Dict, Optional

from .config import Settings, settings as default_settings

logger = logging.getLogger(__name__)

APP_TAG = "graphrag-qa"


def relationship_type(relation: str) -> str:
    """Convert a relation phrase into a safe Cypher relationship type."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", relation.strip().upper()).strip("_")
    return cleaned or "RELATED_TO"


def is_configured(cfg: Settings) -> bool:
    return bool(cfg.neo4j_uri)


def sync_to_neo4j(
    graph_store,
    cfg: Settings = default_settings,
    driver=None,
) -> Dict:
    """Export the NetworkX graph into Neo4j. Returns a status dictionary."""
    if driver is None and not is_configured(cfg):
        return {
            "enabled": False,
            "synced": False,
            "message": "NEO4J_URI not set; using NetworkX only.",
        }

    owns_driver = driver is None
    if owns_driver:
        try:
            from neo4j import GraphDatabase
        except ImportError:
            return {
                "enabled": True,
                "synced": False,
                "message": "neo4j package is not installed; using NetworkX only.",
            }
        driver = GraphDatabase.driver(
            cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password)
        )

    try:
        with driver.session() as session:
            # Only delete this app's nodes, never the whole database.
            session.run("MATCH (n:Entity {app: $app}) DETACH DELETE n", app=APP_TAG)

            for key, attrs in graph_store.graph.nodes(data=True):
                session.run(
                    "MERGE (n:Entity {app: $app, key: $key}) "
                    "SET n.name = $name, n.type = $type, n.description = $description, "
                    "n.mentions = $mentions, n.chunks = $chunks",
                    app=APP_TAG,
                    key=key,
                    name=attrs["name"],
                    type=attrs.get("type", "ENTITY"),
                    description=attrs.get("description", ""),
                    mentions=int(attrs.get("mentions", 1)),
                    chunks=list(attrs.get("chunks", [])),
                )

            for source, target, attrs in graph_store.graph.edges(data=True):
                relations = attrs.get("relations") or ["RELATED_TO"]
                for relation in relations:
                    rel_type = relationship_type(relation)
                    session.run(
                        f"MATCH (a:Entity {{app: $app, key: $source}}), "
                        f"(b:Entity {{app: $app, key: $target}}) "
                        f"MERGE (a)-[r:{rel_type} {{app: $app}}]->(b) "
                        "SET r.confidence = $confidence, r.evidence = $evidence, r.chunks = $chunks",
                        app=APP_TAG,
                        source=source,
                        target=target,
                        confidence=float(attrs.get("confidence", 0.4)),
                        evidence=attrs.get("evidence", ""),
                        chunks=list(attrs.get("chunks", [])),
                    )
    except Exception as exc:
        logger.warning("Neo4j sync failed (%s); NetworkX graph is still available.", exc)
        return {
            "enabled": True,
            "synced": False,
            "message": f"Neo4j sync failed: {exc}",
        }
    finally:
        if owns_driver:
            driver.close()

    stats = graph_store.stats()
    return {
        "enabled": True,
        "synced": True,
        "entities": stats["entities"],
        "relations": stats["relations"],
        "message": (
            f"Graph exported to Neo4j ({stats['entities']} entities, "
            f"{stats['relations']} relations)."
        ),
    }
