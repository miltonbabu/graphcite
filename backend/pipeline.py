"""One-call pipeline helpers used by the UI and API.

rebuild_pipeline() parses documents, builds Chroma chunks, rebuilds the graph
and communities, and syncs SQLite metadata. rebuild_graph_and_communities()
recomputes graph and summaries after a document is deleted without re-parsing
the remaining files."""

import threading
from pathlib import Path
from typing import Dict, List, Optional

from .communities import build_communities
from .config import SAMPLE_DOCS_DIR, Settings, settings as default_settings
from .document_db import DocumentDB, sync_from_index
from .extraction import build_graph
from .graph_store import GraphStore
from .ingest import build_index
from .vector_store import VectorStore

# Streamlit sessions share cached stores, so index rebuilds must not overlap.
_PIPELINE_LOCK = threading.RLock()


def pipeline_lock() -> threading.RLock:
    """Reentrant lock guarding index, graph, and community mutations."""
    return _PIPELINE_LOCK


def ensure_metadata_db(
    cfg: Settings = default_settings,
    store: Optional[VectorStore] = None,
    docs_dir: Optional[Path] = None,
    extra_dirs: Optional[List[Path]] = None,
) -> DocumentDB:
    """Create/sync the SQLite document metadata DB with files on disk."""
    db = DocumentDB(cfg.metadata_db_path)
    if store is not None:
        sync_from_index(db, store, docs_dir or SAMPLE_DOCS_DIR, extra_dirs)
    return db


def rebuild_pipeline(
    embedder,
    store: VectorStore,
    summary_store: VectorStore,
    graph_store: GraphStore,
    cfg: Settings = default_settings,
    docs_dir: Optional[Path] = None,
    extra_dirs: Optional[List[Path]] = None,
) -> Dict:
    """Rebuild chunk index, knowledge graph, community summaries, and metadata DB."""
    with _PIPELINE_LOCK:
        source_dir = docs_dir or SAMPLE_DOCS_DIR
        chunk_count = build_index(
            source_dir,
            embedder,
            store,
            rebuild=True,
            extra_dirs=extra_dirs,
        )
        graph_stats = build_graph(store.all_chunks(), graph_store, cfg, rebuild=True)
        graph_store.save()
        communities = build_communities(graph_store, embedder, summary_store, cfg, rebuild=True)

        db = DocumentDB(cfg.metadata_db_path)
        records = sync_from_index(db, store, source_dir, extra_dirs)
        return {
            "chunks": chunk_count,
            "entities": graph_stats["entities"],
            "relations": graph_stats["relations"],
            "communities": len(communities),
            "documents": len(records),
        }


def rebuild_graph_and_communities(
    embedder,
    store: VectorStore,
    summary_store: VectorStore,
    graph_store: GraphStore,
    cfg: Settings = default_settings,
) -> Dict:
    """Rebuild graph + communities from the current chunks in the vector store."""
    with _PIPELINE_LOCK:
        graph_stats = build_graph(store.all_chunks(), graph_store, cfg, rebuild=True)
        graph_store.save()
        communities = build_communities(graph_store, embedder, summary_store, cfg, rebuild=True)
        return {
            "entities": graph_stats["entities"],
            "relations": graph_stats["relations"],
            "communities": len(communities),
        }
