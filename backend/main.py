"""FastAPI server layer for GraphCite.

Run with:
    uvicorn backend.main:app --reload --port 8000

Interactive docs: http://127.0.0.1:8000/docs
Endpoints: health, ask, compare, documents (list/upload/delete), rebuild,
communities, graph, visualize, evaluate.
"""

import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .answer import answer_question
from .communities import load_communities
from .config import settings
from .embeddings import Embedder
from .evaluate import answer_vector_only, run_evaluation
from .graph_store import GraphStore
from .ingest import SUPPORTED_EXTENSIONS
from .pipeline import (
    ensure_metadata_db,
    rebuild_graph_and_communities,
    rebuild_pipeline,
)
from .vector_store import VectorStore
from .visualize import save_graph_html

app = FastAPI(
    title="GraphCite API",
    version="1.0.0",
    description="Knowledge-graph enhanced RAG: hybrid retrieval, citations, and evaluation.",
)

# Lazily initialized shared resources (one model/store per server process).
_resources: Optional[Dict] = None


def get_resources() -> Dict:
    global _resources
    if _resources is None:
        embedder = Embedder(settings.embedding_model)
        store = VectorStore(settings.chroma_dir)
        summary_store = VectorStore(settings.chroma_dir, collection_name="communities")
        graph_store = GraphStore(settings.graph_path)
        extra = [settings.uploads_dir] if settings.uploads_dir.exists() else None
        if (
            store.count() == 0
            or graph_store.stats()["entities"] == 0
            or summary_store.count() == 0
        ):
            rebuild_pipeline(
                embedder,
                store,
                summary_store,
                graph_store,
                settings,
                extra_dirs=extra,
            )
        document_db = ensure_metadata_db(settings, store, extra_dirs=extra)
        _resources = {
            "embedder": embedder,
            "store": store,
            "summary_store": summary_store,
            "graph_store": graph_store,
            "document_db": document_db,
        }
    return _resources


# ---------- schemas ----------


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question about the indexed documents")
    top_k: Optional[int] = Field(None, ge=1, le=20)
    graph_hops: Optional[int] = Field(None, ge=1, le=3)
    use_reranker: Optional[bool] = None
    model: Optional[str] = None
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=20)


class EvaluateRequest(BaseModel):
    top_k: Optional[int] = Field(None, ge=1, le=20)


def _request_cfg(payload: AskRequest):
    overrides = {}
    if payload.top_k is not None:
        overrides["top_k"] = payload.top_k
    if payload.graph_hops is not None:
        overrides["graph_hops"] = payload.graph_hops
    if payload.use_reranker is not None:
        overrides["use_reranker"] = payload.use_reranker
    if payload.model is not None:
        overrides["llm_model"] = payload.model
    if payload.temperature is not None:
        overrides["temperature"] = payload.temperature
    return replace(settings, **overrides) if overrides else settings


# ---------- endpoints ----------


@app.get("/health")
def health() -> Dict:
    resources = get_resources()
    graph_stats = resources["graph_store"].stats()
    return {
        "status": "ok",
        "llm_mode": "llm" if settings.llm_api_key else "offline",
        "chunks": resources["store"].count(),
        "documents": len(resources["store"].list_documents()),
        "entities": graph_stats["entities"],
        "relations": graph_stats["relations"],
        "communities": resources["summary_store"].count(),
        "metadata_documents": resources["document_db"].count(),
    }


@app.post("/ask")
def ask(payload: AskRequest) -> Dict:
    resources = get_resources()
    cfg = _request_cfg(payload)
    result = answer_question(
        payload.question,
        resources["embedder"],
        resources["store"],
        cfg,
        cfg.top_k,
        graph_store=resources["graph_store"],
        summary_store=resources["summary_store"],
    )
    return {
        "question": payload.question,
        "answer": result["answer"],
        "mode": result["mode"],
        "route": result.get("route"),
        "citations": result["citations"],
        "paths": result["paths"],
        "retrieval": result.get("retrieval"),
    }


@app.post("/compare")
def compare(payload: CompareRequest) -> Dict:
    resources = get_resources()
    overrides = {"top_k": payload.top_k} if payload.top_k is not None else {}
    cfg = replace(settings, **overrides) if overrides else settings

    started = time.perf_counter()
    vector_result = answer_vector_only(
        payload.question, resources["embedder"], resources["store"], cfg, cfg.top_k
    )
    vector_ms = round((time.perf_counter() - started) * 1000, 2)

    started = time.perf_counter()
    graph_result = answer_question(
        payload.question,
        resources["embedder"],
        resources["store"],
        cfg,
        cfg.top_k,
        graph_store=resources["graph_store"],
        summary_store=resources["summary_store"],
    )
    graph_ms = round((time.perf_counter() - started) * 1000, 2)

    return {
        "question": payload.question,
        "vector": {
            "answer": vector_result["answer"],
            "mode": vector_result["mode"],
            "citations": vector_result["citations"],
            "latency_ms": vector_ms,
        },
        "graphrag": {
            "answer": graph_result["answer"],
            "mode": graph_result["mode"],
            "route": graph_result.get("route"),
            "citations": graph_result["citations"],
            "paths": graph_result["paths"],
            "retrieval": graph_result.get("retrieval"),
            "latency_ms": graph_ms,
        },
    }


@app.get("/documents")
def list_documents() -> Dict:
    resources = get_resources()
    return {
        "documents": resources["store"].list_documents(),
        "metadata": resources["document_db"].list_documents(),
        "chunks": resources["store"].count(),
    }


@app.post("/documents/upload")
async def upload_documents(files: List[UploadFile] = File(...)) -> Dict:
    resources = get_resources()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    saved: List[str] = []
    for upload in files:
        filename = Path(upload.filename or "").name
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {filename or 'unknown'}",
            )
        content = await upload.read()
        (settings.uploads_dir / filename).write_bytes(content)
        saved.append(filename)

    stats = rebuild_pipeline(
        resources["embedder"],
        resources["store"],
        resources["summary_store"],
        resources["graph_store"],
        settings,
        extra_dirs=[settings.uploads_dir],
    )
    return {
        "uploaded": saved,
        "stats": stats,
        "documents": resources["store"].list_documents(),
        "metadata": resources["document_db"].list_documents(),
    }


@app.delete("/documents/{doc_name}")
def delete_document(doc_name: str) -> Dict:
    if Path(doc_name).name != doc_name:
        raise HTTPException(status_code=400, detail="Invalid document name")

    resources = get_resources()
    removed = resources["store"].delete_document(doc_name)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Document not found")

    upload_path = settings.uploads_dir / doc_name
    if upload_path.exists():
        upload_path.unlink()
    resources["document_db"].delete_document(doc_name)

    stats = rebuild_graph_and_communities(
        resources["embedder"],
        resources["store"],
        resources["summary_store"],
        resources["graph_store"],
        settings,
    )
    return {
        "deleted": doc_name,
        "chunks_removed": removed,
        "stats": stats,
        "documents": resources["store"].list_documents(),
        "metadata": resources["document_db"].list_documents(),
    }


@app.post("/rebuild")
def rebuild() -> Dict:
    resources = get_resources()
    extra = [settings.uploads_dir] if settings.uploads_dir.exists() else None
    stats = rebuild_pipeline(
        resources["embedder"],
        resources["store"],
        resources["summary_store"],
        resources["graph_store"],
        settings,
        extra_dirs=extra,
    )
    return {
        "stats": stats,
        "documents": resources["store"].list_documents(),
        "metadata": resources["document_db"].list_documents(),
    }


@app.get("/communities")
def communities() -> Dict:
    records = load_communities(settings.communities_path)
    return {"count": len(records), "communities": records}


@app.get("/graph")
def graph() -> Dict:
    resources = get_resources()
    return {
        "stats": resources["graph_store"].stats(),
        "edges": resources["graph_store"].all_edges(),
    }


@app.post("/visualize")
def visualize() -> Dict:
    resources = get_resources()
    path = save_graph_html(
        resources["graph_store"],
        settings.visualization_path,
        communities=load_communities(settings.communities_path),
    )
    return {"path": str(path)}


@app.post("/evaluate")
def evaluate(payload: EvaluateRequest) -> Dict:
    resources = get_resources()
    report = run_evaluation(
        resources["embedder"],
        resources["store"],
        resources["graph_store"],
        resources["summary_store"],
        settings,
        top_k=payload.top_k,
    )
    return {
        "meta": report["meta"],
        "summary": report["summary"],
        "files": report.get("files", {}),
    }
