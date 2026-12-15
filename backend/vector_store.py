"""ChromaDB persistent vector store for document chunks and community summaries.

Uses one persistent client per storage path and exposes helpers to add chunks,
delete a single document's chunks by metadata filter, read chunk text by id,
and query the nearest chunks. Community summaries live in a second collection."""

from pathlib import Path
from typing import Dict, List, Optional

import chromadb

# Chroma works best with one client per storage path per process; several
# VectorStore instances (chunks, communities) share the same client.
_CLIENTS: Dict[str, object] = {}


def _get_client(persist_dir: Path):
    key = str(persist_dir.resolve())
    if key not in _CLIENTS:
        _CLIENTS[key] = chromadb.PersistentClient(path=key)
    return _CLIENTS[key]


class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = "chunks"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = _get_client(self.persist_dir)
        self.collection = self._get_collection()

    def _get_collection(self):
        # Cosine space means distance = 1 - cosine similarity.
        return self.client.get_or_create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def clear(self) -> None:
        """Delete and recreate the collection (used by 'rebuild index')."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()

    def add(self, chunks: List[Dict], embeddings: List[List[float]]) -> None:
        """Insert/update chunks with their vectors and citation metadata."""
        if not chunks:
            return
        self.collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"doc": c["doc"], "page": int(c["page"]), "chunk_id": int(c["chunk_id"])}
                for c in chunks
            ],
        )

    def search(self, query_embedding: List[float], top_k: int = 4) -> List[Dict]:
        """Return the top-k most similar chunks (empty list if index is empty)."""
        total = self.count()
        if total == 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict] = []
        for i, text in enumerate(result["documents"][0]):
            meta = result["metadatas"][0][i]
            distance = float(result["distances"][0][i])
            hits.append(
                {
                    "id": result["ids"][0][i],
                    "doc": meta["doc"],
                    "page": int(meta["page"]),
                    "chunk_id": int(meta["chunk_id"]),
                    "text": text,
                    "distance": distance,
                    "similarity": 1.0 - distance,
                }
            )
        return hits

    def list_documents(self) -> List[str]:
        """Names of documents currently in the index."""
        if self.count() == 0:
            return []
        result = self.collection.get(include=["metadatas"])
        return sorted({m["doc"] for m in result["metadatas"]})

    def delete_document(self, doc_name: str) -> int:
        """Remove all chunks belonging to one document."""
        result = self.collection.get(where={"doc": doc_name}, include=[])
        ids = result["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def get_chunk(self, doc_name: str, page: int, chunk_id: int) -> Optional[Dict]:
        """Fetch one chunk by its citation metadata (for expandable citations)."""
        result = self.collection.get(
            where={"$and": [{"doc": doc_name}, {"page": page}, {"chunk_id": chunk_id}]},
            include=["documents", "metadatas"],
        )
        if not result["ids"]:
            return None
        return self._row_to_chunk(result["ids"][0], result["documents"][0], result["metadatas"][0])

    def get_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Fetch one chunk by its unique id (used as graph evidence)."""
        result = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
        if not result["ids"]:
            return None
        return self._row_to_chunk(result["ids"][0], result["documents"][0], result["metadatas"][0])

    def all_chunks(self) -> List[Dict]:
        """Return every stored chunk (used to build the knowledge graph)."""
        if self.count() == 0:
            return []
        result = self.collection.get(include=["documents", "metadatas"])
        return [
            self._row_to_chunk(cid, doc, meta)
            for cid, doc, meta in zip(result["ids"], result["documents"], result["metadatas"])
        ]

    @staticmethod
    def _row_to_chunk(chunk_id: str, document: str, meta: Dict) -> Dict:
        return {
            "id": chunk_id,
            "doc": meta["doc"],
            "page": int(meta["page"]),
            "chunk_id": int(meta["chunk_id"]),
            "text": document,
        }
