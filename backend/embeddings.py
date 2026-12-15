"""Local sentence-transformers embeddings (free, no API key).

The model (BAAI/bge-small-en-v1.5 by default) is loaded lazily and cached, so
CLI commands that do not need embeddings stay fast. Vectors are normalized for
cosine similarity search in ChromaDB."""

import os
from functools import lru_cache
from typing import List

# Keep CLI output clean (no progress bars / telemetry warnings).
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    """Cache the model so the CLI/frontend does not reload it on every question."""
    return SentenceTransformer(model_name)


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model = _load_model(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed documents as normalized vectors (cosine similarity ready)."""
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]
