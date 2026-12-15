"""Cross-encoder reranking (Phase 3).

Bi-encoders (embeddings) compare the question and chunk separately, which is
fast but less precise. A cross-encoder reads the question and chunk together
and gives a more accurate relevance score, so we use it to reorder the merged
hybrid candidates. It can be switched off with USE_RERANKER=0.
"""

import logging
import os
from functools import lru_cache
from typing import Dict, List, Optional

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    # Imported lazily so the CLI does not load torch when reranking is off.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank_hits(
    question: str,
    hits: List[Dict],
    top_n: int = 4,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    encoder=None,
) -> List[Dict]:
    """Score each (question, chunk) pair and keep the top_n most relevant."""
    if not hits:
        return []

    if encoder is None:
        try:
            encoder = _load_model(model_name)
        except Exception as exc:  # model download/load issue -> keep hybrid order
            logger.warning("Reranker unavailable (%s); keeping hybrid order.", exc)
            return hits[:top_n]

    try:
        scores = encoder.predict([(question, hit["text"]) for hit in hits])
    except Exception as exc:
        logger.warning("Reranking failed (%s); keeping hybrid order.", exc)
        return hits[:top_n]

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = round(float(score), 4)

    return sorted(hits, key=lambda h: h.get("rerank_score", 0.0), reverse=True)[:top_n]
