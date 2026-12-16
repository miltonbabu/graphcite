"""Central configuration loaded from environment variables / .env (never hardcode secrets).

Covers LLM settings, embedding and reranker models, retrieval parameters
(top_k, graph hops, similarity threshold), storage paths, optional Neo4j
connection, and the metadata database path. See .env.example for all keys."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = folder that contains this backend/ package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SAMPLE_DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"


@dataclass
class Settings:
    # LLM (any OpenAI-compatible API: OpenAI, DeepSeek, Qwen, Ollama).
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # Local embeddings (no API key needed).
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # Storage and retrieval defaults.
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", str(PROJECT_ROOT / "data" / "chroma")))
    graph_path: Path = Path(os.getenv("GRAPH_PATH", str(PROJECT_ROOT / "data" / "graph.json")))
    communities_path: Path = Path(
        os.getenv("COMMUNITIES_PATH", str(PROJECT_ROOT / "data" / "communities.json"))
    )
    visualization_path: Path = Path(
        os.getenv("VISUALIZATION_PATH", str(PROJECT_ROOT / "data" / "graph.html"))
    )
    uploads_dir: Path = Path(
        os.getenv("UPLOADS_DIR", str(PROJECT_ROOT / "data" / "uploads"))
    )
    metadata_db_path: Path = Path(
        os.getenv("METADATA_DB_PATH", str(PROJECT_ROOT / "data" / "metadata.db"))
    )

    # Optional Neo4j export (leave NEO4J_URI empty to use NetworkX only).
    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")

    # Evaluation benchmark
    eval_questions_path: Path = Path(
        os.getenv("EVAL_QUESTIONS_PATH", str(PROJECT_ROOT / "data" / "eval_questions.json"))
    )
    eval_output_dir: Path = Path(
        os.getenv("EVAL_OUTPUT_DIR", str(PROJECT_ROOT / "data" / "evaluation"))
    )
    use_llm_judge: bool = os.getenv("LLM_JUDGE", "0").lower() in ("1", "true", "yes")
    top_k: int = int(os.getenv("TOP_K", "4"))
    graph_hops: int = int(os.getenv("GRAPH_HOPS", "2"))
    # Optional cross-encoder reranker (set USE_RERANKER=0 to disable).
    use_reranker: bool = os.getenv("USE_RERANKER", "1").lower() not in ("0", "false", "no")
    # Public Streamlit demo mode: session limits, answer cap, sample docs read-only; uploads allowed.
    demo_mode: bool = os.getenv("DEMO_MODE", "0").strip().lower() in ("1", "true", "yes")
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    temperature: float = float(os.getenv("TEMPERATURE", "0.0"))
    # Cosine similarity below this value is treated as weak evidence.
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.35"))


settings = Settings()
