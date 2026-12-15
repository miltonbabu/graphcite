"""Read PDF / TXT / MD files into pages containing citation metadata.

PDFs are parsed with PyMuPDF so page numbers are preserved for citations;
TXT and Markdown files are treated as a single page. build_index() parses
folders, chunks pages, embeds chunks, and stores them in ChromaDB."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pymupdf

from .chunking import chunk_pages

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def parse_file(path: Path) -> List[Dict]:
    """Parse one file into a list of {"doc", "page", "text"} dictionaries.

    PDFs keep real page numbers; TXT/MD are treated as one page.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.name}")

    if suffix == ".pdf":
        pages: List[Dict] = []
        with pymupdf.open(path) as pdf:
            for page_no, page in enumerate(pdf, start=1):
                text = page.get_text().strip()
                if text:
                    pages.append({"doc": path.name, "page": page_no, "text": text})
        return pages

    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{"doc": path.name, "page": 1, "text": text}]


def load_documents(docs_dir: Path) -> List[Dict]:
    """Parse every supported file in a folder; skip broken files with a warning."""
    pages: List[Dict] = []
    if not docs_dir.exists():
        return pages

    for path in sorted(docs_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            pages.extend(parse_file(path))
        except Exception as exc:  # e.g. a corrupt PDF should not stop indexing
            logger.warning("Skipping %s: %s", path.name, exc)
    return pages


def build_index(
    docs_dir: Path,
    embedder,
    store,
    rebuild: bool = False,
    extra_dirs: Optional[List[Path]] = None,
) -> int:
    """Parse -> chunk -> embed -> store chunks. Returns number of indexed chunks."""
    if not rebuild and store.count() > 0:
        logger.info("Index already has %d chunks (use rebuild=True to refresh).", store.count())
        return store.count()

    if rebuild:
        store.clear()

    pages = load_documents(docs_dir)
    for extra_dir in extra_dirs or []:
        pages.extend(load_documents(extra_dir))
    chunks = chunk_pages(pages)
    if not chunks:
        logger.warning("No chunks found in %s", docs_dir)
        return 0

    embeddings = embedder.embed_texts([c["text"] for c in chunks])
    store.add(chunks, embeddings)
    logger.info("Indexed %d chunks from %d pages.", len(chunks), len(pages))
    return len(chunks)
