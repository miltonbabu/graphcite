"""Lightweight SQLite metadata database for user documents (no server needed).

Files themselves stay on the computer's disk (data/sample_docs, data/uploads).
SQLite only tracks metadata: filename, file path, source, size, chunk count,
and indexed timestamp. sync_from_index() keeps rows consistent with Chroma and
prunes entries whose files were removed."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .ingest import SUPPORTED_EXTENSIONS


class DocumentDB:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    filename TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'upload',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    chunks INTEGER NOT NULL DEFAULT 0,
                    indexed INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def upsert_document(
        self,
        filename: str,
        path: Path,
        size_bytes: int = 0,
        source: str = "upload",
        chunks: int = 0,
        indexed: bool = True,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents
                    (filename, path, source, size_bytes, chunks, indexed, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(filename) DO UPDATE SET
                    path = excluded.path,
                    source = excluded.source,
                    size_bytes = excluded.size_bytes,
                    chunks = excluded.chunks,
                    indexed = excluded.indexed,
                    updated_at = excluded.updated_at
                """,
                (
                    filename,
                    str(path),
                    source,
                    int(size_bytes),
                    int(chunks),
                    int(bool(indexed)),
                    now,
                ),
            )

    def get_document(self, filename: str) -> Optional[Dict]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_documents(self) -> List[Dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY filename"
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def delete_document(self, filename: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM documents WHERE filename = ?", (filename,)
            )
            return cursor.rowcount > 0

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM documents").fetchone()
        return int(row[0])

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict:
        return {
            "filename": row["filename"],
            "path": row["path"],
            "source": row["source"],
            "size_bytes": int(row["size_bytes"]),
            "chunks": int(row["chunks"]),
            "indexed": bool(row["indexed"]),
            "updated_at": row["updated_at"],
        }


def sync_from_index(
    db: DocumentDB,
    store,
    sample_docs_dir: Path,
    extra_dirs: Optional[List[Path]] = None,
) -> List[Dict]:
    """Register files on disk in SQLite and refresh chunk counts from Chroma."""
    chunk_counts: Dict[str, int] = {}
    for chunk in store.all_chunks():
        chunk_counts[chunk["doc"]] = chunk_counts.get(chunk["doc"], 0) + 1

    directories = [(Path(sample_docs_dir), "sample")]
    directories += [(Path(directory), "upload") for directory in (extra_dirs or [])]

    registered = set()
    for docs_dir, source in directories:
        if not docs_dir.exists():
            continue
        for path in sorted(docs_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            filename = path.name
            chunks = chunk_counts.get(filename, 0)
            db.upsert_document(
                filename=filename,
                path=path.resolve(),
                size_bytes=path.stat().st_size,
                source=source,
                chunks=chunks,
                indexed=chunks > 0,
            )
            registered.add(filename)

    # Remove metadata rows whose files no longer exist on disk.
    for record in db.list_documents():
        if record["filename"] not in registered:
            db.delete_document(record["filename"])

    return db.list_documents()
