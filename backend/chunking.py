"""Split document pages into overlapping chunks (800 chars, 150 overlap).

Each chunk keeps metadata (document name, page number, chunk id) so every answer
can cite exactly where a passage came from. Overlap preserves context that would
otherwise be cut at a chunk boundary."""

from typing import Dict, List

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def _recursive_split(text: str, chunk_size: int, separators: tuple) -> List[str]:
    """Break text on the strongest separator first, down to single characters."""
    if len(text) <= chunk_size:
        return [text]

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    if sep == "" or sep not in text:
        return _recursive_split(text, chunk_size, rest)

    parts = text.split(sep)
    # Put the separator back so we do not lose spaces/newlines between pieces.
    if sep != " ":
        parts = [p + sep for p in parts[:-1]] + [parts[-1]]

    pieces: List[str] = []
    for part in parts:
        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_recursive_split(part, chunk_size, rest))
    return pieces


def _merge_pieces(pieces: List[str], chunk_size: int, overlap: int) -> List[str]:
    """Merge small pieces into chunks, repeating the last `overlap` chars."""
    chunks: List[str] = []
    current = ""

    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # Make sure tail + piece still fits in one chunk.
            if len(tail) + len(piece) > chunk_size:
                room = max(0, chunk_size - len(piece))
                tail = tail[-room:] if room else ""
            current = tail + piece

    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split a single page of text into overlapping chunks."""
    text = text.strip()
    if not text:
        return []
    pieces = _recursive_split(text, chunk_size, SEPARATORS)
    return _merge_pieces(pieces, chunk_size, overlap)


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """Turn parsed pages into chunk dicts with citation metadata."""
    chunks: List[Dict] = []
    counters: Dict[str, int] = {}

    for page in pages:
        doc = page["doc"]
        page_no = page["page"]
        for text in split_text(page["text"], chunk_size, overlap):
            index = counters.get(doc, 0)
            counters[doc] = index + 1
            chunks.append(
                {
                    "id": f"{doc}::p{page_no}::c{index}",
                    "doc": doc,
                    "page": page_no,
                    "chunk_id": index,
                    "text": text,
                }
            )
    return chunks
